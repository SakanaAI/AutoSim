// Token and turn accounting of one agent call, by call kind and agent.
//
// Every agent call of a run (the generation call, and the selection and summary calls) is
// recorded as one `CallUsage`: who answered (`agent`, and the provider's model and
// reasoning effort when its wrapper reported them), the tokens of every provider session of the call
// summed (new and cached input, output, total), the model requests (`turns`) and tool calls read from
// the sessions' rollouts, and the call's wall time. The trace carries the usage of each attempt's
// calls; `call_usage.jsonl` in the bundle holds one line per call, and `metrics.json` aggregates it
// by call kind and by agent.

import { appendFileSync } from "node:fs";
import { join } from "node:path";

import type { ProviderAttemptArtifact } from "./method.js";
import type { TokenUsage } from "./tokens.js";

export const CALL_USAGE_FILE = "call_usage.jsonl";

type CallKind = "generation" | "selection" | "summary" | "content";

export interface CallUsage {
  callKind: CallKind;
  /** The bare agent command that answered the call. */
  agent: string | null;
  /** The provider model and reasoning effort of the last session, when the wrapper reported them. */
  model: string | null;
  effort: string | null;
  /** Provider sessions of the call (wrapper attempts over every framework round). */
  sessions: number;
  /** Input tokens including the cached part; `cachedInputTokens` is the cached part alone. */
  inputTokens: number | null;
  cachedInputTokens: number | null;
  outputTokens: number | null;
  totalTokens: number | null;
  /** Model requests (one per `token_count` event of a session rollout) and tool calls, summed over
   *  the sessions; null when no session rollout was kept. */
  turns: number | null;
  toolCalls: number | null;
  wallMs: number | null;
  /** Start and end of the call (ISO 8601, UTC): measured by the framework for an auxiliary call, from
   *  the wrapper's attempt manifests for the generation call; null when unknown. */
  startedAt: string | null;
  endedAt: string | null;
  /** Present when a provider session of the call was refused for a usage limit: the refusal text and
   *  its time (the event's own time, else the end of that wrapper attempt). */
  limitRefusal?: { text: string; at: string | null };
}

const TOOL_ITEMS = new Set(["function_call", "custom_tool_call", "local_shell_call", "web_search_call"]);

/** Model requests and tool calls of one provider session rollout (codex JSONL). */
/** Turns and tool calls of a Claude Code attempt log (`stream-json`): `num_turns` of its `result`
 *  event and the `tool_use` items of its `assistant` events. Null when the log has no `result`. */
function claudeSessionCounts(log: string | undefined | null): { turns: number; toolCalls: number } | null {
  if (!log) return null;
  let turns: number | null = null;
  let toolCalls = 0;
  for (const line of log.split("\n")) {
    if (!line.startsWith("{")) continue;
    let d: { type?: string; num_turns?: unknown; message?: { content?: unknown } };
    try { d = JSON.parse(line) as typeof d; } catch { continue; }
    if (d.type === "result" && typeof d.num_turns === "number") turns = d.num_turns;
    if (d.type === "assistant" && Array.isArray(d.message?.content)) {
      toolCalls += (d.message.content as { type?: string }[]).filter((c) => c?.type === "tool_use").length;
    }
  }
  return turns === null ? null : { turns, toolCalls };
}

export function sessionCounts(rolloutLog: string | undefined | null): { turns: number; toolCalls: number } | null {
  if (!rolloutLog) return null;
  let turns = 0;
  let usageRecords = 0;
  let toolCalls = 0;
  let parsed = 0;
  for (const line of rolloutLog.split("\n")) {
    if (!line.trim()) continue;
    let d: { type?: string; payload?: { type?: string } };
    try { d = JSON.parse(line) as typeof d; } catch { continue; }
    parsed += 1;
    const inner = d.payload && typeof d.payload === "object" ? d.payload.type : undefined;
    if (d.type === "event_msg" && inner === "token_count") turns += 1;
    if (d.type === "token_usage_record") usageRecords += 1;
    if (d.type === "response_item" && inner && TOOL_ITEMS.has(inner)) toolCalls += 1;
  }
  if (parsed === 0) return null;
  return { turns: turns > 0 ? turns : usageRecords, toolCalls };
}

const LIMIT = /usage limit|hit your (?:usage |session |weekly )?limit/i;
const LIMIT_EVENT_TYPES = new Set(["error", "turn.failed", "result", "rate_limit_event", "status"]);

/** The first usage-limit refusal in the failed sessions of a call: a JSON error/status event of the
 *  provider log or rollout (`turn.failed`, `error`, `result` with `is_error: true`), or a plain text line of a
 *  non-solution attempt's log. Succeeded (`outcome: "solution"`) attempts and normal tool/assistant
 *  message payloads are ignored so file reads mentioning "usage limit" never falsely abort a run. */
export function limitRefusalOf(
  attempts: readonly ProviderAttemptArtifact[], fallbackAt: string | null = null,
): { text: string; at: string | null } | null {
  for (const a of attempts) {
    if (a.wrapper?.outcome === "solution") continue;
    const attemptEnd = a.wrapper && a.wrapper.endedAtEpoch > 0 ? new Date(a.wrapper.endedAtEpoch * 1000).toISOString() : fallbackAt;
    for (const source of [a.log, a.rolloutLog]) {
      if (!source || !LIMIT.test(source)) continue;
      for (const line of source.split("\n")) {
        if (!LIMIT.test(line)) continue;
        let text = line.trim();
        let at: string | null = null;
        try {
          const d = JSON.parse(line) as Record<string, unknown>;
          const typ = typeof d.type === "string" ? d.type : "";
          // A `result` event is an error only when it says so: a Claude Code result with
          // `is_error: false` carries the agent's own final text.
          const listed = LIMIT_EVENT_TYPES.has(typ) && (typ !== "result" || d.is_error === true);
          const isErrorEvent = listed || d.is_error === true || d.error != null;
          if (!isErrorEvent) continue;
          const msg = JSON.stringify(d).match(/"(?:message|text|error|result)"\s*:\s*"([^"]*limit[^"]*)"/i);
          if (msg) text = msg[1]!;
          const ts = d.timestamp ?? d.ts ?? d.time;
          if (typeof ts === "string") at = ts;
        } catch {
          // a plain text line
        }
        return { text: text.slice(0, 500), at: at ?? attemptEnd };
      }
    }
  }
  return null;
}

const add = (a: number | null, b: number | null | undefined): number | null =>
  b === null || b === undefined ? a : (a ?? 0) + b;

/** The usage of one call from its provider sessions; `fallback` (tokens parsed from the agent's
 *  output) when no session reported tokens. */
export function callUsage(
  callKind: CallKind, agent: string | null | undefined, rounds: readonly { attempts: readonly ProviderAttemptArtifact[] }[] | undefined,
  fallback: TokenUsage | null | undefined, wallMs: number | null | undefined,
  extra: { startedAt?: string; endedAt?: string } = {},
): CallUsage {
  const attempts = (rounds ?? []).flatMap((r) => r.attempts);
  const withTokens = attempts.filter((a) => a.tokens);
  let inputTokens: number | null = null;
  let cachedInputTokens: number | null = null;
  let outputTokens: number | null = null;
  let totalTokens: number | null = null;
  if (withTokens.length > 0) {
    for (const a of withTokens) {
      inputTokens = add(inputTokens, a.tokens?.inputTokens);
      cachedInputTokens = add(cachedInputTokens, a.tokens?.cachedInputTokens);
      outputTokens = add(outputTokens, a.tokens?.outputTokens);
      totalTokens = add(totalTokens, a.tokens?.totalTokens);
    }
  } else if (fallback) {
    ({ inputTokens, outputTokens, totalTokens } = fallback);
  }
  let turns: number | null = null;
  let toolCalls: number | null = null;
  for (const a of attempts) {
    const c = sessionCounts(a.rolloutLog) ?? (a.provider === "claude" ? claudeSessionCounts(a.log) : null);
    if (c) {
      turns = add(turns, c.turns);
      toolCalls = add(toolCalls, c.toolCalls);
    }
  }
  const last = attempts[attempts.length - 1];
  const epochs = attempts.map((a) => a.wrapper).filter((w): w is NonNullable<typeof w> => Boolean(w));
  const iso = (sec: number): string | null => (Number.isFinite(sec) && sec > 0 ? new Date(sec * 1000).toISOString() : null);
  const startedAt = extra.startedAt ?? (epochs.length ? iso(Math.min(...epochs.map((w) => w.startedAtEpoch))) : null);
  const endedAt = extra.endedAt ?? (epochs.length ? iso(Math.max(...epochs.map((w) => w.endedAtEpoch))) : null);
  const refusal = limitRefusalOf(attempts, endedAt);
  return {
    callKind, agent: agent ?? null,
    model: last?.model ?? last?.runtime?.model ?? null, effort: last?.reasoningEffort ?? null,
    sessions: attempts.length, inputTokens, cachedInputTokens, outputTokens, totalTokens, turns, toolCalls,
    wallMs: wallMs ?? null,
    startedAt, endedAt,
    ...(refusal ? { limitRefusal: refusal } : {}),
  };
}

/** The job-log line of a usage-limit refusal, for a ledger that reads job logs (`[limit] refusal`). */
export function limitRefusalLine(usage: CallUsage): string | null {
  if (!usage.limitRefusal) return null;
  return `[limit] refusal ${usage.limitRefusal.at ?? usage.endedAt ?? "unknown"} agent=${usage.agent ?? "unknown"} ` +
    `call=${usage.callKind} message=${usage.limitRefusal.text.replace(/\s+/g, " ")}\n`;
}

/** Append one call's usage to the bundle's `call_usage.jsonl`, and write a `[limit] refusal` line to
 *  stderr (the job log) when the provider refused the call for a usage limit. Never throws:
 *  accounting must not fail a call. */
export function appendCallUsage(
  bundleDir: string | undefined, usage: CallUsage, context: { iteration?: number; attemptId?: string; datasetId?: string } = {},
): void {
  const line = limitRefusalLine(usage);
  if (line) {
    try { process.stderr.write(line); } catch { /* a closed stderr loses the line only */ }
  }
  if (!bundleDir) return;
  try {
    appendFileSync(join(bundleDir, CALL_USAGE_FILE), JSON.stringify({ ...context, ...usage }) + "\n");
  } catch {
    // A missing or read-only bundle directory loses this line only.
  }
}

interface UsageTotals {
  calls: number;
  sessions: number;
  inputTokens: number;
  cachedInputTokens: number;
  outputTokens: number;
  totalTokens: number;
  turns: number;
  toolCalls: number;
  wallMs: number;
  /** Calls that reported tokens, turns. */
  callsWithTokens: number;
  callsWithTurns: number;
}

const emptyTotals = (): UsageTotals => ({
  calls: 0, sessions: 0, inputTokens: 0, cachedInputTokens: 0, outputTokens: 0, totalTokens: 0, turns: 0,
  toolCalls: 0, wallMs: 0, callsWithTokens: 0, callsWithTurns: 0,
});

function accumulate(t: UsageTotals, u: CallUsage): void {
  t.calls += 1;
  t.sessions += u.sessions;
  if (u.totalTokens !== null || u.inputTokens !== null) {
    t.callsWithTokens += 1;
    t.inputTokens += u.inputTokens ?? 0;
    t.cachedInputTokens += u.cachedInputTokens ?? 0;
    t.outputTokens += u.outputTokens ?? 0;
    t.totalTokens += u.totalTokens ?? 0;
  }
  if (u.turns !== null) {
    t.callsWithTurns += 1;
    t.turns += u.turns;
    t.toolCalls += u.toolCalls ?? 0;
  }
  t.wallMs += u.wallMs ?? 0;
}

/** `metrics.json` `tokensByCall` (per call kind, with the agents that answered) and `tokensByAgent`. */
export function aggregateUsage(lines: readonly CallUsage[]): {
  tokensByCall: Record<string, UsageTotals & { agents: string[] }>;
  tokensByAgent: Record<string, UsageTotals & { callKinds: string[] }>;
} {
  const byCall: Record<string, UsageTotals & { agents: string[] }> = {};
  const byAgent: Record<string, UsageTotals & { callKinds: string[] }> = {};
  for (const u of lines) {
    const c = (byCall[u.callKind] ??= { ...emptyTotals(), agents: [] });
    accumulate(c, u);
    const agent = u.agent ?? "unknown";
    if (!c.agents.includes(agent)) c.agents.push(agent);
    const a = (byAgent[agent] ??= { ...emptyTotals(), callKinds: [] });
    accumulate(a, u);
    if (!a.callKinds.includes(u.callKind)) a.callKinds.push(u.callKind);
  }
  return { tokensByCall: byCall, tokensByAgent: byAgent };
}

/** Parse `call_usage.jsonl` (malformed lines skipped). */
export function readCallUsage(text: string): CallUsage[] {
  const out: CallUsage[] = [];
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    try {
      const d = JSON.parse(line) as CallUsage;
      if (typeof d.callKind === "string") out.push(d);
    } catch {
      // skipped
    }
  }
  return out;
}
