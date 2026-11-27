// Parse harvested agent working-logs (the provider logs under attempts/<id>/) — the codex `--json` JSONL event
// stream the wrapper emits — into structured tool-call metrics. This COMPLEMENTS tool_calls.log
// (which logs only the autosim shim): here we see the agent's REAL tool calls — every shell
// command_execution (incl. its own non-autosim commands) and file edit — so we can map WHICH
// tools an agent reaches for, not just how many autosim calls it makes.
//
// Format (codex exec --json): one JSON object per line, after a non-JSON preamble line. Events:
//   thread.started / turn.started / item.started / item.completed / turn.completed.
// Items (on item.completed): `command_execution` (a shell call: .command/.exit_code),
// `file_change` (a file edit: .changes[]), `agent_message` (reasoning, NOT a tool call).
// turn.completed carries .usage token counts. Best-effort: non-JSON / unknown lines are skipped.

import { readFileSync, readdirSync, existsSync } from "node:fs";
import { join } from "node:path";

export interface AgentToolUsage {
  /** Tool-action items (command_execution + file_change); excludes reasoning messages. */
  totalToolCalls: number;
  /** Count per item kind (command_execution / file_change / agent_message / …). */
  byKind: Record<string, number>;
  /** Shell commands the agent ran (command_execution items). */
  shellCommands: number;
  /** Of those shell commands, how many invoked `autosim` … */
  autosimShellCommands: number;
  /** … vs the agent's OWN non-autosim shell tools (the part tool_calls.log never saw). */
  nonAutosimShellCommands: number;
  /** File edits (writing simulation.py, etc.). */
  fileChanges: number;
  /** Reasoning messages (not tool calls; counted for context). */
  agentMessages: number;
  /** Full token usage. PRIMARY source is the codex rollout file's `token_count` events (persisted
   *  to ~/.codex independently of the turn, so present even on killed iterations — ~2/3 of iters
   *  lose turn.completed); falls back to codex.log's turn.completed. Includes the cached-input and
   *  reasoning-output split (paper-useful). null if neither source is present. */
  tokens: {
    inputTokens: number;
    cachedInputTokens: number;
    outputTokens: number;
    reasoningOutputTokens: number;
    totalTokens: number;
  } | null;
}

/** Pull the 5-field usage out of a codex usage object (turn.completed `usage` or a rollout
 *  `total_token_usage`) — both use the same `*_tokens` field names. */
function tokenUsage(u: Record<string, unknown>): NonNullable<AgentToolUsage["tokens"]> {
  const i = Number(u.input_tokens) || 0;
  const o = Number(u.output_tokens) || 0;
  return {
    inputTokens: i,
    cachedInputTokens: Number(u.cached_input_tokens) || 0,
    outputTokens: o,
    reasoningOutputTokens: Number(u.reasoning_output_tokens) || 0,
    totalTokens: Number(u.total_tokens) || i + o,
  };
}

function emptyAgentToolUsage(): AgentToolUsage {
  return {
    totalToolCalls: 0, byKind: {}, shellCommands: 0, autosimShellCommands: 0,
    nonAutosimShellCommands: 0, fileChanges: 0, agentMessages: 0, tokens: null,
  };
}

/** PRIMARY token source: the codex rollout JSONL (a dated `~/.codex/sessions/...rollout-….jsonl`,
 *  copied by the wrapper into the bundle). Each `event_msg` -> `token_count` event carries a
 *  CUMULATIVE `total_token_usage`, so the LAST one is the session total. null if no token_count. */
export function parseRolloutTokens(text: string): AgentToolUsage["tokens"] {
  let latest: AgentToolUsage["tokens"] = null;
  for (const line of text.split("\n")) {
    const s = line.trim();
    if (!s.startsWith("{") || !s.includes("token_count")) continue;
    let ev: { payload?: { type?: string; info?: { total_token_usage?: Record<string, unknown> } } };
    try {
      ev = JSON.parse(s);
    } catch {
      continue;
    }
    const tu = ev.payload?.type === "token_count" ? ev.payload.info?.total_token_usage : undefined;
    if (tu) latest = tokenUsage(tu);
  }
  return latest;
}

/** Claude Code's file-editing tools (`claude -p --output-format stream-json`), counted as file edits. */
const CLAUDE_EDIT_TOOLS = new Set(["Write", "Edit", "MultiEdit", "NotebookEdit"]);

/** Count the tool calls of one Claude Code `assistant` event, and read the usage of its `result`
 *  event: input includes the cache reads and cache writes, `cachedInputTokens` is the cache reads. */
function claudeEvent(u: AgentToolUsage, ev: { type?: string; message?: { content?: unknown }; usage?: Record<string, unknown> }): void {
  if (ev.type === "assistant" && Array.isArray(ev.message?.content)) {
    for (const c of ev.message.content as { type?: string; name?: string; input?: { command?: unknown } }[]) {
      if (c?.type !== "tool_use" || typeof c.name !== "string") continue;
      u.byKind[c.name] = (u.byKind[c.name] ?? 0) + 1;
      u.totalToolCalls += 1;
      if (c.name === "Bash") {
        u.shellCommands += 1;
        if (/\bautosim\b/.test(typeof c.input?.command === "string" ? c.input.command : "")) u.autosimShellCommands += 1;
        else u.nonAutosimShellCommands += 1;
      } else if (CLAUDE_EDIT_TOOLS.has(c.name)) {
        u.fileChanges += 1;
      }
    }
  } else if (ev.type === "result" && ev.usage) {
    const x = ev.usage;
    const cacheRead = Number(x.cache_read_input_tokens) || 0;
    const input = (Number(x.input_tokens) || 0) + cacheRead + (Number(x.cache_creation_input_tokens) || 0);
    const output = Number(x.output_tokens) || 0;
    u.tokens = { inputTokens: input, cachedInputTokens: cacheRead, outputTokens: output, reasoningOutputTokens: 0,
      totalTokens: input + output };
  }
}

/** Parse one harvested agent log into tool-call metrics: the codex `--json` JSONL event stream, or
 *  Claude Code's `stream-json` events (`assistant` tool uses, the `result` usage). */
export function parseAgentToolLog(text: string): AgentToolUsage {
  const u = emptyAgentToolUsage();
  for (const line of text.split("\n")) {
    const s = line.trim();
    if (!s.startsWith("{")) continue; // skip the wrapper preamble / any non-JSON line
    let ev: { type?: string; item?: { type?: string; command?: string }; usage?: Record<string, unknown>; message?: { content?: unknown } };
    try {
      ev = JSON.parse(s);
    } catch {
      continue;
    }
    if (ev.type === "assistant" || ev.type === "result") { claudeEvent(u, ev); continue; }
    // Count each item ONCE: item.started and item.completed are paired, so key off completion.
    if (ev.type === "item.completed" && ev.item && typeof ev.item.type === "string") {
      const kind = ev.item.type;
      u.byKind[kind] = (u.byKind[kind] ?? 0) + 1;
      if (kind === "command_execution") {
        u.shellCommands += 1;
        u.totalToolCalls += 1;
        const cmd = typeof ev.item.command === "string" ? ev.item.command : "";
        if (/\bautosim\b/.test(cmd)) u.autosimShellCommands += 1;
        else u.nonAutosimShellCommands += 1;
      } else if (kind === "file_change") {
        u.fileChanges += 1;
        u.totalToolCalls += 1;
      } else if (kind === "agent_message") {
        u.agentMessages += 1;
      }
    } else if (ev.type === "turn.completed" && ev.usage) {
      u.tokens = tokenUsage(ev.usage); // FALLBACK; the rollout file (parseRolloutTokens) is primary
    }
  }
  return u;
}

/** Sum two usages (for aggregating across a run's iterations). */
export function mergeAgentToolUsage(a: AgentToolUsage, b: AgentToolUsage): AgentToolUsage {
  const byKind = { ...a.byKind };
  for (const [k, v] of Object.entries(b.byKind)) byKind[k] = (byKind[k] ?? 0) + v;
  const tokens =
    a.tokens || b.tokens
      ? {
          inputTokens: (a.tokens?.inputTokens ?? 0) + (b.tokens?.inputTokens ?? 0),
          cachedInputTokens: (a.tokens?.cachedInputTokens ?? 0) + (b.tokens?.cachedInputTokens ?? 0),
          outputTokens: (a.tokens?.outputTokens ?? 0) + (b.tokens?.outputTokens ?? 0),
          reasoningOutputTokens: (a.tokens?.reasoningOutputTokens ?? 0) + (b.tokens?.reasoningOutputTokens ?? 0),
          totalTokens: (a.tokens?.totalTokens ?? 0) + (b.tokens?.totalTokens ?? 0),
        }
      : null;
  return {
    totalToolCalls: a.totalToolCalls + b.totalToolCalls,
    byKind,
    shellCommands: a.shellCommands + b.shellCommands,
    autosimShellCommands: a.autosimShellCommands + b.autosimShellCommands,
    nonAutosimShellCommands: a.nonAutosimShellCommands + b.nonAutosimShellCommands,
    fileChanges: a.fileChanges + b.fileChanges,
    agentMessages: a.agentMessages + b.agentMessages,
    tokens,
  };
}

/** Read + aggregate the provider logs of a run bundle's attempts (`attempts/<id>/provider/`, every
 *  provider retry): tool calls from each `<stem>.log` and tokens preferentially from the paired
 *  `<stem>.rollout.jsonl` (full usage including cached and reasoning tokens, present even on killed
 *  iterations), falling back to the tokens of the log. */
export function readAgentToolUsage(dir: string): AgentToolUsage {
  let agg = emptyAgentToolUsage();
  const addLog = (logPath: string, rolloutPath: string): void => {
    let one: AgentToolUsage;
    try { one = parseAgentToolLog(readFileSync(logPath, "utf8")); } catch { return; }
    if (existsSync(rolloutPath)) {
      try {
        const rt = parseRolloutTokens(readFileSync(rolloutPath, "utf8"));
        if (rt) one.tokens = rt;
      } catch { /* keep provider-log fallback */ }
    }
    agg = mergeAgentToolUsage(agg, one);
  };
  const attempts = join(dir, "attempts");
  if (!existsSync(attempts)) return agg;
  for (const id of readdirSync(attempts)) {
    const providerDir = join(attempts, id, "provider");
    if (!existsSync(providerDir)) continue;
    for (const f of readdirSync(providerDir)) {
      if (!f.endsWith(".log")) continue;
      addLog(join(providerDir, f), join(providerDir, `${f.slice(0, -4)}.rollout.jsonl`));
    }
  }
  return agg;
}
