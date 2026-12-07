import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import { CALL_USAGE_FILE, aggregateUsage, appendCallUsage, callUsage, limitRefusalLine, limitRefusalOf, readCallUsage, sessionCounts } from "./callUsage.js";
import type { ProviderAttemptArtifact } from "./method.js";

const rollout = (turns: number, tools: number) => [
  JSON.stringify({ type: "session_meta", payload: {} }),
  ...Array.from({ length: tools }, () => JSON.stringify({ type: "response_item", payload: { type: "function_call" } })),
  ...Array.from({ length: turns }, () => JSON.stringify({ type: "event_msg", payload: { type: "token_count" } })),
  "not json",
].join("\n");

const attempt = (input: number, cached: number, out: number, log?: string): ProviderAttemptArtifact => ({
  accountNamespace: "x", manifestStatus: "verified", model: "gpt-x", reasoningEffort: "low",
  tokens: { inputTokens: input, cachedInputTokens: cached, outputTokens: out, reasoningOutputTokens: 0, totalTokens: input + out },
  ...(log ? { rolloutLog: log } : {}),
} as unknown as ProviderAttemptArtifact);

describe("call usage", () => {
  const dirs: string[] = [];
  afterEach(() => { for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true }); });

  it("counts model requests and tool calls of a session rollout", () => {
    expect(sessionCounts(rollout(12, 11))).toEqual({ turns: 12, toolCalls: 11 });
    expect(sessionCounts("")).toBeNull();
    expect(sessionCounts("garbage")).toBeNull();
  });

  it("sums tokens, turns and tool calls over every session of a call", () => {
    const u = callUsage("selection", "codex", [
      { attempts: [attempt(1000, 800, 50, rollout(3, 2))] },
      { attempts: [attempt(500, 100, 20, rollout(2, 1))] },
    ], null, 1234);
    expect(u).toMatchObject({
      callKind: "selection", agent: "codex", model: "gpt-x", effort: "low", sessions: 2,
      inputTokens: 1500, cachedInputTokens: 900, outputTokens: 70, totalTokens: 1570, turns: 5, toolCalls: 3, wallMs: 1234,
    });
  });

  it("falls back to the tokens parsed from the output when no session reported any", () => {
    const u = callUsage("generation", "claude", [], { inputTokens: 10, outputTokens: 2, totalTokens: 12 }, null);
    expect(u).toMatchObject({ inputTokens: 10, cachedInputTokens: null, outputTokens: 2, turns: null, sessions: 0 });
  });

  it("records start and end times and a usage-limit refusal", () => {
    const wrapper = (s: number, e: number) => ({ startedAtEpoch: s, endedAtEpoch: e, durationSeconds: e - s, timeoutSeconds: 600,
      timedOut: false, stalled: false, exitCode: 1, outcome: "exit_nonzero" });
    const refused = { ...attempt(0, 0, 0), tokens: null, wrapper: wrapper(1_763_200_000, 1_763_200_012),
      log: [JSON.stringify({ type: "thread.started" }),
        JSON.stringify({ type: "turn.failed", error: { message: "You've hit your usage limit. Try again at Nov 16, 12:00 AM." } })].join("\n"),
    } as unknown as ProviderAttemptArtifact;
    const u = callUsage("generation", "agent-a", [{ attempts: [refused] }], null, 12_000);
    expect(u.startedAt).toBe(new Date(1_763_200_000 * 1000).toISOString());
    expect(u.endedAt).toBe(new Date(1_763_200_012 * 1000).toISOString());
    expect(u.limitRefusal).toEqual({ text: "You've hit your usage limit. Try again at Nov 16, 12:00 AM.", at: u.endedAt });
    expect(limitRefusalLine(u)).toBe(
      `[limit] refusal ${u.endedAt} agent=agent-a call=generation message=You've hit your usage limit. Try again at Nov 16, 12:00 AM.\n`);
    // The provider's own form (codex exec --json): an `error` line, then `turn.failed`.
    const codexForm = { ...refused, log: [JSON.stringify({ type: "turn.started" }),
      JSON.stringify({ type: "error", message: "You've hit your usage limit. Try again at Nov 16th, 2026 12:00 AM." }),
      JSON.stringify({ type: "turn.failed", error: { message: "You've hit your usage limit. Try again at Nov 16th, 2026 12:00 AM." } })].join("\n"),
    } as unknown as ProviderAttemptArtifact;
    expect(limitRefusalOf([codexForm])?.text).toBe("You've hit your usage limit. Try again at Nov 16th, 2026 12:00 AM.");
    const plain = { ...refused, log: "ERROR: usage limit reached, try again at Nov 16 12:00 AM", wrapper: undefined } as unknown as ProviderAttemptArtifact;
    expect(limitRefusalOf([plain], "2026-11-15T10:00:00.000Z")).toEqual(
      { text: "ERROR: usage limit reached, try again at Nov 16 12:00 AM", at: "2026-11-15T10:00:00.000Z" });
    const ok = callUsage("summary", "codex", [{ attempts: [attempt(10, 0, 1, rollout(1, 0))] }], null, 5,
      { startedAt: "2026-11-15T10:00:00.000Z", endedAt: "2026-11-15T10:00:05.000Z" });
    expect(ok).toMatchObject({ startedAt: "2026-11-15T10:00:00.000Z", endedAt: "2026-11-15T10:00:05.000Z" });
    expect(ok.limitRefusal).toBeUndefined();
    expect(limitRefusalLine(ok)).toBeNull();

    // Succeeded attempts and non-error tool outputs mentioning "usage limit" must NOT abort the run.
    const succeededWithPhrase = {
      ...attempt(10, 0, 1),
      wrapper: { ...wrapper(1_763_200_000, 1_763_200_010), exitCode: 0, outcome: "solution" },
      log: JSON.stringify({ type: "turn.failed", error: { message: "usage limit" } }),
    } as unknown as ProviderAttemptArtifact;
    expect(limitRefusalOf([succeededWithPhrase])).toBeNull();
    const toolReadWithPhrase = {
      ...refused,
      log: JSON.stringify({ type: "response_item", payload: { type: "function_call_output", output: "const LIMIT = /usage limit/i;" } }),
    } as unknown as ProviderAttemptArtifact;
    expect(limitRefusalOf([toolReadWithPhrase])).toBeNull();
    // Claude Code: an error result is a refusal; a success result carries the agent's own text.
    const claudeLimit = { ...refused, log: JSON.stringify({ type: "result", is_error: true, result: "Claude AI usage limit reached|1794733231" }) } as unknown as ProviderAttemptArtifact;
    expect(limitRefusalOf([claudeLimit])?.text).toBe("Claude AI usage limit reached|1794733231");
    const claudeProse = { ...refused, log: [
      JSON.stringify({ type: "assistant", message: { content: [{ type: "text", text: "The data portal enforces a usage limit, so I wrote no program." }] } }),
      JSON.stringify({ type: "result", subtype: "success", is_error: false, result: "The data portal enforces a usage limit, so I wrote no program." }),
    ].join("\n") } as unknown as ProviderAttemptArtifact;
    expect(limitRefusalOf([claudeProse])).toBeNull();
  });

  it("appends a ledger line per call and aggregates by call kind and by agent", () => {
    const dir = mkdtempSync(join(tmpdir(), "call-usage-")); dirs.push(dir);
    appendCallUsage(dir, callUsage("generation", "agent-a", [{ attempts: [attempt(9000, 8000, 300, rollout(6, 5))] }], null, 10), { iteration: 0 });
    appendCallUsage(dir, callUsage("selection", "codex-mini", [{ attempts: [attempt(700, 600, 40, rollout(1, 0))] }], null, 5), { iteration: 1 });
    appendCallUsage(dir, callUsage("summary", "codex-mini", [{ attempts: [attempt(300, 0, 30)] }], null, 5), { iteration: 1 });
    appendCallUsage(undefined, callUsage("summary", "x", [], null, 1));
    const lines = readCallUsage(readFileSync(join(dir, CALL_USAGE_FILE), "utf8"));
    expect(lines).toHaveLength(3);
    const { tokensByCall, tokensByAgent } = aggregateUsage(lines);
    expect(tokensByCall.generation).toMatchObject({ calls: 1, inputTokens: 9000, cachedInputTokens: 8000, turns: 6, agents: ["agent-a"] });
    expect(tokensByCall.summary).toMatchObject({ calls: 1, callsWithTurns: 0, turns: 0 });
    expect(tokensByAgent["codex-mini"]).toMatchObject({ calls: 2, inputTokens: 1000, callKinds: ["selection", "summary"] });
  });
});
