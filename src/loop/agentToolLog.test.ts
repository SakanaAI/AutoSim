import { describe, it, expect } from "vitest";
import { readFileSync, writeFileSync, mkdtempSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { parseAgentToolLog, parseRolloutTokens, readAgentToolUsage, mergeAgentToolUsage } from "./agentToolLog.js";

// A REAL codex --json agent log of a rotation run:
// 1 non-JSON preamble + 11 JSON events; the agent ran 2 autosim shell queries then wrote simulation.py.
const HERE = dirname(fileURLToPath(import.meta.url));
const SAMPLE = readFileSync(join(HERE, "fixtures", "codex-agent-log.jsonl"), "utf8");
// REAL codex rollout token_count events (3 cumulative snapshots: …→ total 64366, cached 40322).
const ROLLOUT = readFileSync(join(HERE, "fixtures", "codex-rollout-tokens.jsonl"), "utf8");

describe("parseAgentToolLog (real codex --json JSONL)", () => {
  it("skips the non-JSON preamble and counts tool-action items by kind (once each)", () => {
    const u = parseAgentToolLog(SAMPLE);
    expect(u.shellCommands).toBe(2); // two command_execution items (started+completed counted once)
    expect(u.fileChanges).toBe(1); // wrote simulation.py
    expect(u.agentMessages).toBe(2); // reasoning — NOT counted as tool calls
    expect(u.totalToolCalls).toBe(3); // 2 shell + 1 file (messages excluded)
    expect(u.byKind.command_execution).toBe(2);
    expect(u.byKind.file_change).toBe(1);
  });

  it("classifies autosim vs the agent's own non-autosim shell commands", () => {
    const u = parseAgentToolLog(SAMPLE);
    expect(u.autosimShellCommands).toBe(2); // both shell commands invoked autosim
    expect(u.nonAutosimShellCommands).toBe(0);
  });

  it("extracts FALLBACK token usage (incl cached) from turn.completed", () => {
    const u = parseAgentToolLog(SAMPLE);
    expect(u.tokens).not.toBeNull();
    expect(u.tokens!.inputTokens).toBe(57572);
    expect(u.tokens!.cachedInputTokens).toBe(3456); // cached split surfaced
    expect(u.tokens!.outputTokens).toBe(12250);
    expect(u.tokens!.reasoningOutputTokens).toBe(0);
    expect(u.tokens!.totalTokens).toBe(57572 + 12250);
  });

  it("is best-effort: empty / non-JSON input yields empty usage", () => {
    expect(parseAgentToolLog("").totalToolCalls).toBe(0);
    expect(parseAgentToolLog("not json\nstill not json\n").totalToolCalls).toBe(0);
  });

  it("merges usages across iterations", () => {
    const u = parseAgentToolLog(SAMPLE);
    const m = mergeAgentToolUsage(u, u);
    expect(m.shellCommands).toBe(4);
    expect(m.totalToolCalls).toBe(6);
    expect(m.tokens!.outputTokens).toBe(2 * 12250);
  });
});

describe("parseRolloutTokens (real codex rollout token_count)", () => {
  it("takes the LAST cumulative total_token_usage, with the cached/reasoning split", () => {
    const t = parseRolloutTokens(ROLLOUT);
    expect(t).not.toBeNull();
    expect(t!.totalTokens).toBe(64366);        // last cumulative snapshot, not the first (14034)
    expect(t!.cachedInputTokens).toBe(40322);
    expect(t!.reasoningOutputTokens).toBe(0);
  });

  it("returns null when there is no token_count event", () => {
    expect(parseRolloutTokens("")).toBeNull();
    expect(parseRolloutTokens('{"type":"event_msg","payload":{"type":"other"}}\n')).toBeNull();
  });
});

describe("readAgentToolUsage (rollout tokens preferred over the provider log)", () => {
  it("uses the paired rollout file's tokens, keeping the log's tool calls", () => {
    const dir = mkdtempSync(join(tmpdir(), "agentlogs-"));
    const provider = join(dir, "attempts", "attempt-a", "provider");
    mkdirSync(provider, { recursive: true });
    writeFileSync(join(provider, "retry-001.log"), SAMPLE);
    writeFileSync(join(provider, "retry-001.rollout.jsonl"), ROLLOUT);
    const u = readAgentToolUsage(dir);
    expect(u.shellCommands).toBe(2);            // tool calls still from codex.log
    expect(u.tokens!.totalTokens).toBe(64366);  // tokens from the rollout (overrode turn.completed)
    expect(u.tokens!.cachedInputTokens).toBe(40322);
  });

  it("counts every provider retry of an attempt", () => {
    const dir = mkdtempSync(join(tmpdir(), "agentlogs-v2-"));
    const provider = join(dir, "attempts", "attempt-a", "provider");
    mkdirSync(provider, { recursive: true });
    writeFileSync(join(provider, "retry-001.log"), SAMPLE);
    writeFileSync(join(provider, "retry-001.rollout.jsonl"), ROLLOUT);
    writeFileSync(join(provider, "retry-002.log"), SAMPLE);
    writeFileSync(join(provider, "retry-002.rollout.jsonl"), ROLLOUT);
    const u = readAgentToolUsage(dir);
    expect(u.shellCommands).toBe(4);
    expect(u.tokens?.totalTokens).toBe(2 * 64366);
    expect(u.tokens?.cachedInputTokens).toBe(2 * 40322);
  });
});

describe("parseAgentToolLog (Claude Code stream-json)", () => {
  const LOG = [
    '{"type":"system","subtype":"init","model":"claude-fixture"}',
    '{"type":"assistant","message":{"content":[{"type":"text","text":"x"},{"type":"tool_use","name":"Bash","input":{"command":"autosim kb status"}}]}}',
    '{"type":"assistant","message":{"content":[{"type":"tool_use","name":"Bash","input":{"command":"ls"}},{"type":"tool_use","name":"Write","input":{}}]}}',
    '{"type":"assistant","message":{"content":[{"type":"tool_use","name":"Read","input":{}}]}}',
    '{"type":"result","num_turns":4,"usage":{"input_tokens":10,"cache_creation_input_tokens":5,"cache_read_input_tokens":100,"output_tokens":7}}',
    '{"type":"adapter","reasoning_effort":"high"}',
  ].join("\n");

  it("counts tool uses by name and reads the result usage with the cache reads as cached input", () => {
    const u = parseAgentToolLog(LOG);
    expect(u.totalToolCalls).toBe(4);
    expect(u.shellCommands).toBe(2);
    expect(u.autosimShellCommands).toBe(1);
    expect(u.nonAutosimShellCommands).toBe(1);
    expect(u.fileChanges).toBe(1);
    expect(u.byKind).toEqual({ Bash: 2, Write: 1, Read: 1 });
    expect(u.tokens).toEqual({ inputTokens: 115, cachedInputTokens: 100, outputTokens: 7, reasoningOutputTokens: 0, totalTokens: 122 });
  });
});
