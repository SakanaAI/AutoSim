// Run-level meta-analysis aggregation for the run view (`autosim viz export`, key `meta`): agent tool
// use (from tool_calls.log), agent/eval timing and token usage (from trace.jsonl). Read-only against
// a completed run bundle.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { readToolUsage, type ToolUsage } from "../loop/toolUsage.js";
import { readAgentToolUsage, type AgentToolUsage } from "../loop/agentToolLog.js";

interface RunMeta {
  iterations: number;
  agentMs: number;
  evalMs: number;
  /** Distinct agent commands used in the run (one per run). */
  agents: string[];
  tokens: { inputTokens: number; outputTokens: number; totalTokens: number; samples: number };
  /** autosim shim calls (tool_calls.log). */
  toolUsage: ToolUsage;
  /** The agent's OWN tool calls — shell (autosim + non-autosim) + file edits — from the harvested
   *  codex/claude JSONL logs under attempts/. Complements toolUsage. */
  agentToolUsage: AgentToolUsage;
}

export function collectRunMeta(dir: string): RunMeta {
  const toolUsage = readToolUsage(dir);
  const agentToolUsage = readAgentToolUsage(dir);
  let iterations = 0;
  let agentMs = 0;
  let evalMs = 0;
  const agents = new Set<string>();
  const tokens = { inputTokens: 0, outputTokens: 0, totalTokens: 0, samples: 0 };
  try {
    for (const line of readFileSync(join(dir, "trace.jsonl"), "utf8").split("\n")) {
      if (!line.trim()) continue;
      const ev = JSON.parse(line);
      iterations += 1;
      if (ev.agent) agents.add(ev.agent);
      agentMs += ev.timingMs?.agent ?? 0;
      evalMs += ev.timingMs?.eval ?? 0;
      if (ev.tokens) {
        tokens.inputTokens += ev.tokens.inputTokens ?? 0;
        tokens.outputTokens += ev.tokens.outputTokens ?? 0;
        tokens.totalTokens += ev.tokens.totalTokens ?? 0;
        tokens.samples += 1;
      }
    }
  } catch {
    /* no trace — tool metrics still return */
  }
  return { iterations, agentMs, evalMs, agents: [...agents], tokens, toolUsage, agentToolUsage };
}
