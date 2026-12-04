// Meta-analysis of agent tool use within a run. The injected `autosim` shim
// (`shimScript` in src/analysis/shimGuard.ts, installed by every agent call given a KB) appends one
// TSV line per call to tool_calls.log in the bundle dir:
//   `<epoch>\t<agent>\t<iteration>\t<argv>\t<call kind>`
// This yields per-run AND per-iteration metrics — how many tool calls, which CLI tools, which KB
// entities the agent reached for, and per-iteration counts.
// (Token usage is deliberately out of scope here; it lives in the agent CLI.)

import { readFileSync } from "node:fs";
import { join } from "node:path";

export interface ToolUsage {
  /** Total `autosim` tool invocations the agent made. */
  totalCalls: number;
  /** Count per CLI tool, keyed by "group subcommand" (e.g. "simulation show"). */
  byTool: Record<string, number>;
  /** Count per agent (a run uses one agent, but the log is agent-tagged). */
  byAgent: Record<string, number>;
  /** KB entity id -> times referenced in a tool call (simulations/analyses/calibrations). */
  entityAccess: Record<string, number>;
  /** Autosim tool calls per iteration (iteration index as string -> count). A line with an empty
   *  iteration column (a call outside an iteration) counts in `totalCalls` only. */
  byIteration: Record<string, number>;
  /** Calls per call kind (`generation`, `selection`, `summary`), from the fifth column. */
  byCall: Record<string, number>;
}

// Simulation/analysis/calibration ids look like `<dataset>-v1` / `-a002` / `-c003`; simulation ids
// of runs made before the `v` form look like `<dataset>-s001`.
const ID_RE = /^[A-Za-z0-9_]+-[vsac]\d+$/;

function emptyToolUsage(): ToolUsage {
  return { totalCalls: 0, byTool: {}, byAgent: {}, entityAccess: {}, byIteration: {}, byCall: {} };
}

/** Parse the TSV tool-call log (epoch, agent, iteration, argv, call kind) into aggregate,
 *  per-iteration and per-call-kind usage metrics. A line with fewer columns is skipped. */
export function parseToolUsage(text: string): ToolUsage {
  const u = emptyToolUsage();
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    const parts = line.split("\t");
    if (parts.length < 5) continue;
    const agent = parts[1] || "?";
    const iter = parts[2] ?? "";
    const toks = (parts[3] ?? "").trim().split(/\s+/).filter(Boolean);
    if (toks.length === 0) continue;
    u.totalCalls += 1;
    if (iter !== "") u.byIteration[iter] = (u.byIteration[iter] ?? 0) + 1;
    const call = parts[4]!.trim() || "?";
    u.byCall[call] = (u.byCall[call] ?? 0) + 1;
    u.byAgent[agent] = (u.byAgent[agent] ?? 0) + 1;
    const group = toks[0]!;
    const sub = toks[1] && !toks[1].startsWith("-") ? toks[1] : "";
    const tool = sub ? `${group} ${sub}` : group;
    u.byTool[tool] = (u.byTool[tool] ?? 0) + 1;
    for (const t of toks.slice(1)) {
      if (ID_RE.test(t)) u.entityAccess[t] = (u.entityAccess[t] ?? 0) + 1;
    }
  }
  return u;
}

/** Read + parse tool_calls.log from a run bundle dir (empty usage if absent). */
export function readToolUsage(dir: string): ToolUsage {
  try {
    return parseToolUsage(readFileSync(join(dir, "tool_calls.log"), "utf8"));
  } catch {
    return emptyToolUsage();
  }
}

/** Top-N entries of a count map, highest first. */
export function topN(counts: Record<string, number>, n: number): { key: string; count: number }[] {
  return Object.entries(counts)
    .sort((a, b) => b[1] - a[1])
    .slice(0, n)
    .map(([key, count]) => ({ key, count }));
}
