import { describe, it, expect } from "vitest";
import { parseToolUsage, topN } from "./toolUsage.js";

describe("toolUsage", () => {
  it("aggregates tool calls, CLI tools, agents, and entity access from the TSV log", () => {
    const log = [
      '1700000000\tcodex\t0\tkb query "advection wake"\tgeneration',
      "1700000001\tcodex\t0\tsimulation show cylinder-s002\tgeneration",
      "1700000002\tcodex\t0\tsimulation best --dataset cylinder\tgeneration",
      "1700000003\tclaude\t0\tcalibration ls --dataset cylinder\tgeneration",
      "1700000004\tcodex\t0\tsimulation show cylinder-s002\tgeneration",
      "",
    ].join("\n");
    const u = parseToolUsage(log);
    expect(u.totalCalls).toBe(5);
    expect(u.byTool["simulation show"]).toBe(2);
    expect(u.byTool["kb query"]).toBe(1);
    expect(u.byTool["calibration ls"]).toBe(1);
    expect(u.byAgent.codex).toBe(4);
    expect(u.byAgent.claude).toBe(1);
    // only KB-id-shaped tokens count as entity access; "cylinder" (a --dataset value) does not.
    expect(u.entityAccess["cylinder-s002"]).toBe(2);
    expect(u.entityAccess.cylinder).toBeUndefined();
    expect(topN(u.byTool, 1)[0]!.key).toBe("simulation show");
  });

  it("returns empty usage for an empty log", () => {
    const u = parseToolUsage("");
    expect(u.totalCalls).toBe(0);
    expect(topN(u.byTool, 5)).toEqual([]);
  });

  it("attributes calls per iteration and per call kind", () => {
    const log = [
      '1700000000\tcodex\t0\tkb query "wake"\tgeneration',
      "1700000001\tcodex\t0\tsimulation show cylinder-s002\tgeneration",
      "1700000002\tcodex\t3\tsimulation best --dataset cylinder\tselection",
      "1700000003\tcodex\t3\tkb seed\tselection",                  // a refused call is logged too
      "1700000004\tcodex\t3\tdataset ls\tsummary",
      "1700000005\tcodex\t\tdataset ls\tgeneration",               // no iteration: totals only
      "",
    ].join("\n");
    const u = parseToolUsage(log);
    expect(u.totalCalls).toBe(6);
    expect(u.byTool["simulation show"]).toBe(1);       // argv read from column 4
    expect(u.entityAccess["cylinder-s002"]).toBe(1);   // entity id still detected
    expect(u.byIteration).toEqual({ "0": 2, "3": 3 });
    expect(u.byCall).toEqual({ generation: 3, selection: 2, summary: 1 });
  });

  it("skips a line with fewer than five columns", () => {
    const u = parseToolUsage("1700000000\tcodex\t1\tkb query wake\n");
    expect(u.totalCalls).toBe(0);
  });
});
