import { describe, it, expect } from "vitest";
import { Dataset, Simulation, Analysis, Lineage } from "./records.js";
import { EvalResponse } from "./evalProtocol.js";
import { RunSpec } from "./runspec.js";

describe("KB record schemas", () => {
  it("applies defaults for a minimal dataset", () => {
    const d = Dataset.parse({ id: "cylinder" });
    expect(d.description).toBeNull();
    expect(d.tags).toEqual([]);
    expect(d.fieldNames).toEqual([]);
    expect(d.staticFieldNames).toEqual([]);
    expect(d.deadEnds).toEqual([]);
    expect(typeof d.createdAt).toBe("string");
  });

  it("defaults a simulation to active, no-gate, no parent analysis", () => {
    const m = Simulation.parse({ id: "m1", datasetId: "cylinder" });
    expect(m.mcTier).toBe("none");
    expect(m.language).toBe("python");
    expect(m.createdByAnalysisId).toBeNull();
    expect(m.metrics).toEqual({});
  });

  it("defaults an analysis to active with no produced simulation", () => {
    const a = Analysis.parse({ id: "a1", datasetId: "cylinder" });
    expect(a.producedSimulationId).toBeNull();
    expect(a.comparedSimulationIds).toEqual([]);
  });

  it("parses a lineage edge", () => {
    const l = Lineage.parse({ childId: "m2", parentId: "m1" });
    expect(l).toEqual({ childId: "m2", parentId: "m1" });
  });

  it("rejects a dataset with no id", () => {
    expect(() => Dataset.parse({})).toThrow();
  });

});

describe("eval protocol", () => {
  it("requires the gate booleans and defaults the rest", () => {
    const r = EvalResponse.parse({ ran: true, shapeOk: true, finite: true });
    expect(r.valRmse).toBeNull();
    expect(r.errorTrace.summary).toBe("");
  });
});

describe("run spec", () => {
  it("parses a minimal spec and applies defaults", () => {
    const s = RunSpec.parse({ id: "x", agent: "codex" });
    // 1e-4, not 1e-3: a correct-equations/wrong-discretization candidate scored 4.7e-03 on the
    // calibration problem, close enough to 1e-3 to risk an "excellent but wrong" terminal stop,
    // while both genuine solves there clear 1e-4 with ≥8x margin.
    expect(s.solvedRmse).toBe(1e-4);
    expect(s.previousKb).toBeNull();
    expect(s.iterations).toBe(0);
    expect(s.datasets).toEqual([]);
  });

  it("requires an agent", () => {
    expect(() => RunSpec.parse({ id: "x", agent: "" })).toThrow();
  });
});
