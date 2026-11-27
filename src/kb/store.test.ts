import { describe, it, expect, beforeEach } from "vitest";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { KB } from "./store.js";

function freshKb(): KB {
  return new KB(":memory:");
}

describe("KB store", () => {
  let kb: KB;
  beforeEach(() => {
    kb = freshKb();
    kb.addDataset({
      id: "cylinder",
      description: "flow past a cylinder",
      tags: ["fluids"],
      fieldNames: ["density", "velocity_x"],
      staticFieldNames: ["solid_mask"],
    });
  });

  it("round-trips a dataset incl. field names (used to name per-field diagnostics)", () => {
    const d = kb.getDataset("cylinder");
    expect(d?.description).toBe("flow past a cylinder");
    expect(d?.tags).toEqual(["fluids"]);
    expect(d?.fieldNames).toEqual(["density", "velocity_x"]);
    expect(d?.staticFieldNames).toEqual(["solid_mask"]);
    expect(kb.listDatasets()).toHaveLength(1);
  });

  it("round-trips a simulation with JSON tags + metrics", () => {
    kb.addSimulation({ id: "m1", datasetId: "cylinder", tags: ["numerical", "spectral"], metrics: { valRmse: 0.5 } });
    const m = kb.getSimulation("m1");
    expect(m?.tags).toEqual(["numerical", "spectral"]);
    expect(m?.metrics.valRmse).toBe(0.5);
  });

  it("round-trips a calibration", () => {
    kb.addSimulation({ id: "m1", datasetId: "cylinder" });
    kb.addCalibration({ id: "c1", datasetId: "cylinder", code: "def fit(train): ...", simulationIds: ["m1"], findings: "k=1" });
    const c = kb.getCalibration("c1");
    expect(c?.simulationIds).toEqual(["m1"]);
    expect(kb.listCalibrations({ datasetId: "cylinder" })).toHaveLength(1);
  });

  it("picks the best active simulation by lowest valRmse", () => {
    kb.addSimulation({ id: "m1", datasetId: "cylinder", metrics: { valRmse: 0.9 } });
    kb.addSimulation({ id: "m2", datasetId: "cylinder", metrics: { valRmse: 0.2 } });
    kb.addSimulation({ id: "m3", datasetId: "cylinder", metrics: {} }); // no metric → Infinity
    expect(kb.bestSimulation("cylinder")?.id).toBe("m2");
  });

  describe("dynamics-gate selection", () => {
    // The objective problem in one KB: a frozen persistence carrier with the BEST valRmse, and a
    // genuine solver that actually evolves but scores worse. Ungated selection picks the frozen one.
    const seedObjectiveTrap = () => {
      kb.addSimulation({ id: "frozen", datasetId: "cylinder", metrics: { valRmse: 0.041, valDynamicsPenalty: 1.0 } });
      kb.addSimulation({ id: "solver", datasetId: "cylinder", metrics: { valRmse: 0.10, valDynamicsPenalty: 0.3 } });
    };

    it("gate OFF (default) is byte-identical: the frozen carrier wins on valRmse", () => {
      seedObjectiveTrap();
      expect(kb.bestSimulation("cylinder")?.id).toBe("frozen");
      expect(kb.bestSimulationGate("cylinder")).toEqual({ simulation: expect.objectContaining({ id: "frozen" }), gateBound: true, skipped: [] });
    });

    it("gate ON prefers the moving solver over the lower-RMSE frozen carrier", () => {
      seedObjectiveTrap();
      kb.setSelectionGate({ tau: 0.95 });
      expect(kb.bestSimulation("cylinder")?.id).toBe("solver");
      expect(kb.bestSimulationGate("cylinder")?.gateBound).toBe(true);
    });

    it("the exactly-1.0000 frozen carrier is excluded at the default tau (boundary case)", () => {
      kb.addSimulation({ id: "frozen", datasetId: "cylinder", metrics: { valRmse: 0.01, valDynamicsPenalty: 1.0 } });
      kb.addSimulation({ id: "barely", datasetId: "cylinder", metrics: { valRmse: 0.30, valDynamicsPenalty: 0.949 } });
      kb.setSelectionGate({ tau: 0.95 });
      expect(kb.bestSimulation("cylinder")?.id).toBe("barely");
    });

    it("all-frozen run → falls back to the ungated argmin, flagged gateBound=false (frozen-carrier trap)", () => {
      kb.addSimulation({ id: "f1", datasetId: "cylinder", metrics: { valRmse: 0.04, valDynamicsPenalty: 1.0 } });
      kb.addSimulation({ id: "f2", datasetId: "cylinder", metrics: { valRmse: 0.09, valDynamicsPenalty: 1.0 } });
      kb.setSelectionGate({ tau: 0.95 });
      const g = kb.bestSimulationGate("cylinder");
      expect(g?.simulation.id).toBe("f1"); // still the best-RMSE carrier — the loop always has a parent
      expect(g?.gateBound).toBe(false);    // but surfaced as a fallback, never silent
    });

    it("a null-penalty sim does not pass the gate (unknown motion)", () => {
      kb.addSimulation({ id: "unknown", datasetId: "cylinder", metrics: { valRmse: 0.02 } }); // no penalty
      kb.addSimulation({ id: "mover", datasetId: "cylinder", metrics: { valRmse: 0.08, valDynamicsPenalty: 0.5 } });
      kb.setSelectionGate({ tau: 0.95 });
      expect(kb.bestSimulation("cylinder")?.id).toBe("mover");
    });

    it("clearing the gate (null) restores the plain argmin", () => {
      seedObjectiveTrap();
      kb.setSelectionGate({ tau: 0.95 });
      expect(kb.bestSimulation("cylinder")?.id).toBe("solver");
      kb.setSelectionGate(null);
      expect(kb.bestSimulation("cylinder")?.id).toBe("frozen");
    });

    it("empty active set returns null under the gate", () => {
      kb.setSelectionGate({ tau: 0.95 });
      expect(kb.bestSimulation("cylinder")).toBeNull();
      expect(kb.bestSimulationGate("cylinder")).toBeNull();
    });

    it("a version whose validation rollout went non-finite is not the best while a finite one exists", () => {
      // A rollout cut to its finite leading steps scores lower because it stops before the error grows
      // (measured: 7.23 over the steps before divergence against 9.54 for a finite version over 32 steps).
      kb.addSimulation({ id: "cut", datasetId: "cylinder", metrics: { valRmse: 7.23, valNScoredIc: 0, valNTotalIc: 8 } });
      kb.addSimulation({ id: "finite", datasetId: "cylinder", metrics: { valRmse: 9.54, valNScoredIc: 8, valNTotalIc: 8, valDynamicsPenalty: 0.98 } });
      expect(kb.bestSimulation("cylinder")?.id).toBe("finite");
      // Under the gate with no version passing (the luna runs of the defect): the fallback argmin ranks
      // the finite versions only.
      kb.setSelectionGate({ tau: 0.7 });
      expect(kb.bestSimulationGate("cylinder")).toEqual({
        simulation: expect.objectContaining({ id: "finite" }), gateBound: false,
        skipped: [{ simulationId: "cut", score: 7.23, reason: expect.stringContaining("non-finite on 8 of 8 cases") }],
      });
      expect(kb.bestSimulationGate("cylinder", null)?.simulation.id).toBe("finite");
    });

    it("a non-finite version is ranked when no version stayed finite (a pick from a non-empty set)", () => {
      kb.addSimulation({ id: "cutA", datasetId: "cylinder", metrics: { valRmse: 8.1, valNScoredIc: 1, valNTotalIc: 8 } });
      kb.addSimulation({ id: "cutB", datasetId: "cylinder", metrics: { valRmse: 7.2, valNScoredIc: 0, valNTotalIc: 8 } });
      expect(kb.bestSimulation("cylinder")?.id).toBe("cutB");
      // A record without the counts (older KB) reads as finite.
      kb.addSimulation({ id: "nocount", datasetId: "cylinder", metrics: { valRmse: 30 } });
      expect(kb.bestSimulation("cylinder")?.id).toBe("nocount");
    });

    it("bestSimulationGate takes an explicit gate override without mutating run state", () => {
      kb.addSimulation({ id: "frozen", datasetId: "cylinder", metrics: { valRmse: 0.01, valDynamicsPenalty: 1.0 } });
      kb.addSimulation({ id: "mover", datasetId: "cylinder", metrics: { valRmse: 0.20, valDynamicsPenalty: 0.3 } });
      // No run gate configured. An explicit null forces the ungated (objective) pick; an explicit
      // config computes the gated pick — both WITHOUT touching the instance gate (retention uses this).
      expect(kb.bestSimulationGate("cylinder", null)?.simulation.id).toBe("frozen");
      expect(kb.bestSimulationGate("cylinder", { tau: 0.95 })?.simulation.id).toBe("mover");
      expect(kb.bestSimulationGate("cylinder", { tau: 0.95 })?.gateBound).toBe(true);
      expect(kb.bestSimulation("cylinder")?.id).toBe("frozen"); // instance gate still off
    });

    it("lists each skipped version with a lower score and its reason, lowest score first", () => {
      kb.addSimulation({ id: "copy", datasetId: "cylinder", metrics: { valRmse: 0.001, valDynamicsPenalty: 0.2, codeGenuine: 0 } });
      kb.addSimulation({ id: "frozen", datasetId: "cylinder", metrics: { valRmse: 0.01, valDynamicsPenalty: 1.0 } });
      kb.addSimulation({ id: "unknown", datasetId: "cylinder", metrics: { valRmse: 0.02 } });
      kb.addSimulation({ id: "solver", datasetId: "cylinder", metrics: { valRmse: 0.05, valDynamicsPenalty: 0.3 } });
      kb.addSimulation({ id: "worse", datasetId: "cylinder", metrics: { valRmse: 0.5, valDynamicsPenalty: 1.0 } });
      kb.setSelectionGate({ tau: 0.7 });
      const g = kb.bestSimulationGate("cylinder")!;
      expect(g.simulation.id).toBe("solver");
      // "worse" has a higher score than the pick, so it was not skipped.
      expect(g.skipped.map((s) => s.simulationId)).toEqual(["copy", "frozen", "unknown"]);
      expect(g.skipped[0]!.reason).toMatch(/^codeGenuine 0/);
      expect(g.skipped[1]!.reason).toMatch(/^valDynamicsPenalty 1\.00 is not below 0\.7/);
      expect(g.skipped[2]!.reason).toMatch(/^valDynamicsPenalty unknown/);
      expect(kb.selectionRule()).toContain("valDynamicsPenalty is below 0.7");
      kb.setSelectionGate(null);
      expect(kb.bestSimulationGate("cylinder")).toEqual({ simulation: expect.objectContaining({ id: "copy" }), gateBound: true, skipped: [] });
      expect(kb.selectionRule()).not.toContain("valDynamicsPenalty");
    });

    it("the run's gate is stored in the KB, so a later open of the file reports the same version", () => {
      const dir = mkdtempSync(join(tmpdir(), "kb-gate-"));
      try {
        const path = join(dir, "kb.sqlite");
        const run = new KB(path);
        run.addDataset({ id: "cylinder", description: "flow past a cylinder" });
        run.addSimulation({ id: "frozen", datasetId: "cylinder", metrics: { valRmse: 0.01, valDynamicsPenalty: 1.0 } });
        run.addSimulation({ id: "mover", datasetId: "cylinder", metrics: { valRmse: 0.20, valDynamicsPenalty: 0.3 } });
        expect(new KB(path).bestSimulation("cylinder")?.id).toBe("frozen"); // no run gate stored yet
        run.setSelectionGate({ tau: 0.7 });
        expect(run.bestSimulation("cylinder")?.id).toBe("mover");
        // What `simulation best`, `kb status` and `viz graph` open: a writable and a read-only handle.
        expect(new KB(path).bestSimulation("cylinder")?.id).toBe("mover");
        const readOnly = KB.openReadOnly(path);
        expect(readOnly.bestSimulationGate("cylinder")).toMatchObject({
          simulation: { id: "mover" }, skipped: [{ simulationId: "frozen" }],
        });
        readOnly.close();
        // A later run without the gate stores that too.
        run.setSelectionGate(null);
        expect(new KB(path).bestSimulation("cylinder")?.id).toBe("frozen");
        run.close();
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });
  });

  describe("pluggable selection scalar", () => {
    it("default selectionScore = objectiveScore ?? valRmse (byte-identical to pre-0025)", () => {
      expect(kb.selectionScore({ valRmse: 0.3 })).toBe(0.3);
      expect(kb.selectionScore({ valRmse: 0.3, objectiveScore: 0.5 })).toBe(0.5); // objectiveScore wins
      expect(kb.selectionScore({})).toBe(Infinity); // nulls last
    });

    it("a configured scalar overrides valRmse at bestSimulation", () => {
      kb.addSimulation({ id: "lowVal", datasetId: "cylinder", metrics: { valRmse: 0.01, valDynamicsPenalty: 1.0 } });
      kb.addSimulation({ id: "mover", datasetId: "cylinder", metrics: { valRmse: 0.20, valDynamicsPenalty: 0.2 } });
      // Default: lowVal wins on valRmse.
      expect(kb.bestSimulation("cylinder")?.id).toBe("lowVal");
      // Rank by dynamics penalty instead (lower = more motion): mover wins despite worse valRmse.
      kb.setSelectionPolicy({ scalar: (m) => m.valDynamicsPenalty ?? Infinity });
      expect(kb.bestSimulation("cylinder")?.id).toBe("mover");
      expect(kb.selectionScore({ valDynamicsPenalty: 0.2 })).toBe(0.2);
    });

    it("setSelectionGate touches ONLY the gate — a configured scalar survives", () => {
      kb.setSelectionPolicy({ scalar: () => 42 });
      kb.setSelectionGate({ tau: 0.9 }); // must not clobber the scalar
      expect(kb.selectionScore({ valRmse: 0.1 })).toBe(42);
    });

    it("setSelectionPolicy(null) clears both scalar and gate", () => {
      kb.setSelectionPolicy({ scalar: () => 42, gate: { tau: 0.9 } });
      kb.setSelectionPolicy(null);
      expect(kb.selectionScore({ valRmse: 0.1 })).toBe(0.1); // back to default
      kb.addSimulation({ id: "f", datasetId: "cylinder", metrics: { valRmse: 0.04, valDynamicsPenalty: 1.0 } });
      expect(kb.bestSimulationGate("cylinder")?.gateBound).toBe(true); // gate cleared → no fallback flag
    });
  });

  it("lists the parents and children of a lineage edge", () => {
    for (const id of ["m1", "m2", "m3"]) kb.addSimulation({ id, datasetId: "cylinder" });
    kb.addLineage({ childId: "m2", parentId: "m1" });
    kb.addLineage({ childId: "m3", parentId: "m2" });
    kb.addLineage({ childId: "m1", parentId: "m3" }); // cycle
    expect(kb.parentsOf("m3")).toEqual(["m2"]);
    expect(kb.childrenOf("m1")).toEqual(["m2"]);
  });

  it("appends dead-end notes to a dataset", () => {
    kb.appendDeadEnd("cylinder", "spectral simulations diverge at high Re");
    kb.appendDeadEnd("cylinder", "pure-advection underfits the wake");
    expect(kb.getDataset("cylinder")?.deadEnds).toHaveLength(2);
  });

  it("accumulates discovered facts (de-duped) on a dataset", () => {
    kb.appendDiscovered("cylinder", "advection-dominated wake");
    kb.appendDiscovered("cylinder", "advection-dominated wake"); // dup ignored
    kb.appendDiscovered("cylinder", "pressure slaved to velocity divergence");
    expect(kb.getDataset("cylinder")?.discovered).toEqual([
      "advection-dominated wake",
      "pressure slaved to velocity divergence",
    ]);
  });

  it("round-trips an analysis and links its produced simulation", () => {
    kb.addSimulation({ id: "m1", datasetId: "cylinder" });
    kb.addAnalysis({ id: "a1", datasetId: "cylinder", comparedSimulationIds: ["m1"], producedSimulationId: "m2", findings: "tried SR" });
    const a = kb.getAnalysis("a1");
    expect(a?.comparedSimulationIds).toEqual(["m1"]);
    expect(a?.producedSimulationId).toBe("m2");
  });

  it("round-trips observations and evidence-bearing analysis deltas", () => {
    kb.addObservation({
      id: "cylinder-o-data",
      datasetId: "cylinder",
      toolName: "profile",
      toolVersion: "observation-profile/2",
      scope: "train",
      measurements: { cadence: 0.1 },
      summary: "stored-frame cadence measured",
      applicability: { status: "valid", reason: "tonal training wake" },
      provenance: { split: "train", sampleCount: 4 },
    });
    kb.addAnalysis({
      id: "a-observed",
      datasetId: "cylinder",
      observationIds: ["cylinder-o-data"],
      hypothesis: "The frame advance is too small.",
      proposedChange: "Increase only frame advance.",
      expectedChanges: { valShedFreqPred: "increase" },
      predictionResults: {
        valShedFreqPred: {
          expected: "increase",
          parent: 0.2,
          child: 0.4,
          delta: 0.2,
          status: "supported",
          reason: "measured increase",
        },
      },
    });
    expect(kb.getObservation("cylinder-o-data")?.measurements).toEqual({ cadence: 0.1 });
    expect(kb.listObservations({ datasetId: "cylinder", status: "complete" })).toHaveLength(1);
    expect(kb.getAnalysis("a-observed")?.predictionResults.valShedFreqPred?.status).toBe("supported");
  });

  it("round-trips the direction-judgment fields on an analysis (default unknown)", () => {
    kb.addAnalysis({ id: "a1", datasetId: "cylinder", producedSimulationId: "m1", findings: "x" });
    const dflt = kb.getAnalysis("a1");
    expect(dflt?.failureMode).toBe("unknown");
    expect(dflt?.recommendedOperator).toBe("unknown");

    kb.addAnalysis({
      id: "a2", datasetId: "cylinder", producedSimulationId: "m2", findings: "y",
      failureMode: "blowup", recommendedOperator: "tune",
    });
    const a = kb.getAnalysis("a2");
    expect(a?.failureMode).toBe("blowup");
    expect(a?.recommendedOperator).toBe("tune");
  });

  it("round-trips the dataset rubric (null by default)", () => {
    expect(kb.getDataset("cylinder")?.rubric).toBeNull();
    kb.addDataset({
      id: "foil",
      rubric: { components: ["advection", "projection"], cheatSignatures: ["frame-shift"], notes: "n" },
    });
    const r = kb.getDataset("foil")?.rubric;
    expect(r?.components).toEqual(["advection", "projection"]);
    expect(r?.cheatSignatures).toEqual(["frame-shift"]);
    expect(r?.notes).toBe("n");
  });
});
