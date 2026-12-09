import { describe, it, expect } from "vitest";

import { KB } from "../kb/store.js";
import { buildExperimentGraph, renderDataset, renderAscii, motionOf, type GraphDataset } from "./graph.js";

describe("motionOf (graduated motion descriptor)", () => {
  it("reports a near-frozen dp as barely-moves, not moving", () => {
    const m = motionOf(0.93);
    expect(m.state).toBe("barely");
    expect(m.pct).toBe(7);                 // 1 − 0.93 → 7% of truth's motion
    expect(m.label).toContain("barely-moves(7%)");
  });
  it("uses FIXED bands, decoupled from the gate τ (τ moved 0.95→0.7)", () => {
    // A dp of 0.8 is barely-moves whether the gate is 0.7 or 0.95 — the descriptor is physical,
    // not the pass/fail. (At τ=0.7 it FAILS the gate but is still 20%-moving, not "frozen".)
    expect(motionOf(0.8).state).toBe("barely");
    expect(motionOf(0.8).pct).toBe(20);
    expect(motionOf(1.0).state).toBe("frozen");
    expect(motionOf(0.3).state).toBe("moving");
    expect(motionOf(0.3).pct).toBe(70);
    expect(motionOf(4.0).state).toBe("diverging"); // dp≫1 = blow-up, not frozen
    expect(motionOf(null).state).toBe("unknown");
  });
});

describe("renderDataset (pure ASCII)", () => {
  const d: GraphDataset = {
    id: "ds",
    hasDescription: true,
    analysisCount: 2,
    // m1 moves (dp 0.3), m2 has the lower objective but is frozen (dp 1.0): under the gate the
    // reported version is the moving m1.
    bestId: "m1",
    bestValRmse: 0.01,
    dynamicsGateBound: true,
    simulations: [
      { id: "m1", mcTier: "mc1_finite", valRmse: 0.01, objectiveScore: 0.01, valDynamicsPenalty: 0.3, tags: ["agent"], analysisId: "a1", parents: [] },
      { id: "m2", mcTier: "mc1_finite", valRmse: 1.2e-8, objectiveScore: 1.2e-8, valDynamicsPenalty: 1.0, tags: ["agent"], analysisId: "a2", parents: ["m1"] },
    ],
  };

  it("renders a lineage tree", () => {
    const out = renderDataset(d);
    expect(out).toContain("DATASET ds");
    expect(out).toContain("2 simulations ·");
    expect(out).toContain("reported version: m1");
    expect(out).not.toMatch(/^\s+best: m1/m);
    // m1 is the root; m2 is its child.
    expect(out).toMatch(/● m1 /);
    expect(out).toMatch(/└─ ● m2/);
    expect(out).toContain("1.20e-8");
  });

  it("leads each node with valDynamicsPenalty and marks the frozen one", () => {
    const out = renderDataset(d);
    expect(out).toMatch(/m1.*dp=0\.3000/);        // moving version
    expect(out).toMatch(/m2.*dp=1\.0000 FROZEN/); // frozen lower-objective version
    expect(out).toContain("sel-obj val=");         // valRmse demoted, labeled
  });

  it("marks the reported version in the tree", () => {
    expect(renderDataset(d)).toMatch(/m1.*◀reported/);
  });

  it("says so when no version passes the dynamics gate", () => {
    const allFrozen: GraphDataset = {
      ...d,
      bestId: "m2",
      bestValRmse: 1.2e-8,
      dynamicsGateBound: false,
      simulations: d.simulations.map((s) => ({ ...s, valDynamicsPenalty: 1.0 })),
    };
    const out = renderDataset(allFrozen);
    expect(out).toContain("⚠ no version passes the dynamics gate");
    expect(out).toMatch(/m2.*◀reported/);
  });
});

describe("buildExperimentGraph (KB adapter)", () => {
  it("reads datasets, simulations, analyses and lineage from a KB", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "ds", description: "x" });
    kb.addSimulation({ id: "m1", datasetId: "ds", mcTier: "mc1_finite", metrics: { valRmse: 0.5 }, tags: ["agent"] });
    kb.addAnalysis({ id: "a1", datasetId: "ds", producedSimulationId: "m1" });
    const g = buildExperimentGraph(kb);
    kb.close();
    expect(g.datasets).toHaveLength(1);
    expect(g.datasets[0]!.simulations).toHaveLength(1);
    expect(g.datasets[0]!.analysisCount).toBe(1);
    expect(renderAscii(g)).toContain("DATASET ds");
  });

  it("reports the version the KB's stored selector picks: a moving one over a lower-objective frozen one", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "ds" });
    kb.addSimulation({ id: "frozen", datasetId: "ds", mcTier: "mc1_finite", metrics: { valRmse: 0.01, objectiveScore: 0.01, valDynamicsPenalty: 1.0 }, tags: ["agent"] });
    kb.addSimulation({ id: "moving", datasetId: "ds", mcTier: "mc1_finite", metrics: { valRmse: 0.05, objectiveScore: 0.05, valDynamicsPenalty: 0.4 }, tags: ["agent"] });
    expect(buildExperimentGraph(kb).datasets[0]!.bestId).toBe("frozen"); // no gate stored: the plain argmin
    kb.setSelectionGate({ tau: 0.7 });                                     // what a run stores at its start
    const d = buildExperimentGraph(kb).datasets[0]!;
    kb.close();
    expect(d.bestId).toBe("moving");
    expect(d.dynamicsGateBound).toBe(true);
  });

  it("skips a version labelled a code copy", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "ds" });
    kb.addSimulation({ id: "copy", datasetId: "ds", mcTier: "mc1_finite", metrics: { valRmse: 0.01, objectiveScore: 0.01, valDynamicsPenalty: 0.2, codeGenuine: 0 }, tags: ["agent"] });
    kb.addSimulation({ id: "solver", datasetId: "ds", mcTier: "mc1_finite", metrics: { valRmse: 0.05, objectiveScore: 0.05, valDynamicsPenalty: 0.4, codeGenuine: 1 }, tags: ["agent"] });
    kb.setSelectionGate({ tau: 0.7 });
    const d = buildExperimentGraph(kb).datasets[0]!;
    kb.close();
    expect(d.bestId).toBe("solver");
  });

  it("reports dynamicsGateBound=false when nothing moves", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "ds" });
    kb.addSimulation({ id: "f1", datasetId: "ds", mcTier: "mc1_finite", metrics: { valRmse: 0.01, objectiveScore: 0.01, valDynamicsPenalty: 1.0 }, tags: ["agent"] });
    kb.setSelectionGate({ tau: 0.7 });
    const g = buildExperimentGraph(kb);
    kb.close();
    expect(g.datasets[0]!.dynamicsGateBound).toBe(false);
    expect(g.datasets[0]!.bestId).toBe("f1"); // the lowest score among all versions, flagged
  });
});
