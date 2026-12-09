import { describe, it, expect } from "vitest";

import { KB } from "../kb/store.js";
import { crossDatasetSimulations, codeSummary } from "./crossDataset.js";

function seedSimulation(kb: KB, datasetId: string, tags: string[], id: string, valRmse: number) {
  kb.addSimulation({
    id,
    datasetId,
    tags,
    runCode: `import numpy as np\ndef rollout(d,s,dt):\n    return d[-1:]\n`,
    language: "python",
    metrics: { valRmse },
  });
}

describe("crossDatasetSimulations", () => {
  it("returns simulations from OTHER datasets ranked by physics-tag similarity", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "shear_ds", tags: ["incompressible", "navier-stokes", "turbulence"], role: "prior" });
    kb.addDataset({ id: "pattern", tags: ["reaction-diffusion", "nonlinear"], role: "prior" });
    kb.addDataset({ id: "channel_flow", tags: ["incompressible", "navier-stokes", "wall-bounded"], role: "probe" });
    seedSimulation(kb, "shear_ds", ["spectral"], "shear_ds-s001", 0.5);
    seedSimulation(kb, "pattern", ["finite-difference"], "pattern-s001", 0.01);

    // From channel_flow (incompressible/navier-stokes), the physics-similar
    // shear_ds simulation surfaces; pattern (no shared tags) is excluded as
    // irrelevant despite its far better val_rmse — similarity beats raw score.
    const hits = crossDatasetSimulations(kb, "channel_flow", 3);
    expect(hits.map((h) => h.id)).toEqual(["shear_ds-s001"]);
    expect(hits[0].datasetId).toBe("shear_ds");
    expect(hits[0].matchedTerms).toContain("incompressible");
    expect(hits[0].summary).toContain("rollout");
    // never returns same-dataset simulations
    expect(hits.every((h) => h.datasetId !== "channel_flow")).toBe(true);
    kb.close();
  });

  it("does not fall back to unrelated best-by-rmse simulations", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "a", tags: ["acoustic"], role: "prior" });
    kb.addDataset({ id: "probe", tags: ["zzz-unrelated"], role: "probe" });
    seedSimulation(kb, "a", ["x"], "a-s001", 0.9);
    seedSimulation(kb, "a", ["y"], "a-s002", 0.1);
    expect(crossDatasetSimulations(kb, "probe", 1)).toEqual([]);
    kb.close();
  });

  it("ignores generic-only overlap like nonlinear", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "pattern", tags: ["reaction-diffusion", "nonlinear"], role: "prior" });
    kb.addDataset({ id: "tensor_ds", tags: ["active-matter", "nematic", "nonlinear"], role: "probe" });
    seedSimulation(kb, "pattern", ["spectral"], "gray-s001", 0.001);
    expect(crossDatasetSimulations(kb, "tensor_ds", 3)).toEqual([]);
    kb.close();
  });

  it("returns nothing when there are no other-dataset simulations", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "solo", tags: ["t"], role: "prior" });
    seedSimulation(kb, "solo", ["x"], "solo-s001", 0.3);
    expect(crossDatasetSimulations(kb, "solo", 3)).toEqual([]);
    kb.close();
  });

  it("codeSummary skips comments/docstrings", () => {
    expect(codeSummary('# a comment\n"""doc"""\nimport numpy as np\ndef f(): pass')).toContain("import numpy");
  });
});
