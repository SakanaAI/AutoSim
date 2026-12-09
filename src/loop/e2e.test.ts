// End-to-end smoke: build a run spec from the flags of `autosim run`, run the full discovery loop on
// an in-memory KB with the stub eval + stub analysis, and assert the KB is populated as expected.

import { describe, it, expect } from "vitest";
import { KB } from "../kb/store.js";
import { StubEvalClient } from "../eval/stub.js";
import { StubAnalysis } from "../analysis/stub.js";
import { runDiscovery } from "./discovery.js";
import { buildRunSpec } from "../cli/commands/run.js";

describe("end-to-end skeleton run", () => {
  it("runs two datasets on one KB and populates it", async () => {
    // A second dataset, so this smoke exercises the multi-dataset list.
    const spec = buildRunSpec({ datasets: "rotation,e2e_second_dataset", agent: "reference", iterations: 1 });
    const kb = new KB(":memory:");
    const result = await runDiscovery(
      { kb, evalClient: new StubEvalClient(), method: new StubAnalysis() },
      spec,
    );

    // Every dataset gets the SAME per-dataset budget: there is no prior/probe asymmetry.
    expect(result.iterations).toHaveLength(spec.datasets.length * spec.iterations);
    expect(result.admitted).toBeGreaterThan(0);

    // One agent per run, no round-robin.
    expect(new Set(result.iterations.map((l) => l.agent))).toEqual(new Set([spec.agent]));

    for (const d of spec.datasets) expect(kb.bestSimulation(d.id)).not.toBeNull();
    kb.close();
  });
});
