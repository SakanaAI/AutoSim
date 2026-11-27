import { describe, it, expect } from "vitest";

import { KB } from "../kb/store.js";
import { StubEvalClient } from "../eval/stub.js";
import { runDiscovery } from "./discovery.js";
import { RunSpec } from "../protocol/runspec.js";
import type { AnalysisContext, AnalysisMethod, AnalysisResult } from "../analysis/method.js";

// A recording method: captures every AnalysisContext + emits a unique candidate per call so the KB grows.
class RecordingAnalysis implements AnalysisMethod {
  readonly name = "recording";
  readonly seen: AnalysisContext[] = [];
  async run(ctx: AnalysisContext): Promise<AnalysisResult> {
    this.seen.push(ctx);
    return {
      candidate: { tags: ["numerical"], runCode: `# iter ${ctx.iteration}\n`, language: "python" },
      comparedSimulationIds: [],
      findings: "",
      parents: [],
    };
  }
}

function runWith(spec: Partial<Record<string, unknown>>) {
  const kb = new KB(":memory:");
  const method = new RecordingAnalysis();
  const full = RunSpec.parse({
    id: "d", datasets: [{ id: "ds" }], agent: "a",
    iterations: 4, ...spec,
  });
  return runDiscovery({ kb, evalClient: new StubEvalClient(), method }, full).then(() => {
    const out = { seen: method.seen, kb };
    return out;
  });
}

describe("context levers and declared parents", () => {
  it("the context carries no prompt-lever switches; a dataset without a rubric shows none", async () => {
    const { seen, kb } = await runWith({});
    expect(seen[0]!.rubric).toBeNull();
    expect("operatorsEnabled" in (seen[0] as object)).toBe(false);
    expect("facetSurfaceEnabled" in (seen[0] as object)).toBe(false);
    kb.close();
  });

  it("an agent-declared parent resolves + lands in the lineage tree", async () => {
    // A method that declares a parent on iter>0, plus a structured operator in the code.
    const kb = new KB(":memory:");
    class DeclaringAnalysis implements AnalysisMethod {
      readonly name = "declaring";
      async run(ctx: AnalysisContext): Promise<AnalysisResult> {
        const declared = ctx.iteration === 0 ? [] : [{ id: "cyl-s001" }];
        const parentHeader = ctx.iteration === 0 ? "" : "# PARENT: cyl-s001\n";
        return {
          candidate: {
            tags: ["agent", "codex"],
            runCode: `${parentHeader}# OPERATOR: tune\ndef rollout(w,s,dt,n):\n    return w\n`,
            language: "python",
          },
          comparedSimulationIds: declared.map((d) => d.id),
          findings: "", parents: declared,
        };
      }
    }
    const spec = RunSpec.parse({
      id: "d", datasets: [{ id: "cyl" }], agent: "a",
      iterations: 2,
    });
    await runDiscovery({ kb, evalClient: new StubEvalClient(), method: new DeclaringAnalysis() }, spec);
    // iter1's child (cyl-s002) has a lineage edge to its declared parent.
    expect(kb.parentsOf("cyl-s002")).toEqual(["cyl-s001"]);
    // the analysis persists the resolved compared id + the DECLARED operator (not the heuristic default).
    const a = kb.listAnalyses({ datasetId: "cyl" }).find((x) => x.producedSimulationId === "cyl-s002");
    expect(a?.comparedSimulationIds).toEqual(["cyl-s001"]);
    expect(a?.recommendedOperator).toBe("tune");
    kb.close();
  });
});

// ── metric battery seeding ─────────────────────────────────────────────────
// The seeding call must sit OUTSIDE ensureDataset's `if (kb.getDataset(id)) return;` guard:
// seedForRun (cli/commands/run.ts) creates every dataset from seed.json BEFORE the loop, so inside
// the guard the battery would never be written in a seeded run. A test that constructs an EMPTY kb
// cannot see this, so these tests pre-seed the dataset.
describe("metric battery seeding survives a pre-seeded dataset", () => {
  async function runWithPreseeded(datasetId: string, spec: Record<string, unknown> = {}) {
    const kb = new KB(":memory:");
    kb.addDataset({ id: datasetId, description: null, tags: [] }); // what seedForRun does
    expect(kb.getDataset(datasetId)!.metrics).toEqual([]);          // precondition: empty
    const full = RunSpec.parse({
      id: "d", datasets: [{ id: datasetId }], agent: "a",
      iterations: 1, ...spec,
    });
    await runDiscovery(
      { kb, evalClient: new StubEvalClient(), method: new RecordingAnalysis() }, full);
    return kb;
  }

  it("seeds the battery even when the dataset already exists (the production path)", async () => {
    const kb = await runWithPreseeded("preseeded_ds");
    const names = kb.getDataset("preseeded_ds")!.metrics.map((m) => m.name);
    expect(names.length).toBeGreaterThan(0);
    expect(names).toContain("tvrMinObs");
    expect(names).toContain("tvrMaxObs"); // both sides of A5's band
  });

  it("still seeds when the dataset is created in-loop (the pre-existing path)", async () => {
    const kb = new KB(":memory:");
    await runDiscovery({ kb, evalClient: new StubEvalClient(), method: new RecordingAnalysis() },
      RunSpec.parse({ id: "d", datasets: [{ id: "inloop_ds" }], agent: "a",
        iterations: 1 }));
    const names = kb.getDataset("inloop_ds")!.metrics.map((m) => m.name);
    expect(names).toContain("tvrMaxObs");
  });
});
