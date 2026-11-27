// The loop half of the library-adoption hatch: the spent-lineage set it hands to the analysis layer.

import { describe, it, expect } from "vitest";

import { KB } from "../kb/store.js";
import { StubEvalClient } from "../eval/stub.js";
import { runDiscovery } from "./discovery.js";
import { RunSpec } from "../protocol/runspec.js";
import type { AnalysisContext, AnalysisMethod, AnalysisResult } from "../analysis/method.js";
import { parseParentDeclarations } from "../analysis/extract.js";
import type { TraceEvent } from "./types.js";
import { StubSelection, type SelectionInput, type SelectionOutput } from "../analysis/iterationCalls.js";

/** A selection call that builds on the newest selectable version, so lineage edges form a chain. */
class LatestSelection extends StubSelection {
  override async select(input: SelectionInput): Promise<SelectionOutput> {
    const out = await super.select(input);
    return { ...out, parentId: input.tree.filter((n) => !n.isCheat).at(-1)?.id ?? null };
  }
}

/** Records every context it is handed and emits a candidate that declares the parent it was given,
 *  so lineage edges actually form. `adopt` makes each candidate declare an adoption. */
class RecordingAnalysis implements AnalysisMethod {
  readonly name = "recording";
  readonly seen: AnalysisContext[] = [];
  /** `adoptAt` = the iteration index whose candidate declares an adoption (-1 = never). Declaring at
   *  ONE iteration only is what makes the lineage-inheritance test falsifiable: a later candidate
   *  that declares nothing must still count as spent, through its ancestor. */
  constructor(private readonly adoptAt = -1) {}
  async run(ctx: AnalysisContext): Promise<AnalysisResult> {
    this.seen.push(ctx);
    const parent = ctx.bestSimulation;
    const runCode =
      `${parent ? `# PARENT: ${parent.id}\n` : ""}` +
      `${this.adoptAt === ctx.iteration && parent ? "# ADOPT: WaterLily\nusing WaterLily\n" : ""}` +
      `# iter ${ctx.iteration}\n`;
    return {
      candidate: { tags: ["agent"], runCode, language: ctx.language ?? "python" },
      comparedSimulationIds: [],
      findings: "",
      parents: parseParentDeclarations(runCode).ids.map((id) => ({ id })),
    };
  }
}

async function run(
  spec: Record<string, unknown>,
  method = new RecordingAnalysis(),
  preload?: (kb: KB) => void,
) {
  const kb = new KB(":memory:");
  preload?.(kb);
  const trace: TraceEvent[] = [];
  const full = RunSpec.parse({
    id: "r", datasets: [{ id: "ds" }], agent: "a",
    iterations: 3, ...spec,
  });
  await runDiscovery(
    { kb, evalClient: new StubEvalClient(), method, selector: new LatestSelection() },
    full,
    { onTrace: (e) => trace.push(e) },
  );
  return { kb, method, trace };
}

describe("the library-adoption hatch: the spent-lineage set the loop computes", () => {
  it("ONE adopting node spends the increment for its DESCENDANTS, not only for itself", async () => {
    // Only iteration 1 declares `# ADOPT:`; iterations 2 and 3 build on it declaring nothing.
    const { method } = await run(
      { iterations: 4 },
      new RecordingAnalysis(1),
    );
    // Iteration 0 is a root with no parent: nothing declared, nothing spent.
    expect([...(method.seen[0]!.adoptionSpentParents ?? [])]).toEqual([]);
    expect([...(method.seen[1]!.adoptionSpentParents ?? [])]).toEqual([]);
    // ds-s002 adopted at iteration 1…
    expect([...(method.seen[2]!.adoptionSpentParents ?? [])].sort()).toEqual(["ds-s002"]);
    // …and ds-s003, which declared NOTHING, is spent through its ancestor. ds-s001 (the root, which
    // predates the adoption) is NOT spent — the walk goes up the lineage, not across the dataset.
    expect([...(method.seen[3]!.adoptionSpentParents ?? [])].sort()).toEqual(["ds-s002", "ds-s003"]);
  });

  it("a lineage that never adopts never becomes spent", async () => {
    const { method } = await run(
      { iterations: 4 }, new RecordingAnalysis(-1),
    );
    expect(method.seen.every((c) => (c.adoptionSpentParents ?? new Set()).size === 0)).toBe(true);
  });
});
