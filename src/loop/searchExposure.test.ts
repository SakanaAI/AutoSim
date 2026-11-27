// Search exposure. Two properties:
//   - per-metric bests are surfaced, so a run cannot end worse than its own best with no signal;
//   - the related-sims list refreshes, so it does not freeze at the first five admitted sims.

import { describe, it, expect, beforeEach } from "vitest";
import { KB } from "../kb/store.js";
import { StubAnalysis } from "../analysis/stub.js";
import { runIteration } from "./discovery.js";
import type { EvalClient } from "../eval/client.js";
import type { AnalysisMethod, AnalysisContext } from "../analysis/method.js";
import type { TraceEvent } from "./types.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import { buildAgentPromptDetailed } from "../analysis/prompt.js";

function evalOf(valRmse: number, extra: Record<string, unknown> = {}): EvalClient {
  return {
    async evaluate() {
      return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse, rolloutHorizon: 16, ...extra });
    },
  };
}

let uniq = 0;
/** Captures the context it was handed, and emits DISTINCT code each call (so admitted sims accumulate
 *  as separate active nodes) declaring whatever parent/operator header the test set. */
class DeclaringAnalysis implements AnalysisMethod {
  seen: AnalysisContext[] = [];
  constructor(private readonly header = "") {}
  async run(ctx: AnalysisContext) {
    this.seen.push(ctx);
    const tag = uniq++;
    const code = `${this.header}import numpy as np  # variant ${tag}\ndef rollout(w, s, dt, n, static_fields=None):\n    return np.repeat(np.asarray(w)[-1][None], n, 0) + ${tag} * 0\n`;
    return { candidate: { runCode: code, tags: [`v${tag}`], notes: `variant ${tag}`, language: "python" as const }, parents: [] };
  }
}

async function seed(kb: KB, deps: { evalClient: EvalClient; method: AnalysisMethod }, valRmse: number, over: Record<string, unknown> = {}) {
  return runIteration({ kb, evalClient: deps.evalClient, method: deps.method }, {
    datasetId: "d1", agent: "a",
    iteration: 0, ...over,
  });
}

describe("per-metric bests surfaced as reference points", () => {
  let kb: KB;
  beforeEach(() => { kb = new KB(":memory:"); kb.addDataset({ id: "d1", description: "waves" }); });

  it("names the sim holding each metric's reference value, in the trace context", async () => {
    // s001 has the lowest RMSE; s002 has the best (nearest-1) structural amplification.
    await seed(kb, { evalClient: evalOf(0.05, { valStructuralAmplification: 0.2 }), method: new DeclaringAnalysis() }, 0.05, {});
    await seed(kb, { evalClient: evalOf(0.20, { valStructuralAmplification: 1.0 }), method: new DeclaringAnalysis() }, 0.20, {});
    const traces: TraceEvent[] = [];
    await seed(kb, { evalClient: evalOf(0.30), method: new DeclaringAnalysis() }, 0.30,
      { emitTrace: (e: TraceEvent) => traces.push(e) });
    const bests = traces[0]!.context.surfaced.metricBests!;
    const rmseBest = bests.find((b) => b.metric === "valRmse")!;
    const ampBest = bests.find((b) => b.metric === "valStructuralAmplification")!;
    expect(rmseBest.simulationId).toBe("d1-s001");
    expect(rmseBest.value).toBe(0.05);
    expect(ampBest.simulationId).toBe("d1-s002");
  });

  it("renders the bests as reference points, never as a target", () => {
    const prompt = buildAgentPromptDetailed({
      datasetId: "d1", description: "waves", agent: "a", iteration: 2, 
      bestSimulation: null, relatedSimulations: [], crossDatasetSimulations: [], deadEnds: [], discovered: [],
      metricBests: [{ metric: "valRmse", label: "lowest val RMSE", simulationId: "d1-s001", value: 0.05 }],
    }).text;
    expect(prompt).toContain("Best-so-far per metric");
    expect(prompt).toContain("d1-s001");
    expect(prompt).toContain("NOT a target");
  });
});

describe("related sims refresh", () => {
  let kb: KB;
  beforeEach(() => { kb = new KB(":memory:"); kb.addDataset({ id: "d1", description: "waves" }); });

  it("surfaces the most recent nodes, not a frozen first-five", async () => {
    for (let i = 0; i < 8; i++) await seed(kb, { evalClient: evalOf(0.1 + i * 0.01), method: new DeclaringAnalysis() }, 0.1, {});
    const traces: TraceEvent[] = [];
    await seed(kb, { evalClient: evalOf(0.05), method: new DeclaringAnalysis() }, 0.05,
      { emitTrace: (e: TraceEvent) => traces.push(e) });
    const related = traces[0]!.context.surfaced.relatedSimulationIds;
    // The freshest node (d1-s008, the 8th admitted) must be reachable — the frozen list never showed it.
    expect(related).toContain("d1-s008");
  });

});

