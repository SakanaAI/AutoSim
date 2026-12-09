// The horizon-RESOLVED reading must
// reach the RECORD and the AGENT on every iteration. The per-step curves were already computed by the
// scorer and dropped at the loop boundary, so the only outcome anyone — agent, trace reader, KB query
// — could see was the horizon-POOLED `valRmse`. On tensor_ds that scalar ranks a physics-free
// shrinkage regression (0.3467, correlated with nothing) ABOVE a working nematic solver (0.3563,
// tracking to step ~16), because pooling averages a tail in which an amplitude-matched rollout scores
// 1.41σ and a dead one scores 1.00σ.
//
// Exposure only: no assertion here (and no code path) makes any of it a gate or an objective.

import { describe, it, expect, beforeEach } from "vitest";
import { KB } from "../kb/store.js";
import { StubAnalysis } from "../analysis/stub.js";
import { runIteration } from "./discovery.js";
import type { EvalClient } from "../eval/client.js";
import type { AnalysisMethod, AnalysisContext } from "../analysis/method.js";
import type { TraceEvent } from "./types.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import { buildAgentPromptDetailed } from "../analysis/prompt.js";
import type { InBandControls } from "./inBandControls.js";

const H = 32;
/** The measured `tensor_ds` shape: A·s^0.8 saturating at the climatological ceiling. */
const ALIVE = Array.from({ length: H }, (_, i) => Math.min(0.0395 * Math.pow(i + 1, 0.8), 0.5087));
/** Tracking that decays to nothing by step 16 — the reading `valRmse` structurally cannot carry. */
const CORR = Array.from({ length: H }, (_, i) => Math.max(-0.05, 1 - i / 15));

function client(over: Record<string, unknown> = {}): EvalClient {
  return {
    async evaluate() {
      return EvalResponse.parse({
        ran: true, shapeOk: true, finite: true, valRmse: 0.3563, rolloutHorizon: H,
        valPerStepRmse: ALIVE, valPerStepStateCorrelation: CORR, ...over,
      });
    },
  };
}

/** The homogenizer control, at the same horizon — near-flat but not exactly flat, which is why the
 *  crossover is read step by step and not against a pooled level. */
const CONTROLS: InBandControls = {
  persistence: {
    valRmse: 0.4630888, terminalRmse: null, valVariancePenalty: null, valDynamicsPenalty: null,
    valStructuralAmplification: null, terminalStateCorrelation: null, valPerStepRmse: null,
  },
  homogenizer: {
    valRmse: 0.3730009, terminalRmse: null, valVariancePenalty: null, valDynamicsPenalty: null,
    valStructuralAmplification: null, terminalStateCorrelation: null,
    valPerStepRmse: Array.from({ length: H }, (_, i) => 0.373 + 0.0002 * i),
  },
};

/** Captures the context it is handed, and emits distinct code each call. */
class Capturing implements AnalysisMethod {
  readonly name = "capturing";
  seen: AnalysisContext[] = [];
  private n = 0;
  async run(ctx: AnalysisContext) {
    this.seen.push(ctx);
    const tag = this.n++;
    return {
      candidate: {
        runCode: `import numpy as np  # v${tag}\ndef rollout(w, s, dt, n, static_fields=None):\n    return np.repeat(np.asarray(w)[-1][None], n, 0)\n`,
        tags: [`v${tag}`], language: "python", notes: `variant ${tag}`,
      },
      comparedSimulationIds: [], findings: `variant ${tag}`, parents: [], 
    };
  }
}

const params = (over: Record<string, unknown> = {}) => ({
  datasetId: "d1", agent: "a",
  iteration: 0, referenceControls: CONTROLS, ...over,
});

describe("horizon-resolved exposure", () => {
  let kb: KB;
  beforeEach(() => { kb = new KB(":memory:"); kb.addDataset({ id: "d1", description: "active matter" }); });

  it("records the per-step correlation curve and the shape scalars in the trace", async () => {
    const traces: TraceEvent[] = [];
    await runIteration({ kb, evalClient: client(), method: new StubAnalysis() },
      params({ emitTrace: (e: TraceEvent) => traces.push(e) }));
    const ev = traces[0]!.eval as Record<string, unknown>;
    expect(ev.valPerStepStateCorrelation).toHaveLength(H);
    expect(ev.valFirstStepRmse).toBeCloseTo(0.0395, 9);
    expect(ev.valLastStepRmse).toBeCloseTo(ALIVE[H - 1]!, 9);
    // The candidate reaches the homogenizer's own per-step level partway through the window — the
    // fact the pooled number (0.3563 vs the control's 0.3730) cannot state.
    expect(ev.valControlCrossoverStep).toBe(ALIVE.findIndex((v, i) => v >= 0.373 + 0.0002 * i) + 1);
    expect(ev.valDecorrelationStep).toBe(16);
    expect(ev.valErrorGrowthExponent).toBeCloseTo(0.8, 6);
    expect(ev.valErrorGrowthR2).toBeCloseTo(1, 6);
    expect(ev.valErrorGrowthFitSteps).toBe((ev.valControlCrossoverStep as number) - 1);
  });

  it("persists the shape scalars on the admitted simulation", async () => {
    const log = await runIteration({ kb, evalClient: client(), method: new StubAnalysis() }, params());
    const m = kb.getSimulation(log.simulationId)!.metrics;
    expect(m.valErrorGrowthExponent).toBeCloseTo(0.8, 6);
    expect(m.valFirstStepRmse).toBeCloseTo(0.0395, 9);
    expect(m.valDecorrelationStep).toBe(16);
    // …beside, never instead of, the pooled scalar the KB already stored.
    expect(m.valRmse).toBe(0.3563);
  });

  it("puts a per-step table with one row per step into the NEXT iteration's prompt", async () => {
    const method = new Capturing();
    const horizonState = {};
    await runIteration({ kb, evalClient: client(), method }, params({ horizonState }));
    await runIteration({ kb, evalClient: client(), method }, params({ iteration: 1, horizonState }));
    const ctx = method.seen[1]!;
    expect(ctx.horizonProfile!.profile.horizon).toBe(H);
    const prompt = buildAgentPromptDetailed(ctx).text;
    expect(prompt).toContain("Error growth over the rollout horizon");
    const table = prompt.split("step │ val RMSE │ ×control │ state corr")[1]!.split("```")[0]!
      .trim().split("\n");
    expect(table).toHaveLength(H);                       // one row per rollout step
    expect(table[0]!.trim().startsWith("1 ")).toBe(true);
    expect(table.at(-1)!.trim().startsWith(`${H} `)).toBe(true);
    expect(prompt).toContain("reference points, not a target");
  });

  it("carries the reading of a REJECTED attempt — the zero-admission case", async () => {
    // On a run that admits nothing, a KB-sourced curve would show the agent an empty prompt every
    // time.
    const method = new Capturing();
    const horizonState = {};
    // Scored, but the metric worker left the objective without a value: not admitted.
    const rejecting = client({ valRmse: 0.3467,
      metricWorkerFailure: { error: "worker exited", metrics: ["valFx"], primaryAffected: true } });
    const first = await runIteration({ kb, evalClient: rejecting, method },
      params({ horizonState }));
    expect(first.admitted).toBe(false);
    await runIteration({ kb, evalClient: rejecting, method }, params({ iteration: 1, horizonState }));
    expect(method.seen[1]!.horizonProfile).toBeDefined();
    expect(buildAgentPromptDetailed(method.seen[1]!).text).toContain("Error growth over the rollout horizon");
    // …and the shape survives in the dataset's dead-end note, which outlives the run state.
    expect(kb.getDataset("d1")!.deadEnds.join("\n")).toContain("horizon profile:");
  });

  it("stays absent — never zero-filled — when the scorer emitted no curve", async () => {
    const traces: TraceEvent[] = [];
    const bare: EvalClient = {
      async evaluate() {
        return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse: 0.2, rolloutHorizon: 4 });
      },
    };
    const log = await runIteration({ kb, evalClient: bare, method: new StubAnalysis() },
      params({ emitTrace: (e: TraceEvent) => traces.push(e) }));
    const ev = traces[0]!.eval as Record<string, unknown>;
    expect(ev.valErrorGrowthExponent).toBeNull();
    expect(ev.valControlCrossoverStep).toBeNull();
    expect(kb.getSimulation(log.simulationId)!.metrics.valErrorGrowthExponent).toBeUndefined();
  });

  it("does not change what is admitted — exposure is not a gate", async () => {
    // Identical eval except for the curves: admission, tier and pooled score must be untouched.
    const withCurves = await runIteration({ kb, evalClient: client(), method: new StubAnalysis() }, params());
    const kb2 = new KB(":memory:");
    kb2.addDataset({ id: "d1", description: "active matter" });
    const without = await runIteration(
      { kb: kb2, evalClient: client({ valPerStepRmse: null, valPerStepStateCorrelation: null }), method: new StubAnalysis() },
      params(),
    );
    expect(without.admitted).toBe(withCurves.admitted);
    expect(without.tier).toBe(withCurves.tier);
    expect(without.valRmse).toBe(withCurves.valRmse);
  });
});
