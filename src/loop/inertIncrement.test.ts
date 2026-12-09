// A new program that computes its parent's trajectory must be VISIBLE — in the record and to the
// agent whose next iteration builds on it: consecutive admitted candidates with distinct code hashes
// and sizes, all scoring bit-identically to their parent on every metric, must not each be reported
// back as a completed single increment with nothing in the loop saying so.
//
// Exposure only. Every assertion below is about what was RECORDED and what was SHOWN; the admission
// assertions exist to prove the marker changed neither.

import { describe, it, expect, beforeEach } from "vitest";
import { StubSelection } from "../analysis/iterationCalls.js";
import { KB } from "../kb/store.js";
import { runIteration } from "./discovery.js";
import { detectInertIncrement, inertIncrementLines, INERT_INCREMENT_EPSILON } from "./inertIncrement.js";
import type { EvalClient } from "../eval/client.js";
import type { AnalysisMethod, AnalysisContext } from "../analysis/method.js";
import type { TraceEvent } from "./types.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import { buildAgentPromptDetailed } from "../analysis/prompt.js";

// ── the detector, on metric dicts ────────────────────────────────────────────────────────────────

/** The measured signature: the pooled value and every per-channel value, to the last digit. */
const PARENT = {
  valRmse: 0.058465853024464276,
  trainRmse: 0.0571,
  "valRmsePerChannel::pressure": 0.0737,
  "valRmsePerChannel::velocity_x": 0.0177,
  "valRmsePerChannel::velocity_y": 0.0107,
};

describe("detectInertIncrement", () => {
  it("fires on a candidate whose metrics are bit-identical to its parent's", () => {
    const m = detectInertIncrement({ parentId: "d1-s004", parentMetrics: PARENT, metrics: { ...PARENT } });
    expect(m).not.toBeNull();
    expect(m!.reason).toBe("metrics_identical");
    expect(m!.parentId).toBe("d1-s004");
    expect(m!.maxRelativeDelta).toBe(0);
    // The per-channel values were part of the verdict, not just the pooled scalar.
    expect(m!.comparedMetrics).toContain("valRmse");
    expect(m!.comparedMetrics).toContain("valRmsePerChannel::pressure");
    expect(m!.comparedMetrics).toHaveLength(5);
  });

  /** THE CONTROL. A genuinely different candidate must not be told its work was inert. */
  it("CONTROL: a candidate that moved the metric gets no marker", () => {
    const moved = { ...PARENT, valRmse: 0.0523065 };
    expect(detectInertIncrement({ parentId: "d1-s004", parentMetrics: PARENT, metrics: moved })).toBeNull();
    // …and so does one that moved only a SINGLE per-channel value while the pooled scalar tied.
    const channelOnly = { ...PARENT, "valRmsePerChannel::pressure": 0.0736 };
    expect(detectInertIncrement({ parentId: "d1-s004", parentMetrics: PARENT, metrics: channelOnly }))
      .toBeNull();
  });

  it("separates round-off from bit-identity in the reason it records", () => {
    // A tenth-significant-figure difference — the observed summation-order case.
    const roundOff = { ...PARENT, valRmse: PARENT.valRmse * (1 + 1e-11) };
    const m = detectInertIncrement({ parentId: "d1-s004", parentMetrics: PARENT, metrics: roundOff });
    expect(m!.reason).toBe("metrics_within_epsilon");
    expect(m!.maxRelativeDelta).toBeGreaterThan(0);
    expect(m!.maxRelativeDelta).toBeLessThan(INERT_INCREMENT_EPSILON);
    // …and a difference an order ABOVE the tolerance is a real change again.
    const above = { ...PARENT, valRmse: PARENT.valRmse * (1 + 1e-8) };
    expect(detectInertIncrement({ parentId: "d1-s004", parentMetrics: PARENT, metrics: above })).toBeNull();
  });

  it("stays silent when the comparison cannot be made", () => {
    const base = { parentMetrics: PARENT, metrics: { ...PARENT } };
    expect(detectInertIncrement({ ...base, parentId: null })).toBeNull();          // a root
    expect(detectInertIncrement({ parentId: "d1-s004", parentMetrics: null, metrics: { ...PARENT } }))
      .toBeNull();                                                                  // parent not in the KB
    // No selection quantity on either side: an absence must not read as agreement.
    const { valRmse: _drop, ...noVal } = PARENT;
    expect(detectInertIncrement({ parentId: "d1-s004", parentMetrics: PARENT, metrics: noVal })).toBeNull();
    expect(detectInertIncrement({ parentId: "d1-s004", parentMetrics: noVal, metrics: { ...PARENT } }))
      .toBeNull();
    // A different set of scored channels is a different measurement, not an inert increment.
    const extraChannel = { ...PARENT, "valRmsePerChannel::density": 0.01 };
    expect(detectInertIncrement({ parentId: "d1-s004", parentMetrics: PARENT, metrics: extraChannel }))
      .toBeNull();
  });

  it("does not fire on truth-side constants alone", () => {
    // Two candidates sharing only dataset-level constants (identical for every candidate on the
    // dataset) and differing on the scored metric must not be called inert.
    const parent = { ...PARENT, valTargetHomogenization: 0.31, valHomogenizedBaselineRmse: 0.21 };
    const child = { ...parent, valRmse: 0.041, "valRmsePerChannel::pressure": 0.05 };
    expect(detectInertIncrement({ parentId: "d1-s004", parentMetrics: parent, metrics: child })).toBeNull();
  });
});

describe("inertIncrementLines", () => {
  it("states the fact plainly, and prescribes nothing", () => {
    const text = inertIncrementLines({
      simulationId: "d1-s005", parentId: "d1-s004", reason: "metrics_identical",
      comparedMetrics: ["valRmse", "valRmsePerChannel::pressure"],
    }).join("\n");
    expect(text).toContain("did not change the computed trajectory");
    expect(text).toContain("d1-s005");
    expect(text).toContain("d1-s004");
    expect(text).toContain("computes the same trajectory as the node it was built on");
    // It says out loud that nothing was scored on it — the exposure/objective boundary, in the text
    // the agent actually reads.
    expect(text).toContain("scored, gated or penalised");
  });

  it("renders nothing when there is nothing to report", () => {
    expect(inertIncrementLines(null)).toEqual([]);
    expect(inertIncrementLines(undefined)).toEqual([]);
  });
});

// ── through the loop ─────────────────────────────────────────────────────────────────────────────

/** An eval client whose response is fixed per call, so a lineage of numerically identical (or
 *  genuinely different) candidates can be produced without a data plane. */
function client(responses: Array<Record<string, unknown>>): EvalClient {
  let i = 0;
  return {
    async evaluate() {
      const over = responses[Math.min(i, responses.length - 1)]!;
      i += 1;
      return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, rolloutHorizon: 16, ...over });
    },
  };
}

const SCORED = {
  valRmse: 0.058465853024464276,
  valRmsePerChannel: { pressure: 0.0737, velocity_x: 0.0177, velocity_y: 0.0107 },
  scoredFieldNames: ["pressure", "velocity_x", "velocity_y"],
};
/** A candidate that genuinely moved the metric — the control lineage. */
const MOVED = { ...SCORED, valRmse: 0.0442956, valRmsePerChannel: { pressure: 0.061, velocity_x: 0.015, velocity_y: 0.009 } };

/** Captures each context it is handed and emits a DIFFERENT program every call — the case that
 *  matters: distinct code hashes, identical numbers. */
class Capturing implements AnalysisMethod {
  readonly name = "capturing";
  seen: AnalysisContext[] = [];
  private n = 0;
  async run(ctx: AnalysisContext) {
    this.seen.push(ctx);
    const tag = this.n++;
    return {
      candidate: {
        runCode: `import numpy as np  # variant ${tag}${"\\n# padding".repeat(tag)}\n` +
          "def rollout(w, s, dt, n, static_fields=None):\n    return np.repeat(np.asarray(w)[-1][None], n, 0)\n",
        tags: [`v${tag}`], language: "python", notes: `variant ${tag}`,
      },
      comparedSimulationIds: [], findings: `variant ${tag}`, parents: [], 
    };
  }
}

const params = (over: Record<string, unknown> = {}) => ({
  datasetId: "d1", agent: "a",
  iteration: 0, ...over,
});

describe("an inert increment is recorded and surfaced", () => {
  let kb: KB;
  beforeEach(() => { kb = new KB(":memory:"); kb.addDataset({ id: "d1", description: "acoustics" }); });

  it("marks the trace and tells the NEXT iteration, without changing admission", async () => {
    const method = new Capturing();
    const inertState: { last?: never } = {};
    const traces: TraceEvent[] = [];
    const deps = { kb, evalClient: client([SCORED]), method, selector: new StubSelection() };
    const emitTrace = (e: TraceEvent) => traces.push(e);

    const first = await runIteration(deps, params({ inertState, emitTrace }));
    const second = await runIteration(deps, params({ iteration: 1, inertState, emitTrace }));
    await runIteration(deps, params({ iteration: 2, inertState, emitTrace }));

    // PRECONDITION: two DIFFERENT programs, both admitted, in one lineage. Without this the test
    // could pass on a re-derived duplicate, which is a different (and non-)finding.
    expect(first.admitted && second.admitted).toBe(true);
    expect(traces[0]!.candidate.codeHash).not.toBe(traces[1]!.candidate.codeHash);
    expect(traces[1]!.context.bestSimulationId).toBe(first.simulationId);

    // The record. Absent on the root (nothing to compare against), present on the increment.
    expect(traces[0]!.inertIncrement).toBeUndefined();
    const marker = traces[1]!.inertIncrement;
    expect(marker, "the inert increment was not recorded").toBeDefined();
    expect(marker!.parentId).toBe(first.simulationId);
    expect(marker!.reason).toBe("metrics_identical");
    expect(marker!.comparedMetrics).toContain("valRmse");
    expect(marker!.comparedMetrics).toContain("valRmsePerChannel::pressure");

    // ADMISSION IS UNTOUCHED — the marker is exposure, not a gate. Same tier, still in the KB.
    expect(traces[1]!.decision.admitted).toBe(true);
    expect(kb.getSimulation(second.simulationId)).not.toBeNull();

    // The agent is told, on its next turn, in its own prompt.
    const ctx = method.seen[2]!;
    expect(ctx.inertIncrement?.simulationId).toBe(second.simulationId);
    const prompt = buildAgentPromptDetailed(ctx).text;
    expect(prompt).toContain("Your last admitted increment did not change the computed trajectory");
    expect(prompt).toContain(second.simulationId);
    expect(prompt).toContain(first.simulationId);
  });

  /** THE CONTROL, through the same loop: a lineage that moves the metric every iteration gets no
   *  marker and no prompt block — so the prompt of a healthy run is byte-identical to before. */
  it("CONTROL: a lineage that moves the metric is never marked", async () => {
    const method = new Capturing();
    const inertState: { last?: never } = {};
    const traces: TraceEvent[] = [];
    const deps = { kb, evalClient: client([SCORED, MOVED, { ...MOVED, valRmse: 0.0293709 }]), method, selector: new StubSelection() };
    const emitTrace = (e: TraceEvent) => traces.push(e);

    await runIteration(deps, params({ inertState, emitTrace }));
    await runIteration(deps, params({ iteration: 1, inertState, emitTrace }));
    await runIteration(deps, params({ iteration: 2, inertState, emitTrace }));

    expect(traces.map((t) => t.inertIncrement)).toEqual([undefined, undefined, undefined]);
    const prompt = buildAgentPromptDetailed(method.seen[2]!).text;
    expect(prompt).not.toContain("did not change the computed trajectory");
  });

});
