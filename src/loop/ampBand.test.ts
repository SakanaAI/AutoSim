// The SELECTION-horizon amplitude band, end to end through `runIteration`.
//
// The gate INPUT is recorded. Without `tempVarRatioMin` in the trace, `metrics.json` and the KB,
// the tier a candidate is labelled with (an out-of-band candidate is capped at `execution`) cannot be
// told apart from a finite failure in the bundle.

import { describe, it, expect, beforeEach } from "vitest";
import { KB } from "../kb/store.js";
import { StubAnalysis } from "../analysis/stub.js";
import { runIteration } from "./discovery.js";
import type { EvalClient } from "../eval/client.js";
import type { TraceEvent } from "./types.js";
import { EvalResponse } from "../protocol/evalProtocol.js";

/** Ran, correct shape, FINITE, a present and unremarkable valRmse, and a temporal amplitude below
 *  the band because a scored field is frozen. */
const FROZEN = {
  ran: true, shapeOk: true, finite: true, valRmse: 0.4631, rolloutHorizon: 32,
  tempVarRatioMin: 0.2, tempVarRatioMean: 0.31,
};
/** In band. */
const HEALTHY = { ...FROZEN, valRmse: 0.019, tempVarRatioMin: 0.96, tempVarRatioMean: 0.98 };

const client = (over: Record<string, unknown>): EvalClient =>
  ({ async evaluate() { return EvalResponse.parse(over); } });

describe("selection-horizon amplitude band, through the loop", () => {
  let kb: KB;
  beforeEach(() => {
    kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "wave dynamics" });
  });

  const run = async (evalOver: Record<string, unknown>) => {
    const traces: TraceEvent[] = [];
    const log = await runIteration(
      { kb, evalClient: client(evalOver), method: new StubAnalysis() },
      { datasetId: "d1", agent: "a", iteration: 0, emitTrace: (e) => traces.push(e) },
    );
    return { log, ev: traces[0]!.eval as Record<string, unknown>, trace: traces[0]! };
  };

  it("records the gate INPUT and the band it was read against for an out-of-band attempt", async () => {
    const { log, ev, trace } = await run(FROZEN);
    // admitted at execution, capped there by the band
    expect(log.admitted).toBe(true);
    expect(trace.decision.tier).toBe("execution");
    expect(ev.tempVarRatioMin).toBe(0.2);
    expect(ev.tempVarRatioMean).toBe(0.31);
    expect(ev.ampBand).toEqual({ lo: 0.5, hi: 2.5 });
  });

  it("records it for an in-band attempt too, so a KB row states the amplitude it entered at", async () => {
    const { log, ev } = await run(HEALTHY);
    expect(log.admitted).toBe(true);
    expect(ev.tempVarRatioMin).toBe(0.96);
    expect(ev.ampBand).toEqual({ lo: 0.5, hi: 2.5 });
    expect(kb.getSimulation(log.simulationId)!.metrics.tempVarRatioMin).toBe(0.96);
    expect(kb.getSimulation(log.simulationId)!.mcTier).toBe("error");
  });

  it("labels the tier at the band boundaries", async () => {
    for (const [tvr, tier] of [[0.49, "execution"], [0.5, "error"], [2.5, "error"], [2.51, "execution"]] as const) {
      const { log } = await run({ ...HEALTHY, tempVarRatioMin: tvr });
      expect(kb.getSimulation(log.simulationId)!.mcTier, `tvr=${tvr}`).toBe(tier);
    }
  });

  it("a null gate input never gates and never fabricates a number", async () => {
    const { log, ev } = await run({ ...HEALTHY, tempVarRatioMin: null, tempVarRatioMean: null });
    expect(log.admitted).toBe(true);
    expect(ev.tempVarRatioMin).toBeNull();
    expect(ev.tempVarRatioMean).toBeNull();
  });
});
