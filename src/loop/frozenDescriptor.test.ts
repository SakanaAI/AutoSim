// The amplitude descriptor of an admitted simulation: `metrics.tempVarRatioMean` is written on
// admission, and the three temporal-variance readings stay distinct in the trace.

import { describe, it, expect, beforeEach } from "vitest";
import { KB } from "../kb/store.js";
import { StubAnalysis } from "../analysis/stub.js";
import { runIteration } from "./discovery.js";
import type { EvalClient } from "../eval/client.js";
import type { TraceEvent } from "./types.js";
import { EvalResponse } from "../protocol/evalProtocol.js";

const client = (o: Record<string, unknown>): EvalClient =>
  ({ async evaluate() { return EvalResponse.parse({ ran: true, shapeOk: true, rolloutHorizon: 32, ...o }); } });

/** Frozen but IN BAND under a widened band — i.e. exactly the population a permissive band admits. */
const FROZEN = { finite: true, valRmse: 0.31, tempVarRatioMin: 0.18, tempVarRatioMean: 0.21 };

describe("the amplitude descriptor of an admitted simulation", () => {
  let kb: KB;
  beforeEach(() => {
    kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "wave dynamics" });
  });

  const admit = (over: Record<string, unknown>, iteration: number) => runIteration(
    { kb, evalClient: client(over), method: new StubAnalysis() },
    { datasetId: "d1", agent: "a",
      iteration },
  );

  it("persists tempVarRatioMean, the amplitude descriptor's only source", async () => {
    const log = await admit(FROZEN, 0);
    expect(log.admitted).toBe(true);
    // The regression: this was undefined on every admitted sim ever written.
    expect(kb.getSimulation(log.simulationId)!.metrics.tempVarRatioMean).toBe(0.21);
  });

  // All three members of the tvr family, side by side under distinct names, on one attempt.
  it("traces all three tvr siblings distinctly, so they cannot be conflated again", async () => {
    const traces: TraceEvent[] = [];
    await runIteration(
      { kb, evalClient: client({ ...FROZEN, tempVarRatioMinIcObs: 0.2621, tempVarRatioMaxIcObs: 1.4 }), method: new StubAnalysis() },
      { datasetId: "d1", agent: "a",
        iteration: 0, emitTrace: (e) => traces.push(e) },
    );
    const ev = traces[0]!.eval as Record<string, unknown>;
    expect(ev.tempVarRatioMin).toBe(0.18);        // band input (min over FIELDS)
    expect(ev.tempVarRatioMinIcObs).toBe(0.2621); // log-only observation = the KB's `tvrMinObs`
    expect(ev.tempVarRatioMaxIcObs).toBe(1.4);
    // the two are distinct values in one record: reading one as another is now a visible error
    expect(ev.tempVarRatioMin).not.toBe(ev.tempVarRatioMinIcObs);
  });
});
