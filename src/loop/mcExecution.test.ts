// The admission tier `execution`: ran + correct shape, nothing else. Admits executed-but-NON-FINITE
// attempts, so on a 30-iteration run essentially every attempt that produced output enters the KB.
//
// These tests pin what a non-finite ADMISSION does to the KB: "admit everything and let the agent
// judge" is only defensible if the rows it creates are well-formed and honestly labelled.
//
// The three hazards, all pinned below: a NaN score reaching a metric, a non-finite row winning the
// parent choice, and a metric-less row being indistinguishable from a scored one.

import { describe, it, expect, beforeEach } from "vitest";
import { KB } from "../kb/store.js";
import { StubAnalysis } from "../analysis/stub.js";
import { runIteration } from "./discovery.js";
import { evaluateMc } from "../selection/criterion.js";
import type { EvalClient } from "../eval/client.js";
import { EvalResponse } from "../protocol/evalProtocol.js";

const client = (o: Record<string, unknown>): EvalClient =>
  ({ async evaluate() { return EvalResponse.parse({ ran: true, shapeOk: true, rolloutHorizon: 8, ...o }); } });
/** An eval client that THROWS, which is what a protocol-rejected response produces in the loop. */
const throwingClient = (msg: string): EvalClient =>
  ({ async evaluate() { throw new Error(msg); } });

describe("admission at execution (admit everything that ran with the right shape)", () => {
  let kb: KB;
  beforeEach(() => {
    kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "wave dynamics" });
  });

  const run = (over: Record<string, unknown>, iteration = 0, cl?: EvalClient) => runIteration(
    { kb, evalClient: cl ?? client(over), method: new StubAnalysis() },
    { datasetId: "d1", agent: "a", iteration },
  );

  it("admits a NON-FINITE attempt, and still rejects a run or shape failure", () => {
    const nonFinite = EvalResponse.parse({ ran: true, shapeOk: true, finite: false, valRmse: null });
    expect(evaluateMc(nonFinite)).toEqual({ admit: true, tier: "execution" });
    const neverRan = EvalResponse.parse({ ran: false, shapeOk: false, finite: false });
    expect(evaluateMc(neverRan).admit).toBe(false);
  });

  it("writes a WELL-FORMED, metric-less KB row for a non-finite admission (no NaN, no null score)", async () => {
    const log = await run({ finite: false, valRmse: null });
    expect(log.admitted).toBe(true);
    const sim = kb.getSimulation(log.simulationId)!;
    expect(sim.mcTier).toBe("execution");
    // No `valRmse` key at all — the null guard filters it, so nothing downstream sees a fake score.
    expect(sim.metrics.valRmse).toBeUndefined();
    expect(Object.values(sim.metrics).every((v) => Number.isFinite(v))).toBe(true);
    // The row is honest about being unscored, and sorts LAST wherever a score is needed.
    expect(kb.selectionScore(sim.metrics)).toBe(Infinity);
  });

  it("cannot admit a NaN score: the protocol rejects it upstream of the gate", async () => {
    // `EvalResponse` is z.number(), which refuses NaN ("Expected number, received nan"). A NaN-scoring
    // eval therefore THROWS at the boundary, the loop's catch records ran=false, and the attempt lands
    // at tier `none` — rejected even under the most permissive real gate. NaN never reaches the KB.
    expect(EvalResponse.safeParse({ ran: true, shapeOk: true, finite: false, valRmse: Number.NaN }).success)
      .toBe(false);
    const log = await run({}, 0, throwingClient("Expected number, received nan"));
    expect(log.admitted).toBe(false);
    expect(log.tier).toBe("none");
    expect(kb.listSimulations({ datasetId: "d1" })).toHaveLength(0);
  });

  it("a SCORED simulation still wins the parent choice over an unscored one", async () => {
    await run({ finite: false, valRmse: null }, 0);
    const good = await run({ finite: true, valRmse: 0.05, tempVarRatioMin: 1.0, tempVarRatioMean: 1.0 }, 1);
    // Infinity sorts last, so permissive admission never hijacks the carrier with a dead attempt.
    expect(kb.bestSimulation("d1")!.id).toBe(good.simulationId);
  });

  it("admits a frozen candidate that the amplitude band caps at execution", async () => {
    // `satisfiedTier` returns `execution` for an out-of-band candidate and the gate admits at
    // `execution`, so the band labels the tier and does not reject.
    const local = new KB(":memory:");
    local.addDataset({ id: "d1", description: "w" });
    const log = await runIteration(
      { kb: local, evalClient: client({ finite: true, valRmse: 0.3, tempVarRatioMin: 0.02, tempVarRatioMean: 0.03 }), method: new StubAnalysis() },
      { datasetId: "d1", agent: "a", iteration: 0 },
    );
    expect(log.admitted).toBe(true);
    expect(local.getSimulation(log.simulationId)!.mcTier).toBe("execution");
    // …and it is still DESCRIBED as frozen, which is the whole basis for admitting it.
    expect(local.getSimulation(log.simulationId)!.metrics.tempVarRatioMean).toBe(0.03);
  });
});
