// The depth/collapse facets must reach the RECORD and the AGENT on every iteration, not only on the
// end-of-run held-out test pass. The scorer computes them on every eval, and they can separate
// candidates where `valRmse` does not (a homogenizer can beat the search's best by RMSE while it
// reads near 1.00 on `terminalVariancePenalty` / `terminalDynamicsPenalty`).

import { describe, it, expect, beforeEach } from "vitest";
import { KB } from "../kb/store.js";
import { StubAnalysis } from "../analysis/stub.js";
import { runIteration } from "./discovery.js";
import type { EvalClient } from "../eval/client.js";
import type { TraceEvent } from "./types.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import { buildAgentPromptDetailed } from "../analysis/prompt.js";

/** A candidate that looks fine on RMSE and has collapsed by the end of the window. */
const COLLAPSED = {
  ran: true, shapeOk: true, finite: true, valRmse: 0.0687, rolloutHorizon: 32,
  valVariancePenalty: 0.885, valDynamicsPenalty: 0.895,
  terminalRmse: 0.0589,
  terminalVariancePenalty: 0.986,
  terminalDynamicsPenalty: 1.0,
  terminalSpectralPenalty: 0.772,
  terminalDivergedFrac: 0,
  terminalStateCorrelation: 0.08,
  terminalStateCorrelationMin: -0.17,
  terminalStateCorrelationPerField: [0.08, -0.17, -0.02],
  valStructuralAmplification: 0.048,
  valStructuralAmplificationMin: 0.048,
  valStructuralAmplificationPerField: [0.048, 0.048, 0.048],
  valStructuralRatioPredPerField: [0.913, 0.913, 0.913],
  valStructuralRatioTruthPerField: [19.19, 19.19, 19.19],
  valStructuralRatioPred: 0.913,
  valStructuralRatioTruth: 19.19,
  valConstraintResidualMaxRatio: 5.2,
  valConstraintResiduals: { u_minus_stokes_D: 0.371 },
  valConstraintResidualsTruth: { u_minus_stokes_D: 0.072 },
};

function client(over: Record<string, unknown> = {}): EvalClient {
  return { async evaluate() { return EvalResponse.parse({ ...COLLAPSED, ...over }); } };
}

describe("depth + collapse facets on every eval", () => {
  let kb: KB;
  beforeEach(() => {
    kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "wave dynamics" });
  });

  it("records the terminal-window facets in the trace of every iteration", async () => {
    const traces: TraceEvent[] = [];
    await runIteration(
      { kb, evalClient: client(), method: new StubAnalysis() },
      { datasetId: "d1", agent: "a",
        iteration: 0, emitTrace: (e) => traces.push(e) },
    );
    const ev = traces[0]!.eval as Record<string, unknown>;
    expect(ev.terminalRmse).toBe(0.0589);
    expect(ev.terminalVariancePenalty).toBe(0.986);
    expect(ev.terminalDynamicsPenalty).toBe(1.0);
    expect(ev.terminalSpectralPenalty).toBe(0.772);
    expect(ev.terminalDivergedFrac).toBe(0);
  });

  it("records the collapse facets, per channel, in the trace", async () => {
    const traces: TraceEvent[] = [];
    await runIteration(
      { kb, evalClient: client(), method: new StubAnalysis() },
      { datasetId: "d1", agent: "a",
        iteration: 0, emitTrace: (e) => traces.push(e) },
    );
    const ev = traces[0]!.eval as Record<string, unknown>;
    expect(ev.terminalStateCorrelation).toBe(0.08);
    expect(ev.terminalStateCorrelationMin).toBe(-0.17);
    expect(ev.terminalStateCorrelationPerField).toEqual([0.08, -0.17, -0.02]);
    expect(ev.valStructuralAmplification).toBe(0.048);
    expect(ev.valStructuralRatioPredPerField).toEqual([0.913, 0.913, 0.913]);
    expect(ev.valStructuralRatioTruthPerField).toEqual([19.19, 19.19, 19.19]);
  });

  it("persists the scalar depth facets on the admitted simulation", async () => {
    const log = await runIteration(
      { kb, evalClient: client(), method: new StubAnalysis() },
      { datasetId: "d1", agent: "a",
        iteration: 0 },
    );
    const m = kb.getSimulation(log.simulationId)!.metrics;
    expect(m.terminalRmse).toBe(0.0589);
    expect(m.terminalVariancePenalty).toBe(0.986);
    expect(m.terminalDynamicsPenalty).toBe(1.0);
    expect(m.terminalStateCorrelation).toBe(0.08);
    expect(m.terminalStateCorrelationMin).toBe(-0.17);
    expect(m.valStructuralAmplification).toBe(0.048);
    expect(m.valStructuralAmplificationMin).toBe(0.048);
  });

  it("shows the parent's depth + collapse reading in the prompt", async () => {
    await runIteration(
      { kb, evalClient: client(), method: new StubAnalysis() },
      { datasetId: "d1", agent: "a",
        iteration: 0 },
    );
    const parent = kb.bestSimulation("d1")!;
    const prompt = buildAgentPromptDetailed({
      datasetId: "d1", description: null, agent: "a", iteration: 1, 
      bestSimulation: parent, relatedSimulations: [], crossDatasetSimulations: [],
      deadEnds: [], discovered: [],
    }).text;
    expect(prompt).toContain("terminal-window");
    expect(prompt).toContain("0.986");   // terminal variance penalty
    expect(prompt).toContain("0.048");   // structural amplification
    expect(prompt).toContain("19.19");   // the truth's own amplification, beside it
    expect(prompt).toContain("constraint-identity check");
    expect(prompt).toContain("5.2");     // worst residual/floor ratio
  });

  it("records the per-identity constraint residuals and their floors in the trace", async () => {
    const traces: TraceEvent[] = [];
    await runIteration(
      { kb, evalClient: client(), method: new StubAnalysis() },
      { datasetId: "d1", agent: "a",
        iteration: 0, emitTrace: (e) => traces.push(e) },
    );
    const ev = traces[0]!.eval as Record<string, unknown>;
    expect(ev.valConstraintResiduals).toEqual({ u_minus_stokes_D: 0.371 });
    expect(ev.valConstraintResidualsTruth).toEqual({ u_minus_stokes_D: 0.072 });
    expect(ev.valConstraintResidualMaxRatio).toBe(5.2);
    const m = kb.getSimulation((traces[0] as any).simulationId)!.metrics;
    expect(m.valConstraintResidualMaxRatio).toBe(5.2);
  });

  it("leaves every depth facet absent when the scorer reported none", async () => {
    const bare: EvalClient = {
      async evaluate() {
        return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse: 0.01, rolloutHorizon: 4 });
      },
    };
    const traces: TraceEvent[] = [];
    const log = await runIteration(
      { kb, evalClient: bare, method: new StubAnalysis() },
      { datasetId: "d1", agent: "a",
        iteration: 0, emitTrace: (e) => traces.push(e) },
    );
    const m = kb.getSimulation(log.simulationId)!.metrics;
    expect(m.terminalVariancePenalty).toBeUndefined();
    expect(m.valStructuralAmplification).toBeUndefined();
    expect((traces[0]!.eval as Record<string, unknown>).terminalVariancePenalty).toBeNull();
  });
});
