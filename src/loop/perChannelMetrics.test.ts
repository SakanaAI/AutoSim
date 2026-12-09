// Per-channel metrics on the agent-facing record — the KB/`simulation show` half.
//
// The data plane produces name-keyed per-channel values (py/autosim_eval/tests/test_per_channel_metrics.py
// fixes that half). These tests fix what happens to them on this side: they must survive into the
// stored simulation record, reach the surface `simulation show` emits, and change nothing that is
// scored. The flat `metrics` dict is the ONLY numeric surface that record carries, so a per-channel
// value that does not land there is a value no inspecting agent can ever read.

import { describe, it, expect, beforeEach } from "vitest";
import { KB } from "../kb/store.js";
import { StubAnalysis } from "../analysis/stub.js";
import { runIteration, type LoopDeps } from "./discovery.js";
import type { EvalClient } from "../eval/client.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import { agentSafeSim } from "../cli/commands/inspect.js";
import { buildAgentPromptDetailed } from "../analysis/prompt.js";

/** The recorded failure shape: `v` reproduced almost exactly, `u` badly wrong, and a pooled scalar
 *  that sits between them and names neither. */
const POOLED_VAL_RMSE = 0.03945982457143296;
const perChannelResponse = (extra: Record<string, unknown> = {}) =>
  EvalResponse.parse({
    ran: true, shapeOk: true, finite: true, rolloutHorizon: 4,
    trainRmse: 0.02, valRmse: POOLED_VAL_RMSE, objectiveScore: POOLED_VAL_RMSE,
    scoredFieldNames: ["u", "v"],
    valRmsePerChannel: { u: 0.02709, v: 0.03370 },
    trainRmsePerChannel: { u: 0.019, v: 0.021 },
    testRmsePerChannel: { u: 0.11, v: 0.12 },
    oodRmsePerChannel: { u: 0.41, v: 0.42 },
    valEnergyFractionPerChannel: { u: 1.95, v: 0.78 },
    ...extra,
  });

const client = (extra: Record<string, unknown> = {}): EvalClient => ({
  async evaluate() { return perChannelResponse(extra); },
});

const deps = (kb: KB, extra: Record<string, unknown> = {}): LoopDeps =>
  ({ kb, evalClient: client(extra), method: new StubAnalysis() });

const iterate = (kb: KB, extra: Record<string, unknown> = {}) =>
  runIteration(deps(kb, extra), {
    datasetId: "d1", agent: "a",
    iteration: 0,
  });

describe("per-channel metrics reach the stored record", () => {
  let kb: KB;
  beforeEach(() => {
    kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "two-channel wake", fieldNames: ["u", "v"] });
  });

  it("stores the val per-channel values keyed by FIELD NAME, not by index", async () => {
    const log = await iterate(kb);
    const m = kb.getSimulation(log.simulationId)!.metrics;
    expect(m["valRmsePerChannel::u"]).toBe(0.02709);
    expect(m["valRmsePerChannel::v"]).toBe(0.03370);
    // No positional key anywhere — a number labelled `0`/`1` is the defect, not a fallback.
    expect(Object.keys(m).filter((k) => /PerChannel::\d+$/.test(k))).toEqual([]);
  });

  it("stores the per-channel amplitude facet the same way", async () => {
    const log = await iterate(kb);
    const m = kb.getSimulation(log.simulationId)!.metrics;
    expect(m["valEnergyFractionPerChannel::u"]).toBe(1.95);
    expect(m["valEnergyFractionPerChannel::v"]).toBe(0.78);
  });

  it("leaves every pooled metric untouched — this is ADDITIVE", async () => {
    const withPerChannel = await iterate(kb);
    const withKeys = kb.getSimulation(withPerChannel.simulationId)!.metrics;

    const bare = new KB(":memory:");
    bare.addDataset({ id: "d1", description: "two-channel wake", fieldNames: ["u", "v"] });
    const without = await runIteration(
      { kb: bare, evalClient: {
        async evaluate() {
          return EvalResponse.parse({
            ran: true, shapeOk: true, finite: true, rolloutHorizon: 4,
            trainRmse: 0.02, valRmse: POOLED_VAL_RMSE, objectiveScore: POOLED_VAL_RMSE,
          });
        },
      }, method: new StubAnalysis() },
      { datasetId: "d1", agent: "a",
        iteration: 0 },
    );
    const bareKeys = bare.getSimulation(without.simulationId)!.metrics;

    // Every key present without the per-channel readout is present WITH it, at the same value.
    for (const [k, v] of Object.entries(bareKeys)) expect(withKeys[k]).toBe(v);
    // …and the only added keys are the per-channel family.
    const added = Object.keys(withKeys).filter((k) => !(k in bareKeys));
    expect(added.length).toBeGreaterThan(0);
    expect(added.every((k) => k.includes("PerChannel::"))).toBe(true);
    expect(withKeys.valRmse).toBe(POOLED_VAL_RMSE);
    expect(withKeys.objectiveScore).toBe(POOLED_VAL_RMSE);
  });

  it("does not move selection: the argmin still ranks on the pooled scalar alone", async () => {
    // A candidate that is BETTER per channel on `u` but WORSE pooled must still lose. If a
    // per-channel key had leaked into the selection scalar, the order would flip.
    await iterate(kb, { valRmse: 0.05, objectiveScore: 0.05,
      valRmsePerChannel: { u: 0.001, v: 0.099 } });
    const worseP = kb.bestSimulation("d1")!;
    expect(worseP.metrics.valRmse).toBe(0.05);
    await runIteration(deps(kb), {
      datasetId: "d1", agent: "a",
      iteration: 1,
    });
    const best = kb.bestSimulation("d1")!;
    expect(best.metrics.valRmse).toBe(POOLED_VAL_RMSE);   // the lower POOLED value wins
    expect(best.metrics["valRmsePerChannel::u"]).toBe(0.02709); // …despite the worse per-channel u
  });
});

describe("per-channel metrics on the agent surface", () => {
  let kb: KB;
  beforeEach(() => {
    kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "two-channel wake", fieldNames: ["u", "v"] });
  });

  it("`simulation show`'s projection carries the val/train per-channel values to the agent", async () => {
    const log = await iterate(kb);
    process.env.AUTOSIM_INTERNAL_AGENT_SHIM = "1";
    try {
      const safe = agentSafeSim(kb.getSimulation(log.simulationId)!);
      expect(safe.metrics["valRmsePerChannel::u"]).toBe(0.02709);
      expect(safe.metrics["trainRmsePerChannel::u"]).toBe(0.019);
      expect(safe.metrics["valEnergyFractionPerChannel::v"]).toBe(0.78);
    } finally {
      delete process.env.AUTOSIM_INTERNAL_AGENT_SHIM;
    }
  });

  it("the held-out per-channel families stay agent-invisible, exactly as testRmse does", async () => {
    const log = await iterate(kb);
    process.env.AUTOSIM_INTERNAL_AGENT_SHIM = "1";
    try {
      const safe = agentSafeSim(kb.getSimulation(log.simulationId)!);
      for (const k of Object.keys(safe.metrics)) {
        expect(k.startsWith("test")).toBe(false);
        expect(k.startsWith("ood")).toBe(false);
      }
    } finally {
      delete process.env.AUTOSIM_INTERNAL_AGENT_SHIM;
    }
    // …and the human/reporting path still has them.
    const human = kb.getSimulation(log.simulationId)!.metrics;
    expect(human["testRmsePerChannel::u"]).toBe(0.11);
    expect(human["oodRmsePerChannel::v"]).toBe(0.42);
  });

  it("the prompt's parent block names the per-channel values beside the pooled one", async () => {
    const log = await iterate(kb);
    const prompt = buildAgentPromptDetailed({
      dataset: kb.getDataset("d1")!,
      bestSimulation: kb.getSimulation(log.simulationId)!,
      relatedSimulations: [], analyses: [], calibrations: [], deadEnds: [],
    } as Parameters<typeof buildAgentPromptDetailed>[0]).text;
    expect(prompt).toContain("per-channel val RMSE");
    expect(prompt).toContain("u=0.02709");
    expect(prompt).toContain("v=0.0337");
    // The pooled selection number is still the one presented as the selection metric.
    expect(prompt).toContain(`val(selection)=${POOLED_VAL_RMSE}`);
  });
});
