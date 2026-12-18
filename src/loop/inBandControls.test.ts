// In-band trivial controls: every run scores persistence + the spatial-mean homogenizer ONCE per
// dataset, through the identical eval path, and surfaces them as reference points, so a spatially
// uniform predictor that beats the search's best on `valRmse` is visible beside the candidates.

import { describe, it, expect, beforeEach } from "vitest";
import { KB } from "../kb/store.js";
import { StubAnalysis } from "../analysis/stub.js";
import { runDiscovery } from "./discovery.js";
import { evaluateInBandControls } from "./inBandControls.js";
import type { EvalClient } from "../eval/client.js";
import type { EvalRequest } from "../protocol/evalProtocol.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import { RunSpec } from "../protocol/runspec.js";
import { buildAgentPromptDetailed } from "../analysis/prompt.js";

/** Records every request; returns a control-distinguishable valRmse so the two baselines are visible. */
class Recording implements EvalClient {
  requests: EvalRequest[] = [];
  async evaluate(req: EvalRequest): Promise<EvalResponse> {
    this.requests.push(req);
    const val = req.simulationId === "__control_homogenizer__" ? 0.12
      : req.simulationId === "__control_persistence__" ? 0.21 : 0.05;
    return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, trainRmse: val * 0.9, valRmse: val, rolloutHorizon: 16 });
  }
  controlRequests() {
    return this.requests.filter((r) => r.simulationId.startsWith("__control_"));
  }
}

const spec = (over: Record<string, unknown>) =>
  RunSpec.parse({ id: "r1", agent: "a", datasets: [{ id: "d1" }], iterations: 3, ...over });

describe("in-band controls", () => {
  let kb: KB;
  beforeEach(() => { kb = new KB(":memory:"); kb.addDataset({ id: "d1", description: "waves" }); });

  it("scores persistence AND the homogenizer exactly once per dataset per run", async () => {
    const ev = new Recording();
    await runDiscovery({ kb, evalClient: ev, method: new StubAnalysis() }, spec({}));
    const ids = ev.controlRequests().map((r) => r.simulationId);
    expect(ids.filter((i) => i === "__control_persistence__")).toHaveLength(1);
    expect(ids.filter((i) => i === "__control_homogenizer__")).toHaveLength(1);
    // Not once per iteration — once for the whole 3-iteration probe.
    expect(ev.controlRequests()).toHaveLength(2);
  });

  it("scores the controls on val and train without fit or feedback", async () => {
    const ev = new Recording();
    const res = await evaluateInBandControls(ev, kb.getDataset("d1")!, "", {});
    expect(res.persistence.trainRmse).toBeCloseTo(0.21 * 0.9);
    expect(res.homogenizer.trainRmse).toBeCloseTo(0.12 * 0.9);
    await runDiscovery({ kb, evalClient: ev, method: new StubAnalysis() }, spec({}));
    for (const r of ev.controlRequests()) {
      expect(r.splits).toEqual(["val", "train"]);
      expect(r.fit).toBe(false);
      expect(r.feedback).toBe(false);
      expect(r.datasetId).toBe("d1");
    }
  });

  it("surfaces both controls as reference points in the prompt, framed as a floor not a target", () => {
    const prompt = buildAgentPromptDetailed({
      datasetId: "d1", description: "waves", agent: "a", iteration: 1,
      bestSimulation: null, relatedSimulations: [], crossDatasetSimulations: [],
      deadEnds: [], discovered: [],
      referenceControls: {
        persistence: { valRmse: 0.21, valVariancePenalty: 0.03 },
        homogenizer: { valRmse: 0.12, valVariancePenalty: 0.98 },
      },
    }).text;
    expect(prompt).toContain("Trivial-baseline reference points");
    expect(prompt).toContain("0.21");
    expect(prompt).toContain("0.12");
    expect(prompt).toContain("beat BOTH");
  });

  it("omits the reference block entirely when no controls are supplied", () => {
    const prompt = buildAgentPromptDetailed({
      datasetId: "d1", description: "waves", agent: "a", iteration: 1,
      bestSimulation: null, relatedSimulations: [], crossDatasetSimulations: [],
      deadEnds: [], discovered: [],
    }).text;
    expect(prompt).not.toContain("Trivial-baseline reference points");
  });

  it("returns a null reading rather than throwing when a control eval fails", async () => {
    const failing: EvalClient = { async evaluate() { throw new Error("boom"); } };
    const dataset = kb.getDataset("d1")!;
    const controls = await evaluateInBandControls(failing, dataset, "", {});
    expect(controls.persistence.valRmse).toBeNull();
    expect(controls.homogenizer.valRmse).toBeNull();
  });
});
