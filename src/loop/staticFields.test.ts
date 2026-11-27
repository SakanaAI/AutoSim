import { describe, expect, it } from "vitest";

import { buildAgentPromptDetailed } from "../analysis/prompt.js";
import type { AnalysisContext, AnalysisMethod } from "../analysis/method.js";
import type { EvalClient } from "../eval/client.js";
import { KB } from "../kb/store.js";
import { EvalResponse, type EvalRequest } from "../protocol/evalProtocol.js";
import { runIteration, scoreHeldOutTest } from "./discovery.js";

const method: AnalysisMethod = {
  name: "static-fixture",
  async run(context) {
    expect(context.staticFieldNames).toEqual(["density", "speed_of_sound"]);
    expect(context.staticFieldsEnabled).toBe(true);
    return {
      candidate: {
        tags: ["static-context"],
        language: "python",
        runCode: "def rollout(a,b,c,d,static_fields=None): return a[-1:]",
      },
      comparedSimulationIds: [],
      findings: "",
      parents: [],
    };
  },
};

describe("static-field control-plane propagation", () => {
  it("preserves names and treatment mode across every evaluation role", async () => {
    const requests: EvalRequest[] = [];
    const evalClient: EvalClient = {
      async evaluate(request) {
        requests.push(request);
        return EvalResponse.parse({
          ran: true, shapeOk: true, finite: true,
          valRmse: 0.01, testRmse: 0.02,
          rolloutHorizon: request.rolloutHorizon ?? 4,
          staticContextDelivery: "passed",
        });
      },
    };
    const kb = new KB(":memory:");
    kb.addDataset({
      id: "maze_ds",
      fieldNames: ["pressure", "velocity_x", "velocity_y"],
      staticFieldNames: ["density", "speed_of_sound"],
    });
    const log = await runIteration({ kb, evalClient, method }, {
      datasetId: "maze_ds",
      agent: "fixture",
      iteration: 0,
      confirmSeeds: 1,
    });
    expect(log.admitted).toBe(true);

    // No RE-SCORE role: the window never advances, so no re-score runs. Selection, confirmation and held-out remain.
    await scoreHeldOutTest(kb, evalClient, "maze_ds");

    expect(requests.length).toBeGreaterThanOrEqual(3);
    expect(requests.some((request) => request.seed === 1)).toBe(true);
    expect(requests.some((request) => request.splits.includes("test"))).toBe(true);
    expect(requests.every((request) =>
      request.exposeStaticFields
      && request.staticFieldNames.join(",") === "density,speed_of_sound",
    )).toBe(true);
    kb.close();
  });

  it("renders the fifth argument only for a declared treatment", () => {
    const base: AnalysisContext = {
      datasetId: "maze_ds",
      description: "heterogeneous acoustics",
      agent: "fixture",
      bestSimulation: null,
      relatedSimulations: [],
      deadEnds: [],
      iteration: 0,
    };
    const treatment = buildAgentPromptDetailed({
      ...base,
      staticFieldsEnabled: true,
      staticFieldNames: ["density", "speed_of_sound"],
    }).text;
    const control = buildAgentPromptDetailed({
      ...base,
      staticFieldsEnabled: false,
      staticFieldNames: ["density", "speed_of_sound"],
    }).text;
    expect(treatment).toContain("def rollout(initial_window, scalars, dt, n_steps, static_fields)");
    expect(treatment).toContain("[density, speed_of_sound]");
    expect(treatment).toContain("never return it");
    expect(control).toContain("def rollout(initial_window, scalars, dt, n_steps)");
    expect(control).not.toContain("static_fields");
  });
});
