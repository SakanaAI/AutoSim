import { describe, expect, it } from "vitest";

import type { AnalysisContext, AnalysisMethod } from "../analysis/method.js";
import type { EvalClient } from "../eval/client.js";
import { KB } from "../kb/store.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import type { TraceEvent } from "./types.js";
import { runIteration } from "./discovery.js";

describe("closed-loop workbench", () => {
  it("carries a rejected proposal and measured delta into the next treatment", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "controlled dynamics" });
    kb.addSimulation({
      id: "d1-s001",
      datasetId: "d1",
      tags: ["seed"],
      runCode: "def rollout(d, s, dt, n):\n    return d",
      metrics: { valRmse: 1 },
    });
    kb.addObservation({
      id: "d1-o-seed",
      datasetId: "d1",
      simulationId: "d1-s001",
      toolName: "seed_profile",
      toolVersion: "seed-profile/1",
      scope: "val_sanitized",
      parameters: {},
      measurements: { valRmse: 1 },
      summary: "Seed validation RMSE is 1.",
      applicability: { status: "valid", reason: "seed measurement" },
    });

    const surfacedByCall: string[][] = [];
    const method: AnalysisMethod = {
      name: "closed-loop-test",
      async run(ctx: AnalysisContext) {
        const observationIds = (ctx.observations ?? []).map((observation) => observation.id);
        surfacedByCall.push(observationIds);
        const citedObservationId = ctx.iteration === 0
          ? "d1-o-seed"
          : observationIds.find((id) => id !== "d1-o-seed");
        if (!citedObservationId) throw new Error("rejected-candidate delta was not surfaced");
        return {
          candidate: {
            attemptId: ctx.attemptId,
            tags: ["numerical"],
            language: "python",
            runCode:
              "# PARENT: d1-s001\n" +
              "# OPERATOR: tune\n" +
              "def rollout(d, s, dt, n):\n" +
              "    return d\n",
            proposal: {
              parentSimulationIds: ["d1-s001"],
              observationIds: [citedObservationId],
              hypothesis: "Reducing the update magnitude should lower validation error.",
              change: "Reduce the update magnitude for the next rollout.",
              expectedChanges: { valRmse: "decrease" },
            },
          },
          comparedSimulationIds: ["d1-s001"],
          findings: "Tested a signed error-reduction hypothesis.",
          parents: [{ id: "d1-s001" }],
        };
      },
    };

    let evaluation = 0;
    const evalClient: EvalClient = {
      async evaluate() {
        // The first candidate is scored, but the metric worker left its objective without a value,
        // so it is not admitted.
        const first = evaluation++ === 0;
        const valRmse = first ? 2 : 0.5;
        return EvalResponse.parse({
          ran: true,
          shapeOk: true,
          finite: true,
          valRmse,
          ...(first ? { metricWorkerFailure: { error: "worker exited", metrics: ["valFx"], primaryAffected: true } } : {}),
          rolloutHorizon: 4,
          message: `val_rmse=${valRmse}`,
        });
      },
    };
    const traces: TraceEvent[] = [];
    const base = {
      datasetId: "d1",
      agent: "test-agent",
      workbenchMode: true,
      emitTrace: (event: TraceEvent) => traces.push(event),
    };

    const rejected = await runIteration({ kb, evalClient, method }, { ...base, iteration: 0 });
    expect(rejected).toMatchObject({ admitted: false, analysisId: "d1-a001" });
    expect(kb.getSimulation("d1-s002")).toBeNull();
    expect(kb.getAnalysis("d1-a001")).toMatchObject({
      producedSimulationId: null,
      observationIds: ["d1-o-seed"],
      predictionResults: {
        valRmse: { parent: 1, child: 2, delta: 1, status: "contradicted" },
      },
    });

    const rejectedDelta = kb.listObservations({ datasetId: "d1", status: "complete" })
      .find((observation) => observation.toolName === "parent_delta");
    expect(rejectedDelta).toMatchObject({
      simulationId: null,
      status: "complete",
      provenance: { candidateSimulationId: "d1-s002", admitted: false },
    });
    expect(traces[0]?.decision.analysisId).toBe("d1-a001");

    const admitted = await runIteration({ kb, evalClient, method }, { ...base, iteration: 1 });
    expect(admitted).toMatchObject({ admitted: true, analysisId: "d1-a002" });
    expect(surfacedByCall[1]).toContain(rejectedDelta!.id);
    expect(kb.getAnalysis("d1-a002")).toMatchObject({
      producedSimulationId: "d1-s002",
      observationIds: [rejectedDelta!.id],
      predictionResults: {
        valRmse: { parent: 1, child: 0.5, delta: -0.5, status: "supported" },
      },
    });
    kb.close();
  });
});
