// A workbench candidate whose `proposal.json` was waived after the preflight repair round reaches
// evaluation without a proposal, records the waiver in its trace event, and is not a failed call.
// The same candidate without the waiver keeps today's behaviour: rejected before evaluation for the
// missing proposal.

import { describe, expect, it } from "vitest";

import type { AnalysisContext, AnalysisMethod } from "../analysis/method.js";
import type { EvalClient } from "../eval/client.js";
import { KB } from "../kb/store.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import type { TraceEvent } from "./types.js";
import { runIteration } from "./discovery.js";

const method = (waived: boolean): AnalysisMethod => ({
  name: "waiver-test",
  async run(ctx: AnalysisContext) {
    return {
      candidate: {
        attemptId: ctx.attemptId,
        tags: ["agent", "test-agent"],
        language: "python",
        runCode: "def rollout(d, s, dt, n):\n    return d\n",
        notes: "test-agent wrote a candidate",
        ...(waived ? {
          proposalWaived: { reason: "invalid proposal.json: `hypothesis` missing" },
          proposalNormalization: { droppedKeys: ["schema"], directions: [] },
        } : {}),
      },
      comparedSimulationIds: [],
      findings: "test-agent proposed a simulation",
      parents: [],
    };
  },
});

async function iterate(waived: boolean): Promise<{ admitted: boolean; evaluations: number; trace: TraceEvent; kb: KB }> {
  const kb = new KB(":memory:");
  kb.addDataset({ id: "d1", description: "controlled dynamics" });
  let evaluations = 0;
  const evalClient: EvalClient = {
    async evaluate() {
      evaluations += 1;
      return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse: 0.5, rolloutHorizon: 4, message: "val_rmse=0.5" });
    },
  };
  const traces: TraceEvent[] = [];
  const result = await runIteration({ kb, evalClient, method: method(waived) }, {
    datasetId: "d1", agent: "test-agent",
    workbenchMode: true, iteration: 0,
    emitTrace: (event: TraceEvent) => traces.push(event),
  });
  return { admitted: result.admitted, evaluations, trace: traces[0]!, kb };
}

describe("waived proposal.json", () => {
  it("is evaluated, admitted on its score, recorded in the trace, and not a failed call", async () => {
    const { admitted, evaluations, trace, kb } = await iterate(true);
    expect(evaluations).toBe(1);
    expect(admitted).toBe(true);
    expect(trace.proposal).toBeUndefined();
    expect(trace.proposalWaived).toEqual({ reason: "invalid proposal.json: `hypothesis` missing" });
    expect(trace.proposalNormalization).toEqual({ droppedKeys: ["schema"], directions: [] });
    expect(trace.failedCalls ?? []).toEqual([]);
    expect(kb.getAnalysis(trace.decision.analysisId!)).toMatchObject({ hypothesis: "", proposedChange: "", expectedChanges: {} });
    kb.close();
  });

  it("without the waiver, a workbench candidate with no proposal is rejected before evaluation", async () => {
    const { admitted, evaluations, trace, kb } = await iterate(false);
    expect(evaluations).toBe(0);
    expect(admitted).toBe(false);
    expect(trace.proposalWaived).toBeUndefined();
    expect(trace.eval.message).toContain("workbench candidate missing a validated evidence-bearing proposal");
    kb.close();
  });
});
