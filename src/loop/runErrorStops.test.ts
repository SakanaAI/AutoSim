// The error each stop of the loop reports (`runError.ts`), through `runDiscovery` with a stub
// analysis and a stub evaluator: the evaluator at start-up (disk, data access, the Python
// environment), the evaluator on consecutive candidates, and a stalled search. A candidate's own
// failure stays a search outcome.

import { describe, expect, it, vi } from "vitest";

import { StubAnalysis } from "../analysis/stub.js";
import type { EvalClient } from "../eval/client.js";
import { KB } from "../kb/store.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import { RunSpec } from "../protocol/runspec.js";
import { runDiscovery } from "./discovery.js";
import { AGENT_FAILURE_STATUS, AgentFailureError } from "../agents/failure.js";
import { INFRASTRUCTURE_FAILURE_EXIT_CODE, classifyControlFailure, classifyEvalFailure } from "./infraFailure.js";
import { STALLED_SEARCH_EXIT_CODE } from "./stallGuard.js";

const isControl = (id: string): boolean => id.startsWith("__control_");
const DATA = "access code failed: FileNotFoundError: [Errno 2] No such file or directory: '/data/rotation/train.npz'";
const NUMPY = "autosim-eval exited 1: Traceback (most recent call last):\nModuleNotFoundError: No module named 'numpy'";

/** An eval client: a control or candidate request throws `throws`, or is reported as not run with
 *  `refused`, or scores 0.5. */
function client(o: { control?: { throws?: string; refused?: string }; candidate?: { throws?: string; refused?: string } }): EvalClient {
  return {
    async evaluate(req) {
      const c = isControl(req.simulationId) ? o.control : o.candidate;
      if (c?.throws) throw new Error(c.throws);
      if (c?.refused) return EvalResponse.parse({ ran: false, shapeOk: false, finite: false, message: c.refused });
      return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, rolloutHorizon: 4, valRmse: 0.5 });
    },
  };
}
const spec = (iterations: number) => RunSpec.parse({ id: "stops", datasets: [{ id: "d1" }], agent: "alpha", iterations });

async function discover(c: EvalClient, iterations: number) {
  vi.spyOn(process.stderr, "write").mockImplementation(() => true);
  const kb = new KB(":memory:");
  try { return await runDiscovery({ kb, evalClient: c, method: new StubAnalysis() }, spec(iterations)); }
  finally { kb.close(); vi.restoreAllMocks(); }
}

describe("the error of each stop", () => {
  it("the evaluator at start-up, when the controls cannot read the data: before the first iteration", async () => {
    const r = await discover(client({ control: { refused: DATA }, candidate: { refused: DATA } }), 5);
    expect(r.status).toBe("infrastructureFailure");
    expect(r.iterations).toHaveLength(0);
    expect(r.error).toMatchObject({
      kind: "evaluator", where: { step: "startup", datasetId: "d1" }, resumable: false, exitCode: INFRASTRUCTURE_FAILURE_EXIT_CODE,
    });
    expect(r.error?.message).toContain(DATA);
    expect(r.error?.fix).toContain("autosim doctor");
  });

  it("the evaluator at start-up, when the controls cannot import the evaluator's packages", async () => {
    const r = await discover(client({ control: { throws: NUMPY } }), 5);
    expect(r.status).toBe("infrastructureFailure");
    expect(r.iterations).toHaveLength(0);
    expect(r.error?.message).toContain("No module named 'numpy'");
  });

  it("the evaluator on three candidates in a row that it could not run for an infrastructure reason", async () => {
    const r = await discover(client({ candidate: { refused: DATA } }), 6);
    expect(r.status).toBe("infrastructureFailure");
    expect(r.iterations).toHaveLength(3);
    expect(r.error).toMatchObject({ kind: "evaluator", where: { step: "evaluation", iteration: 3 } });
    expect(r.error?.message).toContain(DATA);
  });

  it("a stalled search: the same rejection five times", async () => {
    const own = "autosim-eval exited 1: Traceback (most recent call last):\nValueError: operands could not be broadcast together";
    const r = await discover(client({ candidate: { throws: own } }), 8);
    expect(r.status).toBe("stalledSearch");
    expect(r.error).toMatchObject({ kind: "stalledSearch", resumable: false, exitCode: STALLED_SEARCH_EXIT_CODE });
  });

  it("a candidate's own failure, a missing package included, is a search outcome", async () => {
    const r = await discover(client({ candidate: { throws: NUMPY } }), 4);
    expect(r.status).toBe("ok");
    expect(r.error).toBeUndefined();
    expect(r.iterations).toHaveLength(4);
  });

  it("an agent failure after the iteration was recorded (the content step): the iteration stays recorded", async () => {
    const lines: string[] = [];
    vi.spyOn(process.stderr, "write").mockImplementation((chunk: string | Uint8Array) => { lines.push(String(chunk)); return true; });
    const kb = new KB(":memory:");
    const seen: string[] = [];
    try {
      const r = await runDiscovery({ kb, evalClient: client({}), method: new StubAnalysis() }, spec(3), {
        afterIteration: async (_log, at) => {
          if (at.iteration === 2) {
            throw new AgentFailureError("content", "alpha", { kind: "agentAuthentication", message: "401", fix: "log in again, then continue the run" });
          }
        },
        continueWith: (e) => { seen.push(e.where.step); return "continue with: autosim run --kb next"; },
      });
      expect(r.status).toBe(AGENT_FAILURE_STATUS);
      expect(r.iterations).toHaveLength(2);
      expect(r.cursor).toMatchObject({ datasetIteration: 2 });
      expect(r.error).toMatchObject({ kind: "agentAuthentication", where: { step: "content", datasetId: "d1", iteration: 2 } });
      expect(r.error?.fix).toBe("log in again, then continue with: autosim run --kb next");
      expect(seen).toEqual(["content"]);
      expect(lines.join("")).toContain("[error] the run stopped with exit code 26 after iteration 2 was recorded; the analysis content of that iteration was not written\n");
    } finally { kb.close(); vi.restoreAllMocks(); }
  });

  it("classifies the environment of the evaluator as infrastructure on the controls only", () => {
    expect(classifyEvalFailure(NUMPY).class).toBe("candidate");
    expect(classifyControlFailure(NUMPY).class).toBe("infrastructure");
    expect(classifyEvalFailure(DATA).class).toBe("infrastructure");
    expect(classifyEvalFailure("comparison code failed: KeyError: 'u'").class).toBe("infrastructure");
    expect(classifyControlFailure("ValueError: something specific to this rollout").class).toBe("candidate");
  });
});
