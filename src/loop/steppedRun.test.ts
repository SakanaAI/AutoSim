import { describe, it, expect } from "vitest";

import { KB } from "../kb/store.js";
import { StubEvalClient } from "../eval/stub.js";
import { StubAnalysis } from "../analysis/stub.js";
import type { EvalRequest, EvalResponse } from "../protocol/evalProtocol.js";
import { runDiscovery } from "./discovery.js";
import { RunSpec } from "../protocol/runspec.js";
import type { DiscoveryResult } from "./types.js";

// `runDiscovery` with a cursor and an iteration limit is what `autosim init` (limit 0) and
// `autosim iter` (limit 1) call. The loop state a single call keeps in memory comes back as
// `carry` and is handed to the next call, so the in-band controls are evaluated once per dataset.

class CountingEval extends StubEvalClient {
  controlEvals = 0;
  candidateEvals = 0;
  override async evaluate(req: EvalRequest): Promise<EvalResponse> {
    if (req.simulationId.startsWith("__control_")) this.controlEvals += 1;
    else this.candidateEvals += 1;
    return super.evaluate(req);
  }
}

const SPEC = RunSpec.parse({ id: "s", datasets: [{ id: "ds" }], agent: "a", iterations: 3 });

describe("runDiscovery in steps (cursor, maxIterations, carry)", () => {
  it("evaluates the controls once across init and every step, like one unlimited call", async () => {
    const stepped = new CountingEval();
    const kb = new KB(":memory:");
    const deps = { kb, evalClient: stepped, method: new StubAnalysis() };
    let result: DiscoveryResult = await runDiscovery(deps, SPEC, { maxIterations: 0 });
    expect(result.iterations).toHaveLength(0);
    expect(result.cursor).toEqual({ datasetIndex: 0, datasetIteration: 0, globalIteration: 0, done: false });
    const controlsAfterInit = stepped.controlEvals;
    expect(controlsAfterInit).toBeGreaterThan(0);
    for (let k = 0; k < 3; k++) {
      // The carry goes through JSON, as it does through the KB meta.
      const carry = JSON.parse(JSON.stringify(result.carry));
      result = await runDiscovery(deps, SPEC, { cursor: result.cursor!, carry, maxIterations: 1 });
      expect(result.iterations).toHaveLength(1);
    }
    expect(result.cursor?.done).toBe(true);
    kb.close();

    const whole = new CountingEval();
    const kb2 = new KB(":memory:");
    await runDiscovery({ kb: kb2, evalClient: whole, method: new StubAnalysis() }, SPEC);
    kb2.close();
    expect(stepped.controlEvals).toBe(whole.controlEvals);
    expect(stepped.candidateEvals).toBe(whole.candidateEvals);
  });

  it("an unlimited call returns no cursor and no carry", async () => {
    const kb = new KB(":memory:");
    const result = await runDiscovery({ kb, evalClient: new StubEvalClient(), method: new StubAnalysis() }, SPEC);
    kb.close();
    expect(result).not.toHaveProperty("cursor");
    expect(result).not.toHaveProperty("carry");
  });
});
