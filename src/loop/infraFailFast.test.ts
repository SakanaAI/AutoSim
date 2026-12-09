// Loop-level behaviour of the infrastructure fail-fast guards, and of the per-channel solved stop
// criterion, exercised through `runDiscovery` rather than against the classifier in isolation.
//
// The reference failure: every iteration runs, ZERO candidates ever execute, `bestValRmse = null`,
// because the machine's local disk sits below the evaluator's cache floor for the whole run. Both
// framework controls fail the same way BEFORE iteration 0. Without the guard the run reports a
// terminal state that reads as an ordinary completed run.

import { describe, expect, it } from "vitest";
import { KB } from "../kb/store.js";
import { StubAnalysis } from "../analysis/stub.js";
import { runDiscovery } from "./discovery.js";
import type { EvalClient } from "../eval/client.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import { RunSpec } from "../protocol/runspec.js";
import type { SolvedVerdict } from "./solved.js";

const CACHE_FLOOR = "autosim-eval exited 1: [cache] not caching: 2.1 GiB free on "
  + "/tmp/autosim-split-cache-d1-3140159 would fall below the 16.0 GiB scratch free-space floor";

const isControl = (id: string): boolean => id.startsWith("__control_");

/** An eval client whose CONTROL evals throw `controlError` and whose candidate evals throw
 *  `candidateError` — or score `valRmse` when the corresponding error is null. */
function client(opts: {
  controlError?: string | null;
  candidateError?: string | null;
  valRmse?: number;
  perChannel?: Record<string, number>;
}): EvalClient {
  return {
    async evaluate(req) {
      const err = isControl(req.simulationId) ? opts.controlError : opts.candidateError;
      if (err) throw new Error(err);
      return EvalResponse.parse({
        ran: true, shapeOk: true, finite: true, rolloutHorizon: 4,
        valRmse: isControl(req.simulationId) ? 0.21 : (opts.valRmse ?? 0.5),
        ...(isControl(req.simulationId) || !opts.perChannel
          ? {} : { valRmsePerChannel: opts.perChannel }),
      });
    },
  };
}

const spec = (over: Record<string, unknown> = {}) => RunSpec.parse({
  id: "infra-smoke", datasets: [{ id: "d1" }], agent: "alpha",
  iterations: 10, ...over,
});

describe("startup health signal: the framework controls could not be evaluated", () => {
  it("aborts BEFORE iteration 0 with the distinct status when both controls fail on infrastructure", async () => {
    const kb = new KB(":memory:");
    const result = await runDiscovery(
      { kb, evalClient: client({ controlError: CACHE_FLOOR }), method: new StubAnalysis() },
      spec(),
    );
    expect(result.status).toBe("infrastructureFailure");
    expect(result.statusDetail).toContain("startup");
    expect(result.statusDetail).toContain("scratch free-space floor");
    // The whole point: not one iteration, and therefore not one agent call, is spent after the
    // answer is already in hand.
    expect(result.iterations).toHaveLength(0);
    kb.close();
  });

  it("does NOT abort when the controls fail for a reason that is not framework-side", async () => {
    // A control failing on something unclassifiable is not evidence about the machine, so the run
    // proceeds exactly as it did before this guard existed.
    const kb = new KB(":memory:");
    const result = await runDiscovery(
      { kb, evalClient: client({ controlError: "ValueError: something specific to this rollout" }), method: new StubAnalysis() },
      spec({ iterations: 2 }),
    );
    expect(result.status).toBe("ok");
    expect(result.iterations).toHaveLength(2);
    kb.close();
  });

  it("does not abort when the controls evaluate fine", async () => {
    const kb = new KB(":memory:");
    const result = await runDiscovery(
      { kb, evalClient: client({}), method: new StubAnalysis() }, spec({ iterations: 2 }),
    );
    expect(result.status).toBe("ok");
    expect(result.statusDetail).toBeUndefined();
    expect(result.iterations).toHaveLength(2);
    kb.close();
  });

  it("marks the offending iterations and only those", async () => {
    const kb = new KB(":memory:");
    const result = await runDiscovery(
      { kb, evalClient: client({ candidateError: CACHE_FLOOR }), method: new StubAnalysis() },
      spec({ iterations: 10 }),
    );
    expect(result.iterations.every((l) => l.evalFailureClass === "infrastructure")).toBe(true);
    kb.close();
  });

  it("does NOT abort when candidates fail on their OWN exceptions", async () => {
    // THE CENTRAL NEGATIVE for the INFRASTRUCTURE classifier: an agent writing ten broken
    // candidates is ordinary search, not an environment failure, and calling it one would abort
    // healthy runs. The stub repeats the byte-identical message and target every iteration, which
    // is separately (and correctly) a stalled search after STALL_ABORT_AFTER (5) iterations; that
    // guard has its own tests in stallGuard.test.ts, so this run stays below it and above the
    // infrastructure threshold (3).
    const kb = new KB(":memory:");
    const result = await runDiscovery(
      {
        kb,
        evalClient: client({
          candidateError: "autosim-eval exited 1: Traceback (most recent call last):\n"
            + '  File "/tmp/x/simulation.py", line 42, in rollout\n'
            + "ValueError: operands could not be broadcast together",
        }),
        method: new StubAnalysis(),
      },
      spec({ iterations: 4 }),
    );
    expect(result.status).toBe("ok");
    expect(result.iterations).toHaveLength(4);
    expect(result.iterations.some((l) => l.evalFailureClass !== undefined)).toBe(false);
    kb.close();
  });

  it("does not abort on a timeout run, which is excluded from the infrastructure class on purpose", async () => {
    // Four iterations for the same reason as above: the stub's identical repetition would
    // (correctly) trip the stalled-search guard at five, which is not what this test is about.
    const kb = new KB(":memory:");
    const result = await runDiscovery(
      { kb, evalClient: client({ candidateError: "autosim-eval timed out after 3600000ms" }), method: new StubAnalysis() },
      spec({ iterations: 4 }),
    );
    expect(result.status).toBe("ok");
    expect(result.iterations).toHaveLength(4);
    kb.close();
  });
});

describe("the solved stop through the loop", () => {
  it("does NOT stop when the channel average clears the bar but one channel does not", async () => {
    // Pooled 3.4e-05 is under the 1e-4 default; the pressure channel is an order above it. The run
    // must spend its whole budget. Under the old field-averaged criterion it would have stopped at
    // iteration 0 and reported `Done`.
    const kb = new KB(":memory:");
    const solved: SolvedVerdict[] = [];
    const result = await runDiscovery(
      {
        kb,
        evalClient: client({
          valRmse: 3.4e-5,
          perChannel: { pressure: 1.0e-3, velocity_x: 2.0e-6, velocity_y: 1.0e-6 },
        }),
        method: new StubAnalysis(),
      },
      spec({ iterations: 4 }),
      { onSolved: (_d, v) => solved.push(v) },
    );
    expect(result.iterations).toHaveLength(4);
    expect(solved).toHaveLength(0);
    kb.close();
  });

  it("stops when every channel clears the bar, and reports the threshold and criterion it applied", async () => {
    const kb = new KB(":memory:");
    const solved: Array<{ datasetId: string; verdict: SolvedVerdict }> = [];
    const result = await runDiscovery(
      {
        kb,
        evalClient: client({
          valRmse: 2.4e-7,
          perChannel: { pressure: 4.0e-7, velocity_x: 7.0e-8, velocity_y: 7.2e-8 },
        }),
        method: new StubAnalysis(),
      },
      spec({ iterations: 6 }),
      { onSolved: (datasetId, verdict) => solved.push({ datasetId, verdict }) },
    );
    expect(result.iterations).toHaveLength(1); // stopped on the first solving iteration
    expect(solved).toHaveLength(1);
    expect(solved[0]!.datasetId).toBe("d1");
    // The EFFECTIVE threshold is reported, not left implied by the schema default.
    expect(solved[0]!.verdict.threshold).toBe(1e-4);
    expect(solved[0]!.verdict.criterion).toBe("per-channel");
    expect(solved[0]!.verdict.perChannel.pressure).toBe(4.0e-7);
    kb.close();
  });

  it("holds a correct-equations/wrong-scheme candidate open at the new default that 1e-3 would have stopped", async () => {
    // The calibration case for the 1e-4 default: a candidate with the RIGHT governing equations
    // under a DIFFERENT discretization scored 4.7e-03. Under a 1e-3 bar the margin to an
    // "excellent but wrong" stop is one order; the run below must not stop.
    const kb = new KB(":memory:");
    const solved: SolvedVerdict[] = [];
    const result = await runDiscovery(
      {
        kb,
        evalClient: client({ valRmse: 4.7e-3, perChannel: { pressure: 4.7e-3 } }),
        method: new StubAnalysis(),
      },
      spec({ iterations: 3 }),
      { onSolved: (_d, v) => solved.push(v) },
    );
    expect(solved).toHaveLength(0);
    expect(result.iterations).toHaveLength(3);
    kb.close();
  });
});

describe("the resolved threshold reaches the data plane", () => {
  it("sends the run's solvedRmse to the SELECTION eval as the float32 staging bar", async () => {
    // Only the selection eval stages a rollout artifact, so only it needs the bar. The end-of-run
    // held-out test pass writes no artifact and is excluded here rather than asserted over.
    const seen: (number | undefined)[] = [];
    const recording: EvalClient = {
      async evaluate(req) {
        // The confirmation re-evaluation (a fresh `seed`) stages nothing either.
        if (!isControl(req.simulationId) && !req.splits?.includes("test") && req.seed === undefined) {
          seen.push(req.dumpRolloutFp32Rmse);
        }
        return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse: 0.5, rolloutHorizon: 4 });
      },
    };
    const kb = new KB(":memory:");
    await runDiscovery({ kb, evalClient: recording, method: new StubAnalysis() },
      spec({ iterations: 2, solvedRmse: 1e-4 }));
    expect(seen.length).toBe(2);
    expect(seen.every((v) => v === 1e-4)).toBe(true);
    kb.close();
  });
});

describe("the default solvedRmse is 1e-4", () => {
  it("resolves to 1e-4 when the spec does not say", () => {
    expect(RunSpec.parse({ id: "x", datasets: [{ id: "d1" }], agent: "a" }).solvedRmse).toBe(1e-4);
  });

  it("still honours an explicit value", () => {
    expect(RunSpec.parse({ id: "x", datasets: [{ id: "d1" }], agent: "a", solvedRmse: 1e-3 }).solvedRmse).toBe(1e-3);
  });
});
