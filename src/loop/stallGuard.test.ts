// The stalled-search guard (stallGuard.ts): consecutive never-evaluated rejections of one target
// must stop the run with a status that cannot be read as an ordinary completed run. Two reference
// shapes: consecutive iterations rejecting the same simulation id with the byte-identical message,
// evaluation never running, while the KB's dead-end record — whose only consumers are LLM prompts —
// changes nothing; and the same never-evaluated target with ALTERNATING rejection messages, which a
// same-message key resets on every flip — so the streak keys on the target alone and the message is
// not part of it.

import { describe, it, expect } from "vitest";
import { KB } from "../kb/store.js";
import { runDiscovery } from "./discovery.js";
import { StubAnalysis } from "../analysis/stub.js";
import { StallGuard, STALL_ABORT_AFTER, STALLED_SEARCH_STATUS, STALLED_SEARCH_EXIT_CODE } from "./stallGuard.js";
import { INFRASTRUCTURE_FAILURE_EXIT_CODE } from "./infraFailure.js";
import type { EvalClient } from "../eval/client.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import { RunSpec } from "../protocol/runspec.js";

// `message` is deliberately still present here and in the overrides: the guard must IGNORE it.
const rejection = (over: Partial<Parameters<StallGuard["observe"]>[0]> & { message?: string } = {}) => ({
  admitted: false, ran: false, tier: "none" as const,
  simulationId: "d1-s004", message: "rejected (none); codex produced no candidate: preflight failed",
  ...over,
});

describe("StallGuard.observe", () => {
  it("counts consecutive identical never-evaluated rejections", () => {
    const g = new StallGuard();
    for (let n = 1; n <= STALL_ABORT_AFTER; n++) expect(g.observe(rejection())).toBe(n);
  });

  it("counts a same-target streak whose message CHANGES every step", () => {
    const g = new StallGuard();
    for (let n = 1; n <= STALL_ABORT_AFTER; n++) {
      expect(g.observe(rejection({ message: n % 2 ? "parent mismatch" : "no source" }))).toBe(n);
    }
  });

  it("resets on a different target, and only on the target — the message is not part of the key", () => {
    const g = new StallGuard();
    g.observe(rejection());
    g.observe(rejection());
    expect(g.observe(rejection({ simulationId: "d1-s005" }))).toBe(1);
    g.observe(rejection({ simulationId: "d1-s005" }));
    expect(g.observe(rejection({ simulationId: "d1-s005", message: "a different failure" }))).toBe(3);
    expect(g.observe(rejection({ simulationId: "d1-s004", message: "a different failure" }))).toBe(1);
  });

  it("resets on an admission, an executed candidate, and any tier above none", () => {
    const g = new StallGuard();
    for (const interruption of [
      rejection({ admitted: true }),
      rejection({ ran: true }),
      rejection({ tier: "execution" as const }),
    ]) {
      g.observe(rejection());
      g.observe(rejection());
      expect(g.observe(interruption)).toBe(0);
      expect(g.observe(rejection())).toBe(1);
    }
  });

  it("does not count infrastructure-class failures — they have their own guard", () => {
    const g = new StallGuard();
    g.observe(rejection());
    expect(g.observe(rejection({ evalFailureClass: "infrastructure" }))).toBe(0);
    expect(g.observe(rejection())).toBe(1);
  });
});

describe("runDiscovery under a repeated identical rejection", () => {
  // Evaluation never runs and the message never changes: the first reference shape, minus the wrapper.
  const neverRuns: EvalClient = {
    async evaluate() {
      return EvalResponse.parse({
        ran: false, shapeOk: false, finite: false, valRmse: null,
        message: "candidate produced no output",
      });
    },
  };

  it("aborts at STALL_ABORT_AFTER (5) with the distinct terminal status naming target and message", async () => {
    const kb = new KB(":memory:");
    const run = RunSpec.parse({
      id: "stall", datasets: [{ id: "d1" }], agent: "a", iterations: 12,
    });
    const result = await runDiscovery({ kb, evalClient: neverRuns, method: new StubAnalysis() }, run);
    expect(result.status).toBe(STALLED_SEARCH_STATUS);
    expect(result.iterations).toHaveLength(5);
    expect(result.statusDetail).toContain("5 consecutive iterations");
    // The detail names the version as people read it (`V1`), from the stored id (`d1-v1`).
    expect(result.iterations[0]!.simulationId).toBe("d1-v1");
    expect(result.statusDetail).toContain("rejected V1 without evaluation");
    kb.close();
  });

  it("aborts on a target whose rejection message changes every iteration", async () => {
    const kb = new KB(":memory:");
    let calls = 0;
    const neverRunsVarying: EvalClient = {
      async evaluate() {
        calls += 1;
        return EvalResponse.parse({
          ran: false, shapeOk: false, finite: false, valRmse: null,
          message: `candidate produced no output (variant ${calls})`,
        });
      },
    };
    const run = RunSpec.parse({
      id: "vary", datasets: [{ id: "d1" }], agent: "a", iterations: 12,
    });
    const result = await runDiscovery({ kb, evalClient: neverRunsVarying, method: new StubAnalysis() }, run);
    expect(result.status).toBe(STALLED_SEARCH_STATUS);
    expect(result.iterations).toHaveLength(5);
    kb.close();
  });

  it("does not abort at STALL_ABORT_AFTER - 1", async () => {
    const kb = new KB(":memory:");
    const run = RunSpec.parse({
      id: "under", datasets: [{ id: "d1" }], agent: "a", iterations: 4,
    });
    const result = await runDiscovery({ kb, evalClient: neverRuns, method: new StubAnalysis() }, run);
    expect(result.status).toBe("ok");
    expect(result.iterations).toHaveLength(4);
    kb.close();
  });

  it("an admission inside the window resets the streak", async () => {
    const kb = new KB(":memory:");
    let calls = 0;
    const failsThenPasses: EvalClient = {
      async evaluate() {
        calls += 1;
        // The two framework controls come first, then the candidates: fail the controls and the
        // first 3 candidates, pass everything after.
        if (calls <= 5) {
          return EvalResponse.parse({
            ran: false, shapeOk: false, finite: false, valRmse: null,
            message: "candidate produced no output",
          });
        }
        return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse: 0.2 });
      },
    };
    const run = RunSpec.parse({
      id: "reset", datasets: [{ id: "d1" }], agent: "a", iterations: 6,
    });
    const result = await runDiscovery({ kb, evalClient: failsThenPasses, method: new StubAnalysis() }, run);
    expect(result.status).toBe("ok");
    expect(result.iterations).toHaveLength(6);
    expect(result.admitted).toBeGreaterThan(0);
    kb.close();
  });

  it("infrastructure-class failures reach the infrastructure guard, never this one", async () => {
    const kb = new KB(":memory:");
    const infraEval: EvalClient = {
      async evaluate(req) {
        // The framework controls pass, so the startup guard stays silent; every candidate hits the floor.
        if (req.simulationId.startsWith("__control_")) {
          return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse: 0.5 });
        }
        return EvalResponse.parse({
          ran: false, shapeOk: false, finite: false, valRmse: null,
          message: "eval failed: OSError: [Errno 28] No space left on device",
        });
      },
    };
    const run = RunSpec.parse({
      id: "infra", datasets: [{ id: "d1" }], agent: "a", iterations: 12,
    });
    const result = await runDiscovery({ kb, evalClient: infraEval, method: new StubAnalysis() }, run);
    // The stall guard must NOT be the one that fires: these are environment failures.
    expect(result.status).toBe("infrastructureFailure");
    expect(result.iterations).toHaveLength(3);
    kb.close();
  });
});

describe("exit-code contract", () => {
  it("stalledSearch carries its own code, distinct from the infrastructure abort and the shell band", () => {
    expect(STALLED_SEARCH_EXIT_CODE).not.toBe(INFRASTRUCTURE_FAILURE_EXIT_CODE);
    expect(STALLED_SEARCH_EXIT_CODE).not.toBe(0);
    expect(STALLED_SEARCH_EXIT_CODE).not.toBe(1);
    expect(STALLED_SEARCH_EXIT_CODE).toBeLessThan(126);
  });
});
