// A stub evaluator: no Python, no numerics. It returns a deterministic verdict
// derived from a hash of the request, so the skeleton runs end-to-end and the
// loop exercises admission/best-simulation/replacement without a data plane. Swap
// for the real `autosim-eval` subprocess client later.

import type { EvalClient } from "./client.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import type { EvalRequest } from "../protocol/evalProtocol.js";

/** FNV-1a → a stable float in [0, 1). */
function hashUnit(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return ((h >>> 0) % 100000) / 100000;
}

interface StubEvalOptions {
  /** Force every candidate to fail MC (ran=false) — handy for tests. */
  alwaysFail?: boolean;
}

export class StubEvalClient implements EvalClient {
  constructor(private readonly opts: StubEvalOptions = {}) {}

  async evaluate(req: EvalRequest): Promise<EvalResponse> {
    if (this.opts.alwaysFail) {
      return EvalResponse.parse({
        ran: false,
        shapeOk: false,
        finite: false,
        message: "stub: forced failure",
      });
    }
    const u = hashUnit(`${req.simulationId}|${req.runCode}`);
    const valRmse = Number((0.01 + u * 0.99).toFixed(6));
    return EvalResponse.parse({
      ran: true,
      shapeOk: true,
      finite: true,
      trainRmse: Number((valRmse * 0.9).toFixed(6)),
      valRmse,
      rolloutHorizon: 4,
      message: "stub verdict (deterministic hash; no data plane)",
    });
  }
}
