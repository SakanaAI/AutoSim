// The control plane talks to the data plane only through this interface. The
// real implementation will spawn the Python `autosim-eval` runner over the JSON
// contract (see planes.svg); the loop depends on the interface, so it is fully
// testable with a fake.

import type { EvalRequest, EvalResponse } from "../protocol/evalProtocol.js";

export interface EvalClient {
  evaluate(req: EvalRequest): Promise<EvalResponse>;
}
