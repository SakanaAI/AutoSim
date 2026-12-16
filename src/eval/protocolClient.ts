// Every eval request carries its dataset's evaluation protocol (`protocol/problemProtocol.ts`).
//
// The loop builds requests at several sites (selection eval, confirmation, held-out test);
// this wrapper adds the `protocol` of the request's dataset record at one place, so no site can send a
// `predict` dataset to the rollout evaluator. A rollout dataset (no protocol in its record) gets no key,
// so its request is byte-identical to a request built before protocols existed.

import type { EvalClient } from "./client.js";
import type { Dataset } from "../protocol/records.js";

const WRAPPED = Symbol("problemProtocol");

export function withProblemProtocol(
  client: EvalClient,
  kb: { getDataset(id: string): Pick<Dataset, "protocol"> | null },
): EvalClient {
  if ((client as { [WRAPPED]?: boolean })[WRAPPED]) return client;
  const wrapped: EvalClient & { [WRAPPED]: boolean } = {
    [WRAPPED]: true,
    evaluate(req) {
      if (req.protocol !== undefined) return client.evaluate(req);
      const protocol = kb.getDataset(req.datasetId)?.protocol ?? null;
      return client.evaluate(protocol ? { ...req, protocol } : req);
    },
  };
  return wrapped;
}
