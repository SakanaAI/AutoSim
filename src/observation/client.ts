import type { ObservationRequest, ObservationResponse } from "../protocol/observationProtocol.js";

/** Stateless trusted observation producer; persistence remains control-plane-owned. */
export interface ObservationClient {
  observe(request: ObservationRequest): Promise<ObservationResponse>;
}
