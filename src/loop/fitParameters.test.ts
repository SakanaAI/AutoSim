// The fit identity and `parameters()` record of the evaluator response.
import { describe, expect, it } from "vitest";
import { EvalResponse } from "../protocol/evalProtocol.js";

const identity = {
  seed: 0, seedSource: "request", nWindows: 3, fitHorizon: 24,
  scalarNames: ["init_year", "init_month"],
  windowScalars: [[1990, 12], [1983, 4], [2001, 1]],
  windowScalarsTruncated: false, trainSha256: "a".repeat(64),
};

describe("fit identity and parameters in the evaluator response", () => {
  it("parses the evaluator fields and defaults them to null on an older response", () => {
    const parsed = EvalResponse.parse({
      ran: true, shapeOk: true, finite: true,
      fitParameters: { gain: { value: 0.5, description: "multiplier" } },
      fitParametersStatus: { defined: true, called: true, afterFit: true, stateMatchesFit: true, bytes: 52, truncated: false, error: null },
      fitIdentity: identity,
    });
    expect(parsed.fitParameters).toEqual({ gain: { value: 0.5, description: "multiplier" } });
    expect(parsed.fitIdentity?.nWindows).toBe(3);
    const old = EvalResponse.parse({ ran: true, shapeOk: true, finite: true });
    expect(old.fitParameters).toBeNull();
    expect(old.fitParametersStatus).toBeNull();
    expect(old.fitIdentity).toBeNull();
  });
});
