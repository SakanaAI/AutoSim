import { describe, expect, it } from "vitest";

import { EvalRequest, EvalResponse } from "./evalProtocol.js";


describe("pressure diagnostics protocol", () => {
  it("accepts gauge-separated diagnostics from the Python wire response", () => {
    const parsed = EvalResponse.parse({
      ran: true, shapeOk: true, finite: true,
      pressureMode: "absolute",
      valPressureGaugeOffsetRms: 8,
      valPressureCenteredRmse: 0.12,
      valPressureGradientRelativeError: 0.34,
    });
    expect(parsed.pressureMode).toBe("absolute");
    expect(parsed.valPressureGaugeOffsetRms).toBe(8);
    expect(parsed.valPressureCenteredRmse).toBe(0.12);
    expect(parsed.valPressureGradientRelativeError).toBe(0.34);
  });
});

describe("importable capability wire contract", () => {
  it("names the request field `usedCapabilities` and defaults it to empty", () => {
    // Cross-plane key guard: `py/autosim_eval/runner.py` reads exactly `req["usedCapabilities"]` and
    // stages it as `used_capabilities.json`. A rename on this side would silently drop every import
    // (the child would load a candidate whose modules are missing), so pin the spelling here and in
    // `py/autosim_eval/tests/test_capability_bundle.py`.
    const minimal = EvalRequest.parse({
      simulationId: "s001", datasetId: "rotation", runCode: "def rollout(): pass",
    });
    expect(minimal.usedCapabilities).toEqual([]);
    expect(Object.keys(minimal)).toContain("usedCapabilities");
  });
});
