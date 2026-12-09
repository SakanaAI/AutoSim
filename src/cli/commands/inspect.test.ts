// The agent shim never shows test/ood values.
import { describe, it, expect, afterEach } from "vitest";
import { agentSafeSim, simulationBest } from "./inspect.js";
import { metricValueKey } from "../../protocol/records.js";
import { KB } from "../../kb/store.js";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const sim = () => ({
  id: "cyl-s001",
  metrics: {
    trainRmse: 0.02, valRmse: 0.03, objectiveScore: 0.03,
    testRmse: 0.11, oodRmse: 0.40, testFrmseMid: 0.07, oodTerminalRmse: 0.5, testDyn: 0.9,
  },
  metricValues: {
    [metricValueKey("tvarRatio", "val", "selection")]: { value: 0.8, valid: true, ratioVsTruth: 0.8, note: "" },
    [metricValueKey("bandedFrmseMid", "test", "held-out")]: { value: 0.07, valid: true, ratioVsTruth: null, note: "" },
    [metricValueKey("bandedFrmseMid", "ood", "held-out")]: { value: 0.09, valid: true, ratioVsTruth: null, note: "" },
  },
});

afterEach(() => { delete process.env.AUTOSIM_INTERNAL_AGENT_SHIM; delete process.env.AUTOSIM_INTERNAL_PROFILE_MODE; });

describe("agentSafeSim — test/ood leak closure in agent-shim context", () => {
  it("in shim context strips every test*/ood* flat key and every test/ood metricValue split", () => {
    process.env.AUTOSIM_INTERNAL_AGENT_SHIM = "1";
    const safe = agentSafeSim(sim());
    // train/val survive
    expect(safe.metrics.trainRmse).toBe(0.02);
    expect(safe.metrics.valRmse).toBe(0.03);
    expect(safe.metrics.objectiveScore).toBe(0.03);
    // every held-out flat key is gone
    for (const k of ["testRmse", "oodRmse", "testFrmseMid", "oodTerminalRmse", "testDyn"]) {
      expect(safe.metrics[k]).toBeUndefined();
    }
    // metricValues: only train/val splits survive
    const splits = Object.keys(safe.metricValues).map((k) => k.split("::")[1]);
    expect(splits).not.toContain("test");
    expect(splits).not.toContain("ood");
    expect(splits).toContain("val");
  });

  it("WITHOUT the shim marker (human/reporting path) the record is byte-identical (parity gate)", () => {
    const original = sim();
    const passthrough = agentSafeSim(original);
    expect(passthrough).toEqual(original); // human path unfiltered — test/ood preserved for reporting
    expect(passthrough.metrics.testRmse).toBe(0.11);
  });

  it("handles null (no best simulation) safely in both contexts", () => {
    expect(agentSafeSim(null)).toBeNull();
    process.env.AUTOSIM_INTERNAL_AGENT_SHIM = "1";
    expect(agentSafeSim(null)).toBeNull();
  });

});
