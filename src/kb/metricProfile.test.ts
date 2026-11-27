// Metric-profile schema: registry + values round-trip, additive back-compat,
// and DEFAULT-OFF PARITY (the new columns are behavior-inert: selection is unchanged, absent = empty).
import { describe, it, expect } from "vitest";
import { KB } from "./store.js";
import { metricValueKey, type MetricDescriptor, type MetricValue } from "../protocol/records.js";
import { defaultBattery } from "./metricRegistry.js";

function kbWith(datasetId = "ds", tags: string[] = ["field"]): KB {
  const kb = new KB(":memory:");
  kb.addDataset({ id: datasetId, description: "a test dataset", tags });
  return kb;
}

describe("metric-profile schema", () => {
  it("dataset.metrics defaults to an empty battery (behavior-inert)", () => {
    const kb = kbWith();
    expect(kb.getDataset("ds")?.metrics).toEqual([]);
  });

  it("round-trips a dataset metric battery via setDatasetMetrics", () => {
    const kb = kbWith();
    const battery: MetricDescriptor[] = [
      { name: "customRatio", kind: "ratio", direction: "neutral", applicability: "needs a mask channel",
        cost: "on-admit", interpretation: "a custom ratio pred/true" },
    ];
    kb.setDatasetMetrics("ds", battery);
    const got = kb.getDataset("ds")?.metrics;
    expect(got).toHaveLength(1);
    expect(got?.[0].name).toBe("customRatio");
    expect(got?.[0].applicability).toBe("needs a mask channel");
    expect(got?.[0].direction).toBe("neutral");
  });

  it("simulation.metricValues defaults to empty and round-trips keyed values with trust metadata", () => {
    const kb = kbWith();
    kb.addSimulation({ id: "m1", datasetId: "ds", metrics: { valRmse: 0.3 } });
    expect(kb.getSimulation("m1")?.metricValues).toEqual({});

    const k = metricValueKey("customRatio", "val", "selection");
    const v: MetricValue = { value: 0.29, valid: true, ratioVsTruth: 0.29, note: "peak_ratio 0.68 ok" };
    kb.upsertMetricValues("m1", { [k]: v });

    const got = kb.getSimulation("m1")?.metricValues[k];
    expect(got?.value).toBe(0.29);
    expect(got?.valid).toBe(true);
    expect(got?.ratioVsTruth).toBe(0.29);
    // the flat metrics dict (the selection source) is untouched by the profile write
    expect(kb.getSimulation("m1")?.metrics.valRmse).toBe(0.3);
  });

  it("upsertMetricValues merges patch-wise (additive, mirrors updateSimulationMetrics)", () => {
    const kb = kbWith();
    kb.addSimulation({ id: "m1", datasetId: "ds" });
    const a = metricValueKey("tvarRatio", "val", "selection");
    const b = metricValueKey("customRatio", "val", "selection");
    kb.upsertMetricValues("m1", { [a]: { value: 0.8, valid: true, ratioVsTruth: 0.8, note: "" } });
    kb.upsertMetricValues("m1", { [b]: { value: 0.29, valid: true, ratioVsTruth: 0.29, note: "" } });
    const mv = kb.getSimulation("m1")?.metricValues;
    expect(Object.keys(mv ?? {})).toHaveLength(2);
    expect(mv?.[a].value).toBe(0.8);
    expect(mv?.[b].value).toBe(0.29);
  });

  it("upsert is a no-op on an absent simulation (no throw)", () => {
    const kb = kbWith();
    expect(() => kb.upsertMetricValues("nope", { x: { value: 1, valid: true, ratioVsTruth: null, note: "" } })).not.toThrow();
    expect(() => kb.setDatasetMetrics("nope", [])).not.toThrow();
  });

  it("DEFAULT-OFF PARITY: selectionScore is unchanged by the profile columns", () => {
    const kb = kbWith();
    kb.addSimulation({ id: "m1", datasetId: "ds", metrics: { valRmse: 0.3, objectiveScore: 0.5 } });
    // profile written, but selection still reads the flat metrics dict (objectiveScore ?? valRmse)
    kb.upsertMetricValues("m1", { [metricValueKey("tvarRatio", "val", "selection")]: { value: 0.8, valid: true, ratioVsTruth: 0.8, note: "" } });
    expect(kb.selectionScore({ valRmse: 0.3, objectiveScore: 0.5 })).toBe(0.5);
    expect(kb.selectionScore({ valRmse: 0.3 })).toBe(0.3);
    expect(kb.bestSimulation("ds")?.id).toBe("m1");
  });

  it("updateSimulationMetrics auto-projects metricValues once the battery is seeded", () => {
    const kb = kbWith("ds", []);
    kb.setDatasetMetrics("ds", defaultBattery());
    kb.addSimulation({ id: "m1", datasetId: "ds" });
    // a normal flat-metrics write now ALSO populates the keyed profile (log-only, one seam)
    kb.updateSimulationMetrics("m1", {
      tempVarRatioMean: 0.29, testFrmseMid: 0.07, stability: 1.0, valRmse: 0.3,
    });
    const mv = kb.getSimulation("m1")!.metricValues;
    expect(mv[metricValueKey("tvarRatio", "val", "selection")].value).toBe(0.29);
    expect(mv[metricValueKey("bandedFrmseMid", "test", "held-out")].value).toBe(0.07);
    // the flat selection source is untouched
    expect(kb.getSimulation("m1")!.metrics.valRmse).toBe(0.3);
  });

  it("NO projection when the battery is unseeded (inert default)", () => {
    const kb = kbWith("ds", []); // battery NOT seeded
    kb.addSimulation({ id: "m1", datasetId: "ds" });
    kb.updateSimulationMetrics("m1", { tempVarRatioMean: 0.29, valRmse: 0.3 });
    expect(kb.getSimulation("m1")!.metricValues).toEqual({}); // no battery → no profile written
  });

});

describe("metric battery", () => {
  it("is the field-evolution skeleton with both truth-ratio sides, as a fresh copy", () => {
    const b = defaultBattery();
    for (const name of ["tvarRatio", "bandedFrmseMid", "stabilityFinite", "tvrMinObs", "tvrMaxObs"]) {
      expect(b.some((m) => m.name === name)).toBe(true);
    }
    expect(b.every((m) => m.direction === "neutral")).toBe(true);
    b[0]!.name = "MUTATED";
    expect(defaultBattery()[0]!.name).not.toBe("MUTATED");
  });
});

// ── the projection seam must cover the ADMISSION path ──────────────────────
// The loop admits a candidate with its eval metrics in ONE addSimulation call (`runIteration` in
// discovery.ts), so a seam that lives only in updateSimulationMetrics would leave metricValues
// empty on the PRIMARY write path.
describe("metricValues project on addSimulation (the admission path)", () => {
  it("projects when a simulation is created WITH metrics", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "ds", description: null, tags: [] });
    kb.setDatasetMetrics("ds", defaultBattery());
    // the shape of real flat metrics
    kb.addSimulation({
      id: "ds-s001", datasetId: "ds",
      metrics: { tempVarRatioMinIcObs: 4.623568670425303e-6, tempVarRatioMaxIcObs: 3.1681726025437933,
                 valRmse: 0.43212225399454857 },
    });
    const mv = kb.getSimulation("ds-s001")!.metricValues;
    expect(Object.keys(mv).length).toBeGreaterThan(0);
    const lo = mv[metricValueKey("tvrMinObs", "val", "selection")];
    const hi = mv[metricValueKey("tvrMaxObs", "val", "selection")];
    expect(lo.value).toBeCloseTo(4.6235686e-6, 12);
    expect(hi.value).toBeCloseTo(3.1681726, 6);
    // both sides present ⇒ the two-sided band is readable; this candidate fails it BOTH ways
    expect(lo.value >= 0.5 && hi.value <= 2.0).toBe(false);
  });

  it("is a no-op when the battery is unseeded (unchanged inert default)", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "ds", description: null, tags: [] });
    kb.addSimulation({ id: "ds-s001", datasetId: "ds", metrics: { tempVarRatioMinIcObs: 0.9 } });
    expect(kb.getSimulation("ds-s001")!.metricValues).toEqual({});
  });

  it("is a no-op when the simulation carries no metrics", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "ds", description: null, tags: [] });
    kb.setDatasetMetrics("ds", defaultBattery());
    kb.addSimulation({ id: "ds-s002", datasetId: "ds" });
    expect(kb.getSimulation("ds-s002")!.metricValues).toEqual({});
  });
});
