// metricValuesFromMetrics projection tests.
import { describe, it, expect } from "vitest";
import { metricValuesFromMetrics, PROJECTABLE_METRICS, agentVisibleMetricValues, splitOfMetricKey } from "./metricProjection.js";
import { metricValueKey, type MetricDescriptor, type MetricValue } from "../protocol/records.js";
import { defaultBattery } from "./metricRegistry.js";

const battery: MetricDescriptor[] = defaultBattery();

describe("metricValuesFromMetrics projection", () => {
  it("projects the signed tvar ratio (split-agnostic)", () => {
    const out = metricValuesFromMetrics({ tempVarRatioMean: 0.29 }, battery, "val", "selection");
    const mv = out[metricValueKey("tvarRatio", "val", "selection")];
    expect(mv.value).toBe(0.29);
    expect(mv.ratioVsTruth).toBe(0.29); // signed ratio, target 1.0
    expect(mv.valid).toBe(true);
  });

  it("projects bandedFrmseMid ONLY for the split-prefixed key (test), not val", () => {
    const test = metricValuesFromMetrics({ testFrmseMid: 0.07 }, battery, "test", "held-out");
    expect(test[metricValueKey("bandedFrmseMid", "test", "held-out")].value).toBe(0.07);
    // val has no frmse → nothing projected for bandedFrmseMid on val
    const val = metricValuesFromMetrics({ testFrmseMid: 0.07 }, battery, "val", "selection");
    expect(val[metricValueKey("bandedFrmseMid", "val", "selection")]).toBeUndefined();
  });

  it("stabilityFinite carries the finite flag", () => {
    const ok = metricValuesFromMetrics({ stability: 1.0 }, battery, "val", "selection");
    expect(ok[metricValueKey("stabilityFinite", "val", "selection")].valid).toBe(true);
  });

  it("emits nothing for absent flat values (non-null-safe)", () => {
    expect(metricValuesFromMetrics({}, battery, "val", "selection")).toEqual({});
  });

  it("projects the per-IC observation facets from the *IcObs flat keys", () => {
    const gen = defaultBattery();
    const out = metricValuesFromMetrics(
      { tempVarRatioMinIcObs: 0.31, phaseTrackMinIcObs: 0.65, spectralMaxIcObs: 2.4 },
      gen, "val", "selection");
    expect(out[metricValueKey("tvrMinObs", "val", "selection")].value).toBe(0.31);
    expect(out[metricValueKey("tvrMinObs", "val", "selection")].ratioVsTruth).toBe(0.31); // signed amplitude ratio
    expect(out[metricValueKey("phaseTrackObs", "val", "selection")].value).toBe(0.65);
    expect(out[metricValueKey("spectralObs", "val", "selection")].value).toBe(2.4);
  });

  // The HIGH side is computed, transported and persisted; without its projection the panel cannot
  // show whether the two-sided band is met.
  it("projects BOTH sides of the truth-ratio family, so the two-sided band is readable", () => {
    const gen = defaultBattery();
    const out = metricValuesFromMetrics(
      { tempVarRatioMinIcObs: 0.31, tempVarRatioMaxIcObs: 7.2 },
      gen, "val", "selection");
    const lo = out[metricValueKey("tvrMinObs", "val", "selection")];
    const hi = out[metricValueKey("tvrMaxObs", "val", "selection")];
    expect(lo.value).toBe(0.31);
    expect(hi.value).toBe(7.2);
    expect(hi.ratioVsTruth).toBe(7.2); // signed ratio against truth, same as the low side
    // The point of the pair: this candidate is over-energized, which min alone cannot say.
    expect(lo.value >= 0.5 && hi.value <= 2.0).toBe(false);
  });

  it("a healthy candidate reads inside the band on both sides", () => {
    const gen = defaultBattery();
    const out = metricValuesFromMetrics(
      { tempVarRatioMinIcObs: 0.94, tempVarRatioMaxIcObs: 1.08 },
      gen, "val", "selection");
    const lo = out[metricValueKey("tvrMinObs", "val", "selection")].value;
    const hi = out[metricValueKey("tvrMaxObs", "val", "selection")].value;
    expect(lo >= 0.5 && hi <= 2.0).toBe(true);
  });

  it("the high side stays absent when the eval field is (no silent zero)", () => {
    const gen = defaultBattery();
    const out = metricValuesFromMetrics({ tempVarRatioMinIcObs: 0.9 }, gen, "val", "selection");
    expect(out[metricValueKey("tvrMaxObs", "val", "selection")]).toBeUndefined();
  });
});

describe("split allow-list (test/ood NEVER agent-visible)", () => {
  const mk = (): Record<string, MetricValue> => ({
    [metricValueKey("tvarRatio", "train", "selection")]: { value: 0.9, valid: true, ratioVsTruth: 0.9, note: "" },
    [metricValueKey("tvarRatio", "val", "selection")]: { value: 0.8, valid: true, ratioVsTruth: 0.8, note: "" },
    [metricValueKey("bandedFrmseMid", "test", "held-out")]: { value: 0.07, valid: true, ratioVsTruth: null, note: "" },
    [metricValueKey("bandedFrmseMid", "ood", "held-out")]: { value: 0.09, valid: true, ratioVsTruth: null, note: "" },
  });

  it("splitOfMetricKey parses the split dimension", () => {
    expect(splitOfMetricKey(metricValueKey("tvarRatio", "val", "selection"))).toBe("val");
    expect(splitOfMetricKey(metricValueKey("bandedFrmseMid", "ood", "held-out"))).toBe("ood");
  });

  it("agentVisibleMetricValues keeps ONLY train+val and structurally drops every test/ood key", () => {
    const visible = agentVisibleMetricValues(mk());
    const splits = Object.keys(visible).map(splitOfMetricKey);
    // the hard invariant: NO test/ood key survives to an agent renderer.
    expect(splits).not.toContain("test");
    expect(splits).not.toContain("ood");
    expect(new Set(splits)).toEqual(new Set(["train", "val"]));
    // and train/val values pass through untouched.
    expect(visible[metricValueKey("tvarRatio", "val", "selection")].value).toBe(0.8);
  });
});

// ── split-agnostic facets are published under `val` ONLY ────────────────────
// The fixture instantiates the UNSAFE state (a simulation carrying split-agnostic flat facets AND a
// genuinely per-split one) rather than asserting on a clean case: a test which never constructs the
// hazard has not tested for it.
describe("split replication — agnostic facets emit under val only", () => {
  const gen = defaultBattery();
  // the shape of real flat metrics + a genuine per-split frmse value
  const flat = {
    tempVarRatioMinIcObs: 0.01726641742311876,
    tempVarRatioMaxIcObs: 6.9692912940896825,
    phaseTrackMinIcObs: -0.9032149508331874,
    spectralMaxIcObs: 903838421.9605298,
    testFrmseMid: 0.07,
    oodFrmseMid: 0.11,
  };

  it("suppresses the ::test:: and ::ood:: keys for split-agnostic facets", () => {
    for (const [split, pass] of [["test", "held-out"], ["ood", "held-out"]] as const) {
      const out = metricValuesFromMetrics(flat, gen, split, pass);
      for (const name of ["tvrMinObs", "tvrMaxObs", "phaseTrackObs", "spectralObs", "tvarRatio", "stabilityFinite"]) {
        expect(out[metricValueKey(name, split, pass)]).toBeUndefined();
      }
    }
  });

  it("still emits them under val, with the values intact", () => {
    const out = metricValuesFromMetrics(flat, gen, "val", "selection");
    expect(out[metricValueKey("tvrMinObs", "val", "selection")].value).toBe(0.01726641742311876);
    expect(out[metricValueKey("tvrMaxObs", "val", "selection")].value).toBe(6.9692912940896825);
    expect(out[metricValueKey("tvrMaxObs", "val", "selection")].ratioVsTruth).toBe(6.9692912940896825);
  });

  it("does NOT suppress bandedFrmseMid — genuinely per-split, and test/ood is where it LIVES", () => {
    const t = metricValuesFromMetrics(flat, gen, "test", "held-out");
    const o = metricValuesFromMetrics(flat, gen, "ood", "held-out");
    expect(t[metricValueKey("bandedFrmseMid", "test", "held-out")].value).toBe(0.07);
    expect(o[metricValueKey("bandedFrmseMid", "ood", "held-out")].value).toBe(0.11);
    // and they are DIFFERENT numbers — the property that distinguishes a real per-split facet from a
    // replicated one, and the reason a blanket suppression would have destroyed data.
    expect(t[metricValueKey("bandedFrmseMid", "test", "held-out")].value)
      .not.toBe(o[metricValueKey("bandedFrmseMid", "ood", "held-out")].value);
  });

  it("no key anywhere carries a split it was not measured on", () => {
    const all: string[] = [];
    for (const [split, pass] of [["val", "selection"], ["test", "held-out"], ["ood", "held-out"]] as const) {
      all.push(...Object.keys(metricValuesFromMetrics(flat, gen, split, pass)));
    }
    const agnosticOffVal = all.filter((k) => {
      const [name, split] = k.split("::");
      return ["tvrMinObs", "tvrMaxObs", "phaseTrackObs", "spectralObs", "tvarRatio", "stabilityFinite"]
        .includes(name) && split !== "val";
    });
    expect(agnosticOffVal).toEqual([]);
  });
});
