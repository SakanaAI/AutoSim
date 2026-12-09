// No advertised-but-null surface: every metric a dataset's battery ADVERTISES must either project a
// value from what a normal selection eval produces, or DECLARE what it needs in `applicability`.
//
// `datasets.metrics` is the dataset's own claim about what is measured, complete with a one-line
// interpretation. Two of the seven advertised generic facets need care: `stabilityFinite`, whose flat
// source `stability` must be copied from `errorTrace.stability`, and `bandedFrmseMid`, which is
// computable only on the held-out splits that a val-only run never evaluates.
//
// An advertised facet that is always absent reads as "measured, nothing there", which is a stronger
// and more misleading claim than saying nothing at all. So: populate it, or say what it needs.

import { describe, expect, it } from "vitest";

import { defaultBattery } from "./metricRegistry.js";
import { metricValuesFromMetrics, PROJECTABLE_METRICS } from "./metricProjection.js";

/** The flat metrics a normal val-only selection eval produces, with every key the generic battery's
 *  projectors read. Deliberately a val-only shape: that is the configuration of a normal run. */
const SELECTION_FLAT: Record<string, number> = {
  tempVarRatioMean: 0.75,
  stability: 1.4,
  tempVarRatioMinIcObs: 0.37,
  tempVarRatioMaxIcObs: 1.0,
  phaseTrackMinIcObs: 0.89,
  spectralMaxIcObs: 0.36,
};


describe("advertised battery metrics", () => {
  it("projects every generic facet a val-only selection eval can produce", () => {
    const battery = defaultBattery();
    const values = metricValuesFromMetrics(SELECTION_FLAT, battery, "val", "selection");
    const projected = new Set(Object.keys(values).map((k) => k.split("::")[0]));

    for (const descriptor of battery) {
      if (descriptor.applicability) continue;   // declares what it needs; absence is legible
      expect(projected, `${descriptor.name} is advertised unconditionally but projected nothing`)
        .toContain(descriptor.name);
    }
  });

  it("populates stabilityFinite, which was advertised and never written", () => {
    const battery = defaultBattery();
    const values = metricValuesFromMetrics(SELECTION_FLAT, battery, "val", "selection");
    expect(values["stabilityFinite::val::selection"]).toMatchObject({ value: 1.4, valid: true });

    // The regression itself: without the flat key the facet is silently absent, which is exactly the
    // state the KBs were in. This asserts the absence is caused by the missing key and nothing else,
    // so the fix (writing `stability` in discovery.ts) is the whole fix.
    const { stability: _omitted, ...withoutStability } = SELECTION_FLAT;
    const degraded = metricValuesFromMetrics(withoutStability, battery, "val", "selection");
    expect(degraded["stabilityFinite::val::selection"]).toBeUndefined();
  });

  it("declares what bandedFrmseMid needs rather than advertising it unconditionally", () => {
    const descriptor = defaultBattery().find((m) => m.name === "bandedFrmseMid")!;
    expect(descriptor.applicability).toContain("held-out");
    // And it still projects where it IS applicable, so the declaration did not retire a real facet.
    const values = metricValuesFromMetrics(
      { ...SELECTION_FLAT, testFrmseMid: 0.21 }, [descriptor], "test", "held-out");
    expect(values["bandedFrmseMid::test::held-out"]).toMatchObject({ value: 0.21 });
  });

  it("gives every advertised facet a projector at all", () => {
    // A descriptor with no projector can never produce a value under any configuration — the most
    // absolute form of advertised-but-null.
    for (const descriptor of defaultBattery()) {
      expect(PROJECTABLE_METRICS, `${descriptor.name} has no projector`)
        .toContain(descriptor.name);
    }
  });
});
