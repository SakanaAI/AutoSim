// The horizon-resolved reading, as pure arithmetic. Every case below is a shape the 20260729
// tensor_ds analysis measured and the horizon-pooled `valRmse` cannot express.

import { describe, it, expect } from "vitest";
import {
  bandProfileMetrics, computeBandProfile, computeHorizonProfile, horizonProfileMetrics,
  horizonProfileLines, horizonProfileNote, tableSteps,
} from "./horizonProfile.js";

/** `rmse_s = A·s^p`, a growth law that fits measured horizon curves at R² 0.994-0.9995. */
const powerLaw = (A: number, p: number, n: number) =>
  Array.from({ length: n }, (_, i) => A * Math.pow(i + 1, p));

describe("computeHorizonProfile", () => {
  it("recovers the power-law growth exponent of the curve", () => {
    const prof = computeHorizonProfile({ perStepRmse: powerLaw(0.0395, 0.8, 32) })!;
    expect(prof.growth!.exponent).toBeCloseTo(0.8, 6);
    expect(prof.growth!.r2).toBeCloseTo(1, 6);
    expect(prof.growth!.steps).toBe(32);
    expect(prof.firstStepRmse).toBeCloseTo(0.0395, 9);
    expect(prof.horizon).toBe(32);
  });

  it("excludes the saturated plateau from the fit instead of averaging it in", () => {
    // The measured shape: a power law that flattens once it reaches the climatological ceiling.
    // Fitting the plateau would drag `p` toward 0 for exactly the candidates that saturate soonest,
    // so the fit must stop at the crossover. Steps 1-15 grow at p=0.8; 16-32 sit on the control.
    const ceiling = 0.373;
    const curve = powerLaw(0.0395, 0.8, 32).map((v) => Math.min(v, ceiling));
    const prof = computeHorizonProfile({ perStepRmse: curve, referenceRmse: ceiling })!;
    expect(prof.crossoverStep).not.toBeNull();
    expect(prof.growth!.steps).toBe(prof.crossoverStep! - 1);
    expect(prof.growth!.exponent).toBeCloseTo(0.8, 6);
    // Mutation guard: including the plateau gives a materially different (flatter) exponent, so this
    // test fails if the exclusion is dropped.
    const naive = computeHorizonProfile({ perStepRmse: curve })!;
    expect(naive.growth!.exponent).toBeLessThan(0.7);
  });

  it("reports the step at which the curve reaches the spatial-mean control, per step", () => {
    // The control's own curve is near-flat but not exactly flat, so the comparison is step-by-step.
    const reference = Array.from({ length: 8 }, (_, i) => 0.30 + 0.01 * i);
    const curve = [0.05, 0.10, 0.20, 0.33, 0.40, 0.45, 0.48, 0.50];
    const prof = computeHorizonProfile({ perStepRmse: curve, referenceCurve: reference })!;
    expect(prof.crossoverStep).toBe(4);          // 0.33 >= 0.33, and 0.20 < 0.32 at step 3
    expect(prof.referenceCurve).toEqual(reference);
  });

  it("leaves the crossover null when the whole curve beats the control", () => {
    const prof = computeHorizonProfile({ perStepRmse: [0.01, 0.02, 0.03], referenceRmse: 0.4 })!;
    expect(prof.crossoverStep).toBeNull();
    expect(prof.growth!.steps).toBe(3);
  });

  it("reads the predictable horizon off the correlation curve", () => {
    const prof = computeHorizonProfile({
      perStepRmse: powerLaw(0.04, 0.8, 6),
      perStepCorrelation: [0.99, 0.93, 0.75, 0.43, 0.0, -0.12],
    })!;
    expect(prof.decorrelationStep).toBe(5);
    expect(prof.correlation).toHaveLength(6);
  });

  it("separates the two tensor_ds basins, which the pooled scalar ranks backwards", () => {
    // Frozen shrinkage regression: pooled 0.3467 (the lowest score), correlated with nothing from
    // step 1. Working solver: pooled 0.3563 (WORSE), tracking to step ~16.
    const frozen = computeHorizonProfile({
      perStepRmse: [0.098, 0.171, 0.266, 0.348, 0.380, 0.376, 0.380, 0.371],
      perStepCorrelation: [0.02, 0.01, 0.0, -0.01, 0.0, 0.0, 0.0, 0.0],
      referenceRmse: 0.373,
    })!;
    const alive = computeHorizonProfile({
      perStepRmse: [0.047, 0.077, 0.137, 0.248, 0.336, 0.373, 0.475, 0.509],
      perStepCorrelation: [0.99, 0.97, 0.93, 0.74, 0.43, 0.03, -0.02, -0.05],
      referenceRmse: 0.373,
    })!;
    expect(frozen.decorrelationStep).toBe(3);
    expect(alive.decorrelationStep).toBe(7);
    expect(alive.firstStepRmse!).toBeLessThan(frozen.firstStepRmse!);
    expect(alive.crossoverStep!).toBeGreaterThan(frozen.crossoverStep!);
  });

  it("returns null rather than a zero-filled reading when there is no curve", () => {
    expect(computeHorizonProfile({ perStepRmse: null })).toBeNull();
    expect(computeHorizonProfile({ perStepRmse: [] })).toBeNull();
    expect(computeHorizonProfile({ perStepRmse: [0, 0] })).toBeNull();
  });

  it("keeps step alignment when the scorer could not measure some steps", () => {
    const prof = computeHorizonProfile({
      perStepRmse: [0.05, 0.1, 0.2],
      perStepCorrelation: [0.9, null, 0.1],
    })!;
    expect(prof.correlation).toEqual([0.9, null, 0.1]);
    expect(prof.decorrelationStep).toBeNull();     // a null is "unmeasurable", never "decorrelated"
    expect(prof.horizon).toBe(3);
  });

  it("does not fit a growth law from fewer than three usable points", () => {
    expect(computeHorizonProfile({ perStepRmse: [0.05, 0.1] })!.growth).toBeNull();
  });
});

describe("horizonProfileMetrics", () => {
  it("emits the shape scalars as numeric fields", () => {
    const prof = computeHorizonProfile({
      perStepRmse: powerLaw(0.04, 0.8, 16),
      perStepCorrelation: Array.from({ length: 16 }, (_, i) => 1 - i / 8),
      referenceRmse: 0.373,
    });
    const m = horizonProfileMetrics(prof);
    expect(m.valErrorGrowthExponent).toBeCloseTo(0.8, 6);
    expect(m.valErrorGrowthR2).toBeCloseTo(1, 6);
    expect(m.valFirstStepRmse).toBeCloseTo(0.04, 9);
    expect(m.valDecorrelationStep).toBe(9);
    expect(Object.values(m).every((v) => Number.isFinite(v))).toBe(true);
  });

  it("omits keys it cannot measure rather than reporting 0", () => {
    const m = horizonProfileMetrics(computeHorizonProfile({ perStepRmse: [0.05, 0.1] }));
    expect(m.valErrorGrowthExponent).toBeUndefined();
    expect(m.valDecorrelationStep).toBeUndefined();
    expect(m.valControlCrossoverStep).toBeUndefined();
    expect(horizonProfileMetrics(null)).toEqual({});
  });
});

describe("the rendered block", () => {
  it("prints one row per step at the standing selection horizon", () => {
    expect(tableSteps(32)).toHaveLength(32);
    const prof = computeHorizonProfile({ perStepRmse: powerLaw(0.04, 0.8, 32), referenceRmse: 0.373 });
    const table = horizonProfileLines(prof).join("\n").split("```")[1]!.trim().split("\n");
    expect(table).toHaveLength(33);              // header + 32 step rows
    expect(table[1]!.trim().startsWith("1 ")).toBe(true);
    expect(table.at(-1)!.trim().startsWith("32 ")).toBe(true);
  });

  it("subsamples a long horizon but always keeps the endpoints", () => {
    const steps = tableSteps(256);
    expect(steps.length).toBeLessThan(40);
    expect(steps[0]).toBe(1);
    expect(steps.at(-1)).toBe(256);
  });

  it("states it is a reference point and never a target", () => {
    const text = horizonProfileLines(
      computeHorizonProfile({ perStepRmse: powerLaw(0.04, 0.8, 8), referenceRmse: 0.373 }),
      { simulationId: "d1-s007" },
    ).join("\n");
    expect(text).toContain("d1-s007");
    expect(text).toContain("reference points, not a target");
    expect(text).toContain("damping the prediction is not progress");
    expect(text).toContain("error grows as step^0.80");
  });

  it("renders nothing at all when there is no profile", () => {
    expect(horizonProfileLines(null)).toEqual([]);
    expect(horizonProfileNote(null)).toBe("");
  });

  it("summarises the shape in one line for the durable records", () => {
    const note = horizonProfileNote(computeHorizonProfile({
      perStepRmse: [0.05, 0.1, 0.2, 0.4], perStepCorrelation: [0.9, 0.5, 0.1, -0.1],
      referenceRmse: 0.373,
    }));
    expect(note).toContain("horizon profile:");
    expect(note).toContain("decorrelates at step 4");
    expect(note).toContain("growth step^");
  });
});

// ── the same fitter, on the wavenumber axis ─────────────────────────────────────────────────────
//
// The time-axis exponent was populated on essentially every scored attempt and demonstrably read by
// the agents; nothing analogous existed for |k|, which is the axis a scale-dependent model error
// lives on. These cases pin that the wavenumber reading is the SAME arithmetic on the band arrays
// `errorTrace.spectral` already carries, and that it declines to report where it cannot measure.

const EDGES = [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0];
const centres = EDGES.slice(0, -1).map((lo, i) => 0.5 * (lo + EDGES[i + 1]!));

describe("computeBandProfile — the wavenumber axis", () => {
  it("recovers a power-law slope of relative band error against |k|", () => {
    const bandsRelative = centres.map((k) => 0.3 * Math.pow(k, 1.4));
    const p = computeBandProfile({ bandsRelative, bandEdgesNyquist: EDGES })!;
    expect(p.exponent).toBeCloseTo(1.4, 6);
    expect(p.r2).toBeCloseTo(1, 6);
    expect(p.bands).toBe(8);
    expect(p.kRange[0]).toBeCloseTo(centres[0]!, 9);
  });

  it("fits only the bands that carry a measurable relative reading", () => {
    // The top three bands are at the truth's round-off floor, so the relative reading reports them as null. They must
    // be EXCLUDED from the fit, not zero-filled — a zero would drag the slope toward the value that
    // says "the candidate is perfect at small scales", which is the reading the null exists to avoid.
    const bandsRelative: (number | null)[] = centres.map((k) => 0.3 * Math.pow(k, 1.4));
    bandsRelative[5] = null; bandsRelative[6] = null; bandsRelative[7] = null;
    const p = computeBandProfile({ bandsRelative, bandEdgesNyquist: EDGES })!;
    expect(p.bands).toBe(5);
    expect(p.exponent).toBeCloseTo(1.4, 6);
  });

  it("returns null rather than a fitted line when fewer than three bands are measurable", () => {
    const bandsRelative: (number | null)[] = centres.map(() => null);
    bandsRelative[0] = 0.1; bandsRelative[1] = 0.2;
    expect(computeBandProfile({ bandsRelative, bandEdgesNyquist: EDGES })).toBeNull();
    expect(computeBandProfile({})).toBeNull();
    expect(computeBandProfile(undefined)).toBeNull();
    // A malformed pairing (edges that do not bound the bands) is refused, not silently re-indexed.
    expect(computeBandProfile({ bandsRelative: [0.1, 0.2, 0.3], bandEdgesNyquist: EDGES })).toBeNull();
  });

  it("persists its scalars beside the time-axis family and renders in the same block", () => {
    const bandsRelative = centres.map((k) => 0.3 * Math.pow(k, 1.4));
    const band = computeBandProfile({ bandsRelative, bandEdgesNyquist: EDGES })!;
    const metrics = bandProfileMetrics(band);
    expect(metrics.valErrorBandExponent).toBeCloseTo(1.4, 6);
    expect(metrics.valErrorBandR2).toBeCloseTo(1, 6);
    expect(metrics.valErrorBandFitBands).toBe(8);
    expect(bandProfileMetrics(null)).toEqual({});

    const prof = computeHorizonProfile({ perStepRmse: powerLaw(0.04, 0.8, 8) });
    const withBand = horizonProfileLines(prof, { band }).join("\n");
    expect(withBand).toContain("error vs WAVENUMBER");
    expect(withBand).toContain("|k|^1.40");
    // The two axes are in ONE block, and the block still says it is not a target.
    expect(withBand).toContain("error grows as step^0.80");
    expect(withBand).toContain("not a target");
    // Absent band reading ⇒ byte-identical to the pre-existing block.
    expect(horizonProfileLines(prof)).toEqual(horizonProfileLines(prof, { band: null }));
    expect(horizonProfileLines(prof).join("\n")).not.toContain("WAVENUMBER");
  });
});
