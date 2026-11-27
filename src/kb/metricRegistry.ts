// Dataset metric battery: the ORDERED list of metrics recorded for every dataset (its
// `dataset.metrics` battery). `discovery.ts` seeds it per dataset at kb-init and `store.ts` projects
// values into the `metricValues` records on every eval. Log-only: it changes no prompt and no
// selection behavior; the descriptors are neutral diagnostics.

import type { MetricDescriptor } from "../protocol/records.js";

/** The field-evolution skeleton: {invariant/mean} + {the spatially-concentrated
 *  dynamic structure RMSE averages away} + {a RATE ratio} + {object/BC respect} + {stability}. All are
 *  ALREADY-COMPUTED EvalResponse fields surfaced as neutral diagnostics (no imposed direction). */
const CORE_GENERIC: MetricDescriptor[] = [
  { name: "tvarRatio", kind: "ratio", direction: "neutral", applicability: "",
    cost: "every-iter", interpretation: "signed temporal-variance ratio pred/true; <1 damped (toward freeze), >1 over-energetic" },
  // `applicability` is NOT decorative here: this facet reads `{split}FrmseMid`, which only the
  // held-out splits produce, so a run that evaluates val (+train) alone can never populate it. Left
  // blank it would advertise a measurement that is absent on every admitted simulation of such a run,
  // and an absent advertised facet reads as "measured, nothing there" — worse than an unadvertised
  // one. The descriptor says what it needs, so absence is legible instead of mute.
  { name: "bandedFrmseMid", kind: "ratio", direction: "neutral",
    applicability: "held-out split evaluated (test/ood); absent on a val-only run",
    cost: "on-admit", interpretation: "mid-band fractional RMSE; the dynamic structure the full-field RMSE averages away" },
  { name: "stabilityFinite", kind: "bool", direction: "neutral", applicability: "",
    cost: "every-iter", interpretation: "did the rollout stay finite over the horizon" },
  // Per-IC OBSERVATION facets (worst-IC extremes the mean hides) — deep-panel motion detail;
  // always-on log-only. Neutral diagnostics, never a selection objective.
  { name: "tvrMinObs", kind: "ratio", direction: "neutral", applicability: "",
    cost: "every-iter", interpretation: "worst-IC temporal-amplitude ratio, LOW side (the frozen-IC signal the mean hides)" },
  // The HIGH side of the same truth-ratio family. Surfacing only the low side makes the panel blind to
  // OVER-ENERGIZATION: a one-sided sustain criterion passes candidates whose "sustained" motion is
  // blow-up, and a min-only view cannot distinguish over-energized or band-inconsistent candidates
  // from healthy ones. The band is two-sided (0.5 ≤ min AND max ≤ 2.0), so a panel that reports only
  // `min` cannot show whether the criterion is met. The value is computed, transported and persisted
  // as `tempVarRatioMaxIcObs`.
  { name: "tvrMaxObs", kind: "ratio", direction: "neutral", applicability: "",
    cost: "every-iter", interpretation: "worst-IC temporal-amplitude ratio, HIGH side (the over-energized/blow-up signal the mean hides)" },
  { name: "phaseTrackObs", kind: "ratio", direction: "neutral", applicability: "",
    cost: "every-iter", interpretation: "worst-IC track-vs-replay genuineness (≈1 genuine, ≈0 drifter/replay)" },
  { name: "spectralObs", kind: "ratio", direction: "neutral", applicability: "",
    cost: "every-iter", interpretation: "noisiest-IC high-k spectral deviation (over-smoothing / high-k blow-up)" },
];

/** The metric battery seeded for every dataset. Returns a COPY so callers cannot mutate the module
 *  constant. */
export function defaultBattery(): MetricDescriptor[] {
  return CORE_GENERIC.map((m) => ({ ...m }));
}
