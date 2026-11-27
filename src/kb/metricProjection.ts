// Project the flat `simulations.metrics` dict into the rich `metricValues` profile.
//
// The ~40 EvalResponse metric fields are ALREADY persisted flat (valRmse, tempVarRatioMean,
// {split}FrmseMid, stability, …). The projection adds NO new computation — it PROJECTS those flat
// values into keyed MetricValue records (metric × split × evalPass) with the signed ratio and the
// validity carried on the value. Pure + deterministic; the caller (discovery.ts persist sites) writes
// the result via kb.upsertMetricValues. Behavior-inert: stored, not rendered/selected-on until a run
// opts in.
//
// Split nuance (audited against evalProtocol.ts): some flat keys are split-PREFIXED ({split}FrmseMid,
// test/ood), some are VAL-eval-only facets (tempVarRatio*), some are per-eval (stability).
// Each projector below decides applicability for the requested `split` and returns null when N/A.

import {
  metricValueKey,
  type MetricDescriptor,
  type MetricValue,
} from "../protocol/records.js";

type FlatMetrics = Record<string, number>;
/** Given the flat metrics + the split being projected, return the MetricValue, or null if N/A here. */
type Projector = (m: FlatMetrics, split: string) => MetricValue | null;

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** Per-battery-metric projectors. Keyed by MetricDescriptor.name — the registry drives WHICH run, these
 *  drive HOW each is read out of the flat dict. Adding a battery metric here is the extension point. */
const PROJECTORS: Record<string, Projector> = {
  // signed temporal-variance ratio pred/true (the signed form of the unsigned `dyn`). Split-agnostic
  // facet (computed on the eval's selected split); surfaced as the signed ratio, target 1.0.
  tvarRatio: (m) => {
    const v = num(m.tempVarRatioMean);
    return v === null ? null : { value: v, valid: true, ratioVsTruth: v, note: "" };
  },
  // mid-band fractional RMSE — split-PREFIXED (test/ood only; val has no frmse).
  bandedFrmseMid: (m, split) => {
    const v = num(m[`${split}FrmseMid`]);
    return v === null ? null : { value: v, valid: true, ratioVsTruth: null, note: "" };
  },
  // finite-rollout stability (per eval). value = the stability scalar; valid = it is finite.
  stabilityFinite: (m) => {
    const v = num(m.stability);
    return v === null ? null : { value: v, valid: Number.isFinite(v), ratioVsTruth: null, note: "" };
  },
  // Per-IC observation facets (always-on log-only *IcObs flat keys) — the worst-IC
  // extremes for the deep panel. tvrMin is a signed amplitude ratio (target 1); phaseTrack/spectral
  // are diagnostics (no truth ratio). Split-agnostic (computed on the eval's selected split).
  tvrMinObs: (m) => {
    const v = num(m.tempVarRatioMinIcObs);
    return v === null ? null : { value: v, valid: true, ratioVsTruth: v, note: "" };
  },
  // The HIGH side of the truth-ratio family. Paired with tvrMinObs this is the two-sided band
  // (0.5 ≤ min AND max ≤ 2.0) — reporting min alone is blind to over-energization.
  tvrMaxObs: (m) => {
    const v = num(m.tempVarRatioMaxIcObs);
    return v === null ? null : { value: v, valid: true, ratioVsTruth: v, note: "" };
  },
  phaseTrackObs: (m) => {
    const v = num(m.phaseTrackMinIcObs);
    return v === null ? null : { value: v, valid: true, ratioVsTruth: null, note: "" };
  },
  spectralObs: (m) => {
    const v = num(m.spectralMaxIcObs);
    return v === null ? null : { value: v, valid: true, ratioVsTruth: null, note: "" };
  },
};

/**
 * SPLIT-AGNOSTIC projectors: they read a flat key that carries NO split dimension, so the value they
 * return is the same number whatever `split` is asked for — it is always the facet computed on the
 * eval's SELECTION split.
 *
 * ⚠️ These must be emitted under `val` ONLY. Emitting them under test/ood too publishes the
 * selection-split number under a `::test::`/`::ood::` label — a value tagged with a split it was
 * never measured on. They are SUPPRESSED rather than kept and marked, because information
 * preservation is total (the extra keys are pure mislabeling surface, carrying no data the val key
 * lacks) and absence is self-announcing where a mark is not — someone looking for an OOD number finds
 * nothing and asks, whereas a marked value invites reading past the mark.
 *
 * NOT listed here, deliberately:
 *  · `bandedFrmseMid`  — genuinely PER-SPLIT (reads `${split}FrmseMid`) and exists ONLY on test/ood;
 *                        suppressing its non-val keys would delete the only real held-out facet.
 * The premise of the suppression ("the extra keys carry no data") is true of the members of this set and FALSE
 * of `bandedFrmseMid`, which is why the suppression is per-projector rather than blanket.
 */
const SPLIT_AGNOSTIC = new Set([
  "tvarRatio", "stabilityFinite", "tvrMinObs", "tvrMaxObs", "phaseTrackObs", "spectralObs",
]);

/** The split under which a split-agnostic facet is published (the eval's selection split). */
const SELECTION_SPLIT = "val";

/** Project the flat metrics of ONE simulation into keyed MetricValues for the given (split, evalPass),
 *  over the dataset's battery. Only battery metrics with a projector + a present flat value are emitted,
 *  and split-agnostic facets are emitted under `val` only (see SPLIT_AGNOSTIC). */
export function metricValuesFromMetrics(
  flat: FlatMetrics,
  battery: MetricDescriptor[],
  split: string,
  evalPass: string,
): Record<string, MetricValue> {
  const out: Record<string, MetricValue> = {};
  for (const d of battery) {
    const proj = PROJECTORS[d.name];
    if (!proj) continue;
    if (SPLIT_AGNOSTIC.has(d.name) && split !== SELECTION_SPLIT) continue;
    const mv = proj(flat, split);
    if (mv) out[metricValueKey(d.name, split, evalPass)] = mv;
  }
  return out;
}

/** The battery-metric names the projection can currently emit (for tests / coverage checks). */
export const PROJECTABLE_METRICS = Object.keys(PROJECTORS);

// ── split allow-list — the test/ood HARD INVARIANT ─────────────────────────────────────────────────
/** The ONLY splits an AGENT-facing renderer (kb-show under profile, the prompt panel) may surface.
 *  test/ood are STRUCTURALLY excluded — they exist in `metricValues` for the reporting/manifest path,
 *  but the val→test overfitting gap is a POST-HOC diagnostic, never an in-loop signal (test/ood NEVER
 *  agent-visible). This is the single seam every agent renderer filters through. */
const AGENT_VISIBLE_SPLITS = new Set(["train", "val"]);

/** The split dimension of a `metricValueKey` (`metric::split::evalPass`). */
export function splitOfMetricKey(key: string): string {
  return key.split("::")[1] ?? "";
}

/** Filter a `metricValues` map to ONLY the agent-visible splits (train, val). Every agent-facing
 *  render path MUST pass through here so a test/ood key can never structurally reach the agent
 *  (decision-4 hard invariant). The reporting/manifest path reads the unfiltered map directly. */
export function agentVisibleMetricValues<T>(mv: Record<string, T>): Record<string, T> {
  const out: Record<string, T> = {};
  for (const [k, v] of Object.entries(mv)) {
    if (AGENT_VISIBLE_SPLITS.has(splitOfMetricKey(k))) out[k] = v;
  }
  return out;
}
