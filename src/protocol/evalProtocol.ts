// The TS↔data-plane contract. The control plane sends an EvalRequest to the
// data-plane runner (a simulation's run-code + a dataset reference); the runner
// returns an EvalResponse (a scalar verdict + structured error trace). Arrays
// never cross this boundary. See planes.svg.

import { z } from "zod";
import { PackedCapabilityBundle } from "./capabilityProtocol.js";
import { ProblemProtocol } from "./problemProtocol.js";

export const EvalRequest = z.object({
  /** The simulation whose run-code is executed. */
  simulationId: z.string().min(1),
  datasetId: z.string().min(1),
  /** The simulation's run-code (defines rollout), kept opaque to the control plane. */
  runCode: z.string(),
  language: z.string().default("python"),
  /** Optional content-addressed multi-file candidate. The legacy runCode remains present for
   *  code analysis/provenance; when supplied, the sandbox child executes this exact bundle. */
  capabilityBundle: PackedCapabilityBundle.optional(),
  /** Immutable capabilities IMPORTED by the candidate (`candidate.json` `uses`). The child verifies
   *  each bundle independently, materializes its source read-only, and puts that root on the import
   *  path — no entry point is imported and `configure()` is not called. Orthogonal to
   *  `capabilityBundle`: an ordinary inline `runCode` may import these. */
  usedCapabilities: z.array(PackedCapabilityBundle).default([]),
  /** Dataset KB instance: code that loads the splits (defines load_samples). */
  accessCode: z.string().default(""),
  /** Seed analysis KB instance: the comparison harness (defines compare). */
  comparisonCode: z.string().default(""),
  /** Physics field names, for the error trace. */
  fieldNames: z.array(z.string()).default([]),
  /** Ordered time-independent spatial input channels, kept separate from scored fieldNames. */
  staticFieldNames: z.array(z.string()).default([]),
  /** Recorded treatment switch. False preserves the legacy access/rollout contract. */
  exposeStaticFields: z.boolean().default(false),
  /** Evaluation splits: train=feedback/fit, val=selection, test=in-dist report,
   *  ood=out-of-distribution generalization (longer horizon / unseen regime). */
  splits: z.array(z.string()).default(["train", "val", "test", "ood"]),
  /** When false, the simulation's optional fit(train) hook is NOT run. */
  fit: z.boolean().default(true),
  /** When true, compute physics-aware diagnostics (per-field/spectral/...). */
  feedback: z.boolean().default(true),
  /** Selection objective. `application` (every candidate evaluation): the runner sets objectiveScore
   *  from the `objective` function of the dataset's metric hook when the hook defines one
   *  (`py/autosim_eval/metric_hooks.py`), else objectiveScore is the validation RMSE. `rmse` (the
   *  controls and the held-out re-evaluations): the validation RMSE. Never agent-visible. */
  objective: z.enum(["rmse", "application"]).default("rmse"),
  /** Sample-selection seed override (multi-seed re-validation). The
   *  access code reads it from $AUTOSIM_INTERNAL_EVAL_SEED to draw a different sample set, so an
   *  admitted simulation can be re-checked on fresh data before counting as confirmed. */
  seed: z.number().int().optional(),
  /** rmse@T terminal horizon: roll the split to this many steps for the
   *  long-horizon terminal pass (the access reads $AUTOSIM_INTERNAL_RP_HORIZON at load, per-trajectory
   *  capped at the available frames). Omitted => the seed-baked horizon (normal eval). */
  rolloutHorizon: z.number().int().positive().optional(),
  /** Fit/roll split: supervise the candidate's `fit()` at THIS depth while the scored splits roll
   *  to `rolloutHorizon`. Parent-side only — the TRAIN split's targets are truncated to `fitHorizon`,
   *  which sets both the supervision depth and the train roll depth; val/test/ood are untouched.
   *
   *  Why it exists: a per-lead-table candidate (`out[k] = f_k(window)`, no state feed-forward) sizes
   *  itself from `train[0]["data_out"].shape[0]`, so it silently REDEFINES ITSELF when the horizon
   *  moves. Probing it at T=256 fits a K=256 model and reports genuineness for a run whose admitted
   *  artifact was K=16. Fit at the admission horizon, roll long, and the class collapses honestly.
   *
   *  Omitted => fit depth == roll depth. Must be ≤ rolloutHorizon,
   *  and the train split must actually be able to supply it — both are hard errors, never truncations. */
  fitHorizon: z.number().int().positive().optional(),
  /** Positional scored-field override: the shared scorer slices BOTH preds and targets to the first N
   *  channels before every metric. Legacy +p controls set N=2 for velocity-only comparability.
   *  Omitted means all named physics fields: masks are excluded by name and pressure is scored with
   *  the gauge-invariant contract documented on EvalResponse. */
  nScoredFields: z.number().int().positive().optional(),
  /** When set, the parent-side scorer STAGES the scored selection-split rollout (truth +
   *  pred fp16 + provenance) to this path, for replay-rendering. Set by the loop ONLY on the
   *  selection eval; the loop promotes-or-unlinks after the gate (admission is TS-side). Absent =>
   *  no artifact. Must be unique per eval (the parallel executor). */
  dumpRollout: z.string().optional(),
  dumpTrainRollout: z.string().optional(),
  /** The val RMSE at or below which the staged frames are stored at float32 instead of float16.
   *  Set by the loop to the run's own `solvedRmse`, so the artifacts that get full precision are
   *  exactly the ones a result would be quoted from. Absent => fp16 always. fp16 quantizes at ~1e-5
   *  of the field magnitude, which is ABOVE the true error of a solving candidate: a solve at an RMSE
   *  of order 1e-7 renders as pure quantization speckle, with most cells bit-identical to truth. */
  dumpRolloutFp32Rmse: z.number().optional(),
  /** The dataset's evaluation protocol (`problemProtocol.ts`). Absent or null = `rollout`, the
   *  legacy request. Under `predict` the runner calls the declared entry function on the examples of
   *  each split and scores the outputs; the rollout-only fields above (horizons, static fields,
   *  spatial scale, per-IC facets, the comparison harness) are not read. */
  protocol: ProblemProtocol.nullable().optional(),
  /** `predict` only: score this framework control in place of `runCode`. `train_mean` predicts the
   *  training mean of each output for every example (the startup health check). */
  control: z.enum(["train_mean"]).optional(),
  /** `predict` with `protocol.refitSplits`: fit the program once on each refit split (a fresh child
   *  each) and score each fit on validation, in place of the ordinary evaluation. */
  refit: z.boolean().optional(),
});
export type EvalRequest = z.infer<typeof EvalRequest>;

/** The scorer's own log-log fit of the RELATIVE band error against `|k|`, emitted on the scored
 *  surface as `errorTrace.spectral.bandPowerLaw` (`py/autosim_eval/seed/rollout_rmse.py`
 *  `_band_power_law`) and read back by `computeBandProfile` in `src/analysis/horizonProfile.ts`.
 *
 *  It is the one HETEROGENEOUS value under `spectral`: every other key is a number, a null, an
 *  array, or a record of arrays, and this one is an object mixing floats, an int, and a string. It
 *  is spelled out here rather than admitted by `z.any()` because an untyped escape hatch on this
 *  union would stop the boundary checking any of the band keys' shapes — the schema is the only
 *  thing standing between a producer-side rename and a silently-null reader.
 *
 *  `null` (fewer than three measurable bands => an unfittable curve) is already admitted by the
 *  union's `z.null()` member, so it is deliberately NOT restated as `.nullable()` here. */
const BandPowerLaw = z.object({
  /** Slope of log(relative band error) against log(band-centre |k|): >0 = wronger at small scales. */
  exponent: z.number(),
  /** How well the power law actually holds. A low R² is a result, not a defect. */
  r2: z.number(),
  /** Count of bands the fit used — those whose truth energy clears the round-off floor. */
  bands: z.number().int().nonnegative(),
  /** Self-describing units for `exponent`'s x-axis; the reader must not assume them. */
  kUnits: z.string(),
});
export type BandPowerLaw = z.infer<typeof BandPowerLaw>;

/** Structured error trace — what a wrong simulation got wrong (advisory, systematic). */
const ErrorTrace = z.object({
  summary: z.string().default(""),
  localization: z.record(z.string(), z.number()).default({}),
  /** Per-key numbers (e.g. highWavenumberErrorFrac) + the radial `bands` spectrum array.
   *
   *  `null` is admitted at every depth, and it MEANS SOMETHING: the band-resolved report is emitted
   *  under two normalizations — `bands` (each band's share of the error's own energy) and
   *  `bandsRelative` / `bandsRelativePerField` (error energy over the TRUTH's own band energy) — and
   *  a band whose truth energy is at the round-off floor carries `null` rather than a ratio between
   *  two round-off numbers. Coercing that to 0 would restore exactly the "clean at high wavenumbers"
   *  reading the second normalization exists to prevent.
   *
   *  `BandPowerLaw` is LAST in the union on purpose: it is the only member that can match an
   *  object, and trying it after the record-of-arrays member keeps every pre-existing value
   *  resolving through exactly the branch it resolved through before. */
  spectral: z.record(z.string(), z.union([
    z.number(),
    z.null(),
    z.array(z.union([z.number(), z.null()])),
    z.record(z.string(), z.array(z.union([z.number(), z.null()]))),
    BandPowerLaw,
  ])).default({}),
  perField: z.record(z.string(), z.number()).default({}),
  /** Per-field mean drift (conservation proxy) and rollout blow-up factor. */
  conservation: z.record(z.string(), z.number()).default({}),
  stability: z.number().nullable().default(null),
  worstStep0Rmse: z.number().nullable().default(null),
});
export type ErrorTrace = z.infer<typeof ErrorTrace>;

/** Aggregate counts for the selected windows at one held-out rollout depth. */
const count = z.number().int().nonnegative();
const draw = z.object({
  policy: z.enum(["shared", "grouped", "files", "dedicated", "dedicated-train", "dedicated-train-grouped", "unknown"]),
  horizon: count,
});
export const TestFrameOverlap = z.discriminatedUnion("status", [
  draw.extend({ status: z.literal("unavailable") }),
  draw.extend({
    status: z.literal("available"), trainHorizon: count,
    testWindows: count, testWindowsInTrain: count,
    testTargets: count, uniqueTestTargets: count, testTargetsInTrain: count,
    testTargetsInTrainTargets: count, testTargetsInVal: count,
    valTargets: count.nullable(), valTargetsInTrain: count.nullable(),
  }),
]);
export type TestFrameOverlap = z.infer<typeof TestFrameOverlap>;

/**
 * The scalar verdict + error trace. The framework gates on `ran/finite/shapeOk`
 * (the minimal condition, never KB-mutable); richer fields are advisory.
 */
export const EvalResponse = z.object({
  ran: z.boolean(),
  shapeOk: z.boolean(),
  finite: z.boolean(),
  /** Whether declared static context was absent, passed through the five-argument contract, or
   *  intentionally omitted for a legacy four-argument candidate. */
  staticContextDelivery: z.enum(["absent", "passed", "legacy_omitted"]).default("absent"),
  /** train=feedback (shown to the agent), val=selection (gates admission),
   *  test=in-distribution report, ood=out-of-distribution generalization. */
  trainRmse: z.number().nullable().default(null),
  valRmse: z.number().nullable().default(null),
  testRmse: z.number().nullable().default(null),
  testFrameOverlap: TestFrameOverlap.optional(),
  oodRmse: z.number().nullable().default(null),
  /** Per-step rollout RMSE profiles (length = horizon) for the val/test/ood splits —
   *  rollout quality at each step (t+1 … T), not just the horizon-averaged scalar above.
   *  Advisory/logging only; the gate and selection still key on the scalar val metric. */
  trainPerStepRmse: z.array(z.number()).nullable().default(null),
  valPerStepRmse: z.array(z.number()).nullable().default(null),
  testPerStepRmse: z.array(z.number()).nullable().default(null),
  oodPerStepRmse: z.array(z.number()).nullable().default(null),
  /** Banded fRMSE (the_well `binned_spectral_mse` convention, LOG-ONLY, all datasets): per-step
   *  low/mid/high fRMSE profiles + the horizon-averaged triple, computed on the HELD-OUT test/ood
   *  (never the per-iteration val eval). Mean over the scored channels. The comparison table reads the
   *  per-step arrays at t+4/16/t+max; the scalars are the horizon average. Never gates or selects. */
  testFrmseLowPerStep: z.array(z.number()).nullable().default(null),
  testFrmseMidPerStep: z.array(z.number()).nullable().default(null),
  testFrmseHighPerStep: z.array(z.number()).nullable().default(null),
  testFrmseLow: z.number().nullable().default(null),
  testFrmseMid: z.number().nullable().default(null),
  testFrmseHigh: z.number().nullable().default(null),
  oodFrmseLowPerStep: z.array(z.number()).nullable().default(null),
  oodFrmseMidPerStep: z.array(z.number()).nullable().default(null),
  oodFrmseHighPerStep: z.array(z.number()).nullable().default(null),
  oodFrmseLow: z.number().nullable().default(null),
  oodFrmseMid: z.number().nullable().default(null),
  oodFrmseHigh: z.number().nullable().default(null),
  rolloutHorizon: z.number().int().nonnegative().default(0),
  /** Selection score (= valRmse for `rmse`; pointwise × (1 + Σ facet penalties) for
   *  `composite`) + the facet penalties it summed: stat (variance), spectral (high-k energy),
   *  dynamics (temporal evolution). Selection/replacement rank on objectiveScore. */
  objectiveScore: z.number().nullable().default(null),
  valVariancePenalty: z.number().nullable().default(null),
  valSpectralPenalty: z.number().nullable().default(null),
  /** The earlier spectral value (`mean |1 - E_pred/E_true|`, unnormalized and unclipped, so
   *  unbounded in the excess-energy direction). `valSpectralPenalty` is the bounded
   *  `1 - min(r, 1/r)` form; this one is retained ONLY so traces with either form remain
   *  comparable. Never a selection or gate input. */
  valSpectralPenaltyUnbounded: z.number().nullable().default(null),
  valDynamicsPenalty: z.number().nullable().default(null),
  trainTerminalRmse: z.number().nullable().default(null),
  trainVariancePenalty: z.number().nullable().default(null),
  trainSpectralPenalty: z.number().nullable().default(null),
  trainDynamicsPenalty: z.number().nullable().default(null),
  trainEnergyFraction: z.number().nullable().default(null),
  trainTerminalStateCorrelation: z.number().nullable().default(null),
  /** REPORTED-ONLY amplitude facet: predicted / true FLUCTUATION energy over the scored window.
   *  1 = matches the truth's amplitude, < 1 = under-energized (the blurred/damped failure `valRmse`
   *  does not expose), > 1 = over-energized. `Mean` is the mean over channels of the per-channel
   *  ratio (so one large channel cannot mask a collapsed small one), `Min` is the worst channel.
   *  Never folded into any scalar objective. */
  valEnergyFraction: z.number().nullable().default(null),
  /** Application metrics on the VALIDATION rollouts, measured parent-side by the dataset's metric
   *  hook (`py/autosim_eval/metric_hooks.py`), keyed by flat KB metric name in the order of the hook's
   *  display file. Absent for datasets that declare none. Reported to the agent; only the
   *  `application` objective reads the hook, through objectiveScore. Optional rather than
   *  defaulted, so a response of a run without an application is unchanged. */
  valForecastSkill: z.record(z.string(), z.number().nullable()).nullable().optional(),
  valEnergyFractionMin: z.number().nullable().default(null),
  valEnergyFractionPerField: z.array(z.number()).nullable().default(null),
  /** NAME-KEYED per-channel readouts (default on every run; no flag, no column). `scoredFieldNames`
   *  is the naming source itself — the scored-channel prefix `_slice_scored_fields` keeps — and each
   *  map below is that split's RMSE decomposed over exactly those channels, same reduction order as
   *  the pooled scalar with the channel axis held out instead of folded in.
   *
   *  REPORTED-ONLY, and structurally so: no gate input, no selection scalar, and no objective reads
   *  them (`selection/criterion.ts` keys on `valRmse`/`errorTrace`/tvr; `kb.selectionScore` keys on
   *  `objectiveScore ?? valRmse`; `kb/metricProjection.ts` projects by battery-descriptor name). They
   *  add information to the record surface and change no scored quantity — the pooled values beside
   *  them are bit-for-bit unmoved.
   *
   *  Keys are FIELD NAMES, never indices, and a map is emitted only when its length proves alignment
   *  with the scored channels; a suspect mapping is dropped rather than published (a channel number
   *  attached to the wrong channel name is worse than an absent one, and absence is self-announcing). */
  scoredFieldNames: z.array(z.string()).nullable().default(null),
  valRmsePerChannel: z.record(z.string(), z.number()).nullable().default(null),
  trainRmsePerChannel: z.record(z.string(), z.number()).nullable().default(null),
  testRmsePerChannel: z.record(z.string(), z.number()).nullable().default(null),
  oodRmsePerChannel: z.record(z.string(), z.number()).nullable().default(null),
  /** The amplitude facet per channel (pred/true fluctuation energy). Null when the producer compacted
   *  zero-energy channels out of the positional list, which breaks name alignment. */
  valEnergyFractionPerChannel: z.record(z.string(), z.number()).nullable().default(null),
  /** REPORTED-ONLY target-difficulty context, so `valRmse` on a decaying target is interpretable.
   *  `valTargetHomogenization` is a property of the GROUND TRUTH alone: its terminal spatial std over
   *  its initial one across the scored window (~1 = keeps structure; << 1 = flattens, so late-window
   *  error is scored against a near-trivial field). `valHomogenizedBaselineRmse` is the RMSE of
   *  predicting each truth frame's own spatial mean, scored on the same steps as `valRmse` — a
   *  no-structure control to read `valRmse` against. Neither gates or selects. */
  valTargetHomogenization: z.number().nullable().default(null),
  valHomogenizedBaselineRmse: z.number().nullable().default(null),
  /** Static CODE-genuineness of the candidate (genuine | persistence | replay |
   *  julia-decoupled | unknown-julia), a pure read of runCode computed framework-side (no rollout).
   *  `julia-decoupled` = a julia candidate that evolves state with NO spatial-neighbour coupling (the
   *  per-cell AR(2) recurrence the Python AST could not read); it maps to codeGenuine=0 so
   *  the dynamics gate rejects it, while `unknown-julia` stays UNSET (dp-only fallback).
   *  COMPLEMENTARY to the runtime `valDynamicsPenalty` (code-genuine ∧ runtime-moving). */
  codeGenuineness: z.string().nullable().default(null),
  /** Temporal-amplitude facet (tempVarRatio): predicted vs true TEMPORAL amplitude over the full
   *  rollout, per scored field. mean = mean over fields; min = min over fields (the frozen-sim
   *  signal). ~1 evolves like truth; < ~0.5 = frozen/under-dynamic; > ~2.5 = unstable. Closes the
   *  near-frozen hole (correlation + other facets pass a barely-moving sim; this bounds motion). */
  tempVarRatioMean: z.number().nullable().default(null),
  tempVarRatioMin: z.number().nullable().default(null),
  /** Domain-informed metrics — LOG-ONLY facets, never a selection objective. Computed parent-side on
   *  the channel-sliced selection rollout:
   *   - valMeanFieldControl: pre-registered NEGATIVE control — mean|time_mean(pred)−time_mean(truth)|;
   *     a mean-field emitter scores 0 exactly, so it grades ū, not the dynamics (never selected on).
   *   - valEkDist: relative-L2 radial E(k) spectral distance — translation-flattered [m], diagnostic,
   *   - valGradPdfW1: 1-D Wasserstein of gradient-magnitude marginals — diagnostic (catches
   *     over-smoothing); null + a LOUD `message` note if scipy's W1 is absent, never silent,
   *   - valJointW1: sliced-W1 on the JOINT (value,position) distribution — the one alignment-breaking
   *     member (stays > 0 under the window-translation cheat). */
  valMeanFieldControl: z.number().nullable().default(null),
  valEkDist: z.number().nullable().default(null),
  valGradPdfW1: z.number().nullable().default(null),
  valJointW1: z.number().nullable().default(null),
  /** Per-step (per-lead-time) arrays — the PRIMARY diagnostic (every cheat
   *  signature is temporal, so a horizon scalar hides the onset). The scalars above are a derived
   *  mean for ranking only. `valMeanFieldControl` has no per-step form (it time-averages by definition). */
  valEkDistPerStep: z.array(z.number()).nullable().default(null),
  valGradPdfW1PerStep: z.array(z.number()).nullable().default(null),
  valJointW1PerStep: z.array(z.number()).nullable().default(null),
  /** Per-IC OBSERVATION facets — per-IC amplitude (min/max amplitude ratio over
   *  ICs), correlation (worst-IC track_vs_replay) and spectral (noisiest-IC high-k deviation) reads,
   *  computed on the selection val eval (null only when the selection split did not score). No gate,
   *  selection, diagnose, admission, or prompt path reads these — they feed ONLY the metricValues
   *  projection. */
  tempVarRatioMinIcObs: z.number().nullable().default(null),
  tempVarRatioMaxIcObs: z.number().nullable().default(null),
  phaseTrackMinIcObs: z.number().nullable().default(null),
  spectralMaxIcObs: z.number().nullable().default(null),
  /** Object-leak: mean PREDICTED speed inside the solid-body mask over the rollout
   *  (no-slip truth ≈ 0). ABSOLUTE constraint (pred-only; >0 = dissolve/leak or the whole-frame-shift
   *  cheat). Native-cheap; static-mask datasets (cyl/foil) only — null on fsi / no-mask / shape-mismatch.
   *  LOG-ONLY (never selection/gate). */
  valObjectLeakFrac: z.number().nullable().default(null),
  /** Incompressibility residual: |∇·u| averaged over fluid + rollout (dimensionless).
   *  ≈0 = incompressible; grows = broken pressure projection / compressible drift. ABSOLUTE (pred-only),
   *  native-cheap, LOG-ONLY (never selection/gate). Null on non-2D-velocity / non-finite preds. */
  valDivergenceResidual: z.number().nullable().default(null),
  /** Pressure is gauge-invariant in incompressible flow. The aggregate RMSE therefore scores a named
   *  p/pressure channel only after subtracting independent per-frame spatial means from prediction
   *  and truth (over fluid cells; solid-mask cells excluded). These LOG-ONLY fields expose the raw
   *  discarded gauge drift, the centered pressure error, and adjacent-fluid-cell gradient error. */
  valPressureGaugeOffsetRms: z.number().nonnegative().nullable().default(null),
  valPressureCenteredRmse: z.number().nonnegative().nullable().default(null),
  valPressureGradientRelativeError: z.number().nonnegative().nullable().default(null),
  /** Dataset-declared STATIC ZERO-REGION exclusion (`ProblemSpec.exclude_static_zero_cells`). Cells
   *  whose truth is identically zero at every step of the scored window are not a physics target on
   *  the acoustic scattering sets (28.5-38.2 % of every frame is solid), and the `mask`-channel path
   *  cannot reach them — those datasets declare no mask. `valZeroRegionFrac` is the excluded
   *  fraction, `valZeroRegionLeakRms` the predicted RMS INSIDE the excluded region (so removing
   *  cells from the denominator cannot become a blind spot), `valZeroRegionSource` the provenance
   *  label. All null when the dataset does not declare the policy or the guard declined it (the
   *  reason is then in `message`). NOTE: this MOVES `valRmse` on the declaring datasets — a
   *  scorer-behavior boundary, so a comparison across it needs both sides re-scored. */
  valZeroRegionFrac: z.number().min(0).max(1).nullable().default(null),
  valZeroRegionLeakRms: z.number().nonnegative().nullable().default(null),
  valZeroRegionSource: z.string().nullable().default(null),
  /** Scored-IC DENOMINATOR — the val facet means (dp/var/rate/lift) are taken
   *  over the FINITE ICs only; non-finite (blown-up) ICs are silently dropped. `valNScoredIc` = finite
   *  ICs; `valNTotalIc` = all ICs. A reader weights every dp read by this (a mean over 2 survivors
   *  must not read like a mean over 16). Read by no gate. `kb.bestSimulation` and the solved stop read
   *  `valNScoredIc < valNTotalIc` from the stored metrics as "the rollout went non-finite" (the
   *  response's `finite: false`, `selection/finiteRollout.ts`). */
  valNScoredIc: z.number().int().nonnegative().nullable().default(null),
  valNTotalIc: z.number().int().nonnegative().nullable().default(null),
  /** rmse@T long-horizon terminal metric: RMSE at the final emitted step (per-probe
   *  full-length rollout) + realism facets over the terminal window. Divergence is
   *  output-clamped so a blow-up saturates to a bounded-large value, not inf/overflow. */
  terminalRmse: z.number().nullable().default(null),
  testTerminalRmse: z.number().nullable().default(null),
  oodTerminalRmse: z.number().nullable().default(null),
  terminalVariancePenalty: z.number().nullable().default(null),
  terminalSpectralPenalty: z.number().nullable().default(null),
  terminalDynamicsPenalty: z.number().nullable().default(null),
  /** COLLAPSE facets — the two readings that separate "reproduces the physics" from "preserves the
   *  amplitude spectrum and scrambles the phase", which no pointwise or amplitude facet can do.
   *
   *  `terminalStateCorrelation*`: per-channel Pearson correlation of predicted vs true frames over
   *  SPATIAL cells across the terminal window, meaned over frames and ICs. Amplitude-invariant, so
   *  it catches the phase-scrambling propagator whose `valVariancePenalty` reads healthy.
   *
   *  `valStructuralAmplification*`: the prediction's own `std(last)/std(first)` divided by the
   *  truth's, per channel over the whole rollout. `...RatioPredPerField` / `...RatioTruthPerField`
   *  carry the two raw ratios so a reader sees "pred 0.913 vs truth 19.19", not only the quotient.
   *
   *  Read them TOGETHER: a prediction frozen at a self-similar first frame scores correlation 1.0
   *  and amplification 0.25. `Min` is the worst channel — a per-channel collapse is exactly what the
   *  mean conceals. Neither is ever folded into a scalar objective. */
  terminalStateCorrelation: z.number().nullable().default(null),
  terminalStateCorrelationMin: z.number().nullable().default(null),
  terminalStateCorrelationPerField: z.array(z.number()).nullable().default(null),
  /** The SAME state correlation kept RESOLVED ALONG THE ROLLOUT — entry `j` is step `j+1`, meaned
   *  over channels and ICs; an element is null at a step no IC could measure (a frame flat on either
   *  side has no defined correlation, and scoring it 0 would read as decorrelation). Predict with
   *  `valPerStepRmse`: that curve is amplitude-sensitive and phase-blind, this one is the reverse, so
   *  together they say whether error growth is a loss of TRACKING or a loss of AMPLITUDE — the
   *  distinction the horizon-pooled `valRmse` structurally cannot carry, since in the decorrelated
   *  tail an amplitude-matched rollout scores sqrt(2)·sigma and a damped one 1.0·sigma. Log-only. */
  valPerStepStateCorrelation: z.array(z.number().nullable()).nullable().default(null),
  valStructuralAmplification: z.number().nullable().default(null),
  valStructuralAmplificationMin: z.number().nullable().default(null),
  valStructuralAmplificationPerField: z.array(z.number()).nullable().default(null),
  valStructuralRatioPredPerField: z.array(z.number()).nullable().default(null),
  valStructuralRatioTruthPerField: z.array(z.number()).nullable().default(null),
  /** Channel means of the two raw structural ratios, so a scalar-only consumer (the KB metric blob,
   *  the prompt line) can still report "pred 0.913 vs truth 19.19" and not only the quotient. */
  valStructuralRatioPred: z.number().nullable().default(null),
  valStructuralRatioTruth: z.number().nullable().default(null),
  /** DATASET-DECLARED constraint identities (bars B5/B6). Where a dataset's channels satisfy exact
   *  algebraic and elliptic identities (`ProblemSpec.constraint_identities`), these report the
   *  per-identity RELATIVE residual of the emitted state, the SAME residual on the truth (the floor —
   *  the truth is not exactly on the manifold either: float32 storage, and a real closure error on
   *  the elliptic slaving), and the worst pred/floor ratio. On an 11-channel tensor dataset two best versions
   *  enforce the algebra exactly and break the Stokes slaving by 5-6x the floor, which no pointwise
   *  metric saw. Not gameable by projection (a frozen-D control beats persistence by 1.7 %). Null
   *  unless the dataset declares a set. LOG-ONLY — never a gate or selection input. */
  valConstraintResiduals: z.record(z.string(), z.number()).nullable().default(null),
  valConstraintResidualsTruth: z.record(z.string(), z.number()).nullable().default(null),
  valConstraintResidualMaxRatio: z.number().nullable().default(null),
  /** Cap-and-count stability axis: fraction of test trajectories that hit the divergence
   *  clamp; + climatology std for cross-probe normalization of the raw terminal RMSE. */
  terminalDivergedFrac: z.number().nullable().default(null),
  terminalSigmaClim: z.number().nullable().default(null),
  errorTrace: ErrorTrace.default({}),
  /** Findings the simulation's fit() returned about the data (discovery channel). */
  findings: z.string().default(""),
  /** `findings` hit the runaway cap and was middle-elided. Lets a consumer tell "fit() reported
   *  nothing" from "fit() reported and we dropped it" — a dropped value reads exactly like an absent
   *  one, and an audit of fitted constants reads them out of `findings`. The elision also
   *  announces itself INSIDE the string, so a reader of `calibrations.findings` alone still sees it. */
  findingsTruncated: z.boolean().default(false),
  /** THE FIT LIFECYCLE. Four booleans that make the silent skip impossible.
   *
   *  `fitRequested` = the request's `fit`. `fitDefined` = the child found a callable `fit`.
   *  `fitStaged` = `train_fit.npz` was present in the child's scratch (the exact file the hook is
   *  gated on). `fitExecuted` = the child actually called it. `fitContractViolation` is set — and
   *  logged — exactly when `fitDefined && !fitStaged`: the candidate wrote a calibration hook and
   *  was then scored on its UNFITTED FALLBACK, a different program.
   *
   *  Why they exist: without them the only witness to "fit never ran" is the INCIDENTAL non-null
   *  `trainRmse`, so a run where fit executed and one where it was starved by a language-blind
   *  detector are indistinguishable on disk. These four are the direct reading. LOG-ONLY — never a gate or selection input. */
  fitRequested: z.boolean().default(false),
  fitDefined: z.boolean().default(false),
  fitStaged: z.boolean().default(false),
  fitExecuted: z.boolean().default(false),
  fitContractViolation: z.string().nullable().default(null),
  /** THE FIT EFFECT, beside the lifecycle above. The four booleans all answer *did the hook run*;
   *  these fields answer *did it do anything*, so `fitExecuted: true` is not read as "this candidate
   *  was fitted". A headline candidate whose `fit` provably cannot move `rollout` is
   *  contract-conformant (a candidate whose rollout already encodes the dynamics has nothing left
   *  to calibrate), and a tool that re-executes a candidate has to know the difference.
   *
   *  `fitReturn` — the hook's own return string, ALREADY computed and already clipped for the KB's
   *  discovery channel. This is the same bytes on the eval record, where the lifecycle booleans are,
   *  so it reaches the trace and `metrics.json`.
   *
   *  `fitMutatedState` — TRI-STATE and it must stay tri-state. `true` = the hook changed
   *  module-level state; `false` = it provably did not, which is SOUND because the child stringifies
   *  the return value into findings and discards it, making module state the only channel from `fit`
   *  to `rollout`; `null` = not established (a binding the witness could not digest by value).
   *  Never fold `null` to `false`: a false "inert" would license re-executing a candidate unfitted
   *  and reporting a differently-calibrated program under the run's label. The digests are the
   *  before/after state hashes the verdict was derived from, kept so it is auditable rather than
   *  trusted. LOG-ONLY — never a gate or selection input, exactly like the lifecycle. */
  fitReturn: z.string().default(""),
  fitMutatedState: z.boolean().nullable().default(null),
  fitStateDigestBefore: z.string().nullable().default(null),
  fitStateDigestAfter: z.string().nullable().default(null),
  /** A failure of the sandboxed metric worker itself (py/autosim_eval/metric_sandbox.py): it could not
   *  start, enter its scratch directory, finish in time or answer. `metrics` are the problem or goal
   *  metrics it left without a value; `primaryAffected` when the objective is computed from one of
   *  them. Absent when the worker answered (a metric that is undefined for a program is not a
   *  failure). The loop stops at start-up and rejects on it instead of ranking a sentinel. */
  metricWorkerFailure: z.object({
    error: z.string(),
    metrics: z.array(z.string()),
    failures: z.number().int().optional(),
    primaryAffected: z.boolean(),
  }).nullable().optional(),
  /** THE FITTED VALUES. `fitParameters` is the candidate's `parameters()` result as bounded JSON
   *  (py/autosim_eval/fit_parameters.py), called by the child AFTER every scored rollout, so it cannot
   *  change a score. `fitParametersStatus.stateMatchesFit` is tri-state like `fitMutatedState`: true
   *  when module state at the call equals the state right after `fit`, so the values describe the
   *  fit behind the scored rollout. `fitIdentity` names that fit: seed, window count, per-window
   *  scalars and the SHA256 of the exact training arrays, computed by the trusted parent.
   *  LOG-ONLY — never a gate or selection input. */
  fitParameters: z.unknown().nullable().default(null),
  fitParametersStatus: z.object({
    defined: z.boolean(),
    called: z.boolean(),
    afterFit: z.boolean(),
    stateMatchesFit: z.boolean().nullable(),
    bytes: z.number().int(),
    truncated: z.boolean(),
    error: z.string().nullable(),
  }).nullable().default(null),
  fitIdentity: z.object({
    seed: z.number().int(),
    seedSource: z.string(),
    nWindows: z.number().int(),
    fitHorizon: z.number().int(),
    scalarNames: z.array(z.string()),
    windowScalars: z.array(z.array(z.number())),
    windowScalarsTruncated: z.boolean(),
    trainSha256: z.string(),
  }).nullable().default(null),
  /** The protocol the evaluation ran under (`predict` responses set it; absent = rollout). */
  protocol: z.enum(["rollout", "predict"]).optional(),
  /** Checks of the rollout protocol that did not apply to this evaluation (recorded, never failed). */
  notApplicable: z.array(z.string()).optional(),
  /** `predict`: the number of examples scored per split. */
  predictExamples: z.record(z.string(), z.number().int()).optional(),
  /** `predict`: scale-free RMSE of a split, the mean over outputs of (output RMSE / standard deviation
   *  of that output's training targets). Readable across outputs of different units; reported only. */
  valNormalizedRmse: z.number().nullable().optional(),
  /** `predict` refit mode: one entry per refit split (fitted parameters, findings, RMSE, metrics). */
  refits: z.record(z.string(), z.object({
    examples: z.number().int(),
    targetsSha256: z.string(),
    ran: z.boolean(), shapeOk: z.boolean(), finite: z.boolean(), fitExecuted: z.boolean(),
    trainRmse: z.number().nullable(), valRmse: z.number().nullable(),
    valNormalizedRmse: z.number().nullable().optional(),
    metrics: z.record(z.string(), z.number().nullable()).default({}),
    parameters: z.unknown().nullable().optional(),
    parametersStatus: z.unknown().nullable().optional(),
    findings: z.string().default(""),
    message: z.string().default(""),
    /** Cross-period scoring: the same fit scored on further held-out splits (`refitScoring`). */
    heldOut: z.record(z.string(), z.object({
      examples: z.number().int(),
      finite: z.boolean(),
      rmse: z.number().nullable(),
      normalizedRmse: z.number().nullable().optional(),
      rmsePerOutput: z.record(z.string(), z.number().nullable()).nullable().optional(),
      metrics: z.record(z.string(), z.number().nullable()).default({}),
    })).default({}),
  })).optional(),
  /** `predict` refit mode: the metric hook's `refit_metrics(refits, profile)` values. */
  refitMetrics: z.record(z.string(), z.number().nullable()).optional(),
  trainNormalizedRmse: z.number().nullable().optional(),
  testNormalizedRmse: z.number().nullable().optional(),
  message: z.string().default(""),
});
export type EvalResponse = z.infer<typeof EvalResponse>;
