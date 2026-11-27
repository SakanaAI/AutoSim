// HORIZON-RESOLVED READING of one attempt: the per-step error curve, the per-step state correlation
// beside it, and the three scalars that summarise their SHAPE (step-1 error, the step at which the
// curve reaches the trivial control, and the fitted power-law growth exponent).
//
// Why this module exists. The search outcome an agent could read was the horizon-POOLED `valRmse`,
// and pooling destroys exactly the information the candidates differ by. Two measured consequences on
// an 11-channel tensor dataset:
//
//   · pooled = A·mean_s(s^p) — with p ≈ 0.8 over 32 steps, mean(s^0.8) = 9.14, so a step-1 error 1.09×
//     the derivation floor lands at a pooled number 9× larger. The pooled scalar is a statement about
//     the TAIL, and the tail is decorrelated.
//   · in that decorrelated tail `rmse_s/sigma_t = sqrt(1 + a^2 - 2·a·r)`, so at r → 0 an
//     amplitude-matched rollout (a ≈ 1) scores 1.41·sigma_t while a fully damped one scores 1.00. The
//     lowest pooled score can therefore belong to a physics-free shrinkage
//     regression, and a working nematic solver ranks BELOW it. The metric pays for dying.
//
// Neither fact is visible in the pooled number, and both are visible in the curve. So the curve — and
// the shape scalars derived from it — are EXPOSED: to the agent as reference context, and to the
// trace/KB as recorded fields.
//
// STANDING RULE, load-bearing: this is information exposure, NOT an objective. Nothing here is read
// by the gate, the minimal condition, `objectiveScore`, parent selection, or replacement. Adding a
// second scalar to optimise would recreate the problem it documents.

/** A finite, positive reading of the curve at one step; `null` where the scorer could not measure. */
type Curve = readonly (number | null)[] | null | undefined;

interface ErrorGrowthFit {
  /** log-log slope of `rmse_s = A·s^p`. p≈0.5 is incoherent random-walk accumulation, p≈1 fully
   *  coherent accumulation of a per-step bias; the measured 0.75-0.89 on tensor_ds is the
   *  signature of local truncation/splitting error compounding — a NUMERICS reading, not chaos. */
  exponent: number;
  /** Coefficient of determination of that log-log fit. Reported so a bad fit is discardable. */
  r2: number;
  /** How many leading steps the fit used (saturated steps are excluded — see `computeHorizonProfile`). */
  steps: number;
}

export interface HorizonProfile {
  /** Rollout steps the curve covers (= its length). */
  horizon: number;
  /** Per-step RMSE, step 1 … `horizon`. Nulls preserved so index j is always step j+1. */
  rmse: (number | null)[];
  /** Per-step state correlation on the same steps, when the scorer produced it. */
  correlation: (number | null)[] | null;
  /** Error at the FIRST step — one-step accuracy, the part pooling multiplies by mean(s^p). */
  firstStepRmse: number | null;
  /** Error at the LAST step. */
  lastStepRmse: number | null;
  /** The trivial-control level the curve is read against (the homogenizer's own per-step value where
   *  available, else its horizon-pooled RMSE). Null when no control was evaluated. */
  referenceRmse: number | null;
  /** The reference curve itself, when the control supplied one (same indexing as `rmse`). */
  referenceCurve: (number | null)[] | null;
  /** FIRST step (1-based) whose per-step error reaches the control level — the point past which the
   *  rollout carries no more information than a spatial mean. Null = never reaches it within the
   *  horizon (the whole curve beats the control), or no control. */
  crossoverStep: number | null;
  /** FIRST step (1-based) whose state correlation drops to/below zero — the predictable horizon.
   *  Null = still correlated at the last step, or no correlation curve. */
  decorrelationStep: number | null;
  /** Power-law fit over the pre-saturation steps; null when fewer than 3 usable points. */
  growth: ErrorGrowthFit | null;
}

const usable = (v: number | null | undefined): v is number =>
  typeof v === "number" && Number.isFinite(v) && v > 0;

/** Least-squares slope + R² of `log y` on `log x`. Both arrays are same-length and all-positive. */
function logLogFit(xs: number[], ys: number[]): { slope: number; r2: number } | null {
  const n = xs.length;
  if (n < 3) return null;
  const lx = xs.map(Math.log);
  const ly = ys.map(Math.log);
  const mx = lx.reduce((a, b) => a + b, 0) / n;
  const my = ly.reduce((a, b) => a + b, 0) / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = lx[i]! - mx, dy = ly[i]! - my;
    sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
  }
  if (sxx <= 0) return null;
  const slope = sxy / sxx;
  // syy === 0 ⇒ a perfectly flat curve: the fit is exact (slope 0), so R² is 1 by construction
  // rather than 0/0. A flat curve is the frozen/saturated case and must not read as "bad fit".
  const r2 = syy > 0 ? (sxy * sxy) / (sxx * syy) : 1;
  return { slope, r2 };
}

interface HorizonProfileInput {
  perStepRmse: Curve;
  perStepCorrelation?: Curve;
  /** The homogenizer control's per-step curve, when it was evaluated at the same horizon. */
  referenceCurve?: Curve;
  /** Fallback reference level (the control's horizon-pooled RMSE) when no curve is available. */
  referenceRmse?: number | null;
}

/**
 * Build the horizon reading. Returns null when there is no usable curve — an absent profile must
 * never be represented by a zero-filled one.
 *
 * The growth fit deliberately excludes SATURATED steps: once the error reaches the control level the
 * curve flattens against the climatological ceiling, and including that plateau biases `p` down
 * toward 0 for exactly the candidates that saturate earliest. Steps used = those strictly before
 * `crossoverStep` (all of them when the curve never crosses).
 */
export function computeHorizonProfile(input: HorizonProfileInput): HorizonProfile | null {
  const rmse = (input.perStepRmse ?? []).map((v) => (typeof v === "number" && Number.isFinite(v) ? v : null));
  if (rmse.length === 0 || !rmse.some(usable)) return null;
  const correlationRaw = input.perStepCorrelation ?? null;
  const correlation = correlationRaw
    ? correlationRaw.map((v) => (typeof v === "number" && Number.isFinite(v) ? v : null))
    : null;
  const referenceCurveRaw = input.referenceCurve ?? null;
  const referenceCurve = referenceCurveRaw
    ? referenceCurveRaw.map((v) => (typeof v === "number" && Number.isFinite(v) ? v : null))
    : null;

  const refAt = (step0: number): number | null => {
    const fromCurve = referenceCurve?.[step0];
    if (usable(fromCurve)) return fromCurve;
    return usable(input.referenceRmse) ? input.referenceRmse : null;
  };

  let crossoverStep: number | null = null;
  for (let j = 0; j < rmse.length; j++) {
    const v = rmse[j], ref = refAt(j);
    if (!usable(v) || ref === null) continue;
    if (v >= ref) { crossoverStep = j + 1; break; }
  }

  let decorrelationStep: number | null = null;
  if (correlation) {
    for (let j = 0; j < correlation.length; j++) {
      const c = correlation[j];
      if (typeof c !== "number") continue;
      if (c <= 0) { decorrelationStep = j + 1; break; }
    }
  }

  const fitLimit = crossoverStep === null ? rmse.length : crossoverStep - 1;
  const xs: number[] = [], ys: number[] = [];
  for (let j = 0; j < Math.min(fitLimit, rmse.length); j++) {
    const v = rmse[j];
    if (usable(v)) { xs.push(j + 1); ys.push(v); }
  }
  const fit = logLogFit(xs, ys);

  const firstUsable = rmse.find(usable) ?? null;
  const lastIdx = (() => {
    for (let j = rmse.length - 1; j >= 0; j--) if (usable(rmse[j])) return j;
    return -1;
  })();

  return {
    horizon: rmse.length,
    rmse,
    correlation,
    firstStepRmse: usable(rmse[0]) ? rmse[0] : firstUsable,
    lastStepRmse: lastIdx >= 0 ? rmse[lastIdx]! : null,
    referenceRmse: refAt(0),
    referenceCurve,
    crossoverStep,
    decorrelationStep,
    growth: fit ? { exponent: fit.slope, r2: fit.r2, steps: xs.length } : null,
  };
}

// ── the same fit, on the OTHER axis ─────────────────────────────────────────────────────────────
//
// `logLogFit` above is aimed at TIME: how the error grows step by step. It is populated on
// essentially every scored attempt, it is rendered with a how-to-read gloss, and agents demonstrably
// read it and reasoned about it.
//
// Nothing analogous existed for WAVENUMBER, and that is the axis a scale-dependent model error lives
// on. Over 12 runs of one dataset, six diagnosed a real scale-dependent dispersion mismatch
// and attributed it to their own discretization, prescribing an integer-order (biharmonic) repair —
// a correct instinct pointed at the wrong repair, and nothing in the feedback could distinguish "my
// Laplacian is discretized badly" from "the world's Laplacian is not the order I assumed", because
// no surface reported how error scaled WITH |k|.
//
// So: the same fitter, the same R², the same gloss, on `errorTrace.spectral`'s band arrays. Zero new
// eval compute — the bands are already measured. EXPOSURE ONLY, on the identical standing rule as
// the horizon block: nothing here is read by the gate, the minimal condition, `objectiveScore`,
// parent selection or replacement.

export interface BandProfile {
  /** Log-log slope of `relative band error ∝ |k|^p`. Positive = the candidate is progressively
   *  wronger at smaller scales, RELATIVE to what the truth actually holds there. */
  exponent: number;
  r2: number;
  /** Bands the fit used — those with a measurable relative reading (the truth's band energy above
   *  the round-off floor). Bands the truth does not occupy are excluded, not zero-filled. */
  bands: number;
  /** Band-centre wavenumbers used, in units of the axis Nyquist. */
  kRange: [number, number];
}

/** Fit the relative band error against `|k|`, from the arrays `errorTrace.spectral` already carries.
 *
 *  Deliberately the RELATIVE array and not the absolute one. The absolute per-band share of the
 *  error's own energy falls off with the energy spectrum whatever the candidate does, so its
 *  wavenumber slope mostly measures the DATA; the relative reading is normalized by the truth's own
 *  band energy, so its slope measures the CANDIDATE. Returns null when fewer than three bands carry
 *  a measurable relative reading — an unfittable curve must not be represented by a fitted one. */
export function computeBandProfile(spectral: unknown): BandProfile | null {
  const block = (spectral ?? {}) as {
    bandsRelative?: unknown;
    bandEdgesNyquist?: unknown;
    bandPowerLaw?: unknown;
  };
  const relative = Array.isArray(block.bandsRelative) ? block.bandsRelative : null;
  const edges = Array.isArray(block.bandEdgesNyquist) ? block.bandEdgesNyquist : null;
  if (!relative || !edges || edges.length !== relative.length + 1) return null;
  // The scorer emits this fit itself, on the same bands and the same convention. Prefer it: two
  // implementations of one quantity are two implementations that can drift, and the emitted one is
  // what the agent already read in `errorTrace.summary`. The local fit below stays as the
  // COMPATIBILITY path for a payload written before the scorer carried it.
  const emitted = block.bandPowerLaw as
    { exponent?: unknown; r2?: unknown; bands?: unknown } | null | undefined;
  if (emitted && typeof emitted.exponent === "number" && typeof emitted.r2 === "number") {
    const first = edges[0], last = edges[edges.length - 1];
    return {
      exponent: emitted.exponent,
      r2: emitted.r2,
      bands: typeof emitted.bands === "number" ? emitted.bands : relative.length,
      kRange: [
        typeof first === "number" ? first + 0.5 / relative.length : 0,
        typeof last === "number" ? last - 0.5 / relative.length : 1,
      ],
    };
  }
  const xs: number[] = [], ys: number[] = [];
  for (let b = 0; b < relative.length; b++) {
    const v = relative[b];
    const lo = edges[b], hi = edges[b + 1];
    if (typeof v !== "number" || !Number.isFinite(v) || v <= 0) continue;
    if (typeof lo !== "number" || typeof hi !== "number") continue;
    const centre = 0.5 * (lo + hi);
    if (centre <= 0) continue;
    xs.push(centre);
    ys.push(v);
  }
  const fit = logLogFit(xs, ys);
  if (!fit) return null;
  return { exponent: fit.slope, r2: fit.r2, bands: xs.length, kRange: [xs[0]!, xs[xs.length - 1]!] };
}

/** Persisted scalars, named to sit beside `valErrorGrowth*` so the two axes read as one family. */
export function bandProfileMetrics(p: BandProfile | null): Record<string, number> {
  if (!p) return {};
  return {
    valErrorBandExponent: p.exponent,
    valErrorBandR2: p.r2,
    valErrorBandFitBands: p.bands,
  };
}

/** The agent-facing line, for the same block the time-axis exponent is rendered in. */
function bandProfileLine(p: BandProfile | null): string {
  if (!p) return "";
  return (
    `error vs WAVENUMBER: relative band error grows as |k|^${p.exponent.toFixed(2)} ` +
    `(R²=${p.r2.toFixed(3)}, ${p.bands} bands, |k| ${p.kRange[0].toFixed(2)}–${p.kRange[1].toFixed(2)} ` +
    "× Nyquist). This is error measured against the TRUTH's own energy in each band, so it is not " +
    "the same statement as the band shares: a candidate can hold ~0% of its error at high |k| and " +
    "still be wrong there by as much as the truth holds. A positive exponent says the disagreement " +
    "concentrates at small scales — which a discretization error and a wrong continuum operator both " +
    "produce, and which they produce with different |k| signatures."
  );
}

/** The scalars worth persisting as first-class numeric fields (trace + KB metric blob). Keys are
 *  stable and prefixed `val…` like every other selection-split facet. Absent keys mean "not
 *  measurable", never 0. */
export function horizonProfileMetrics(p: HorizonProfile | null): Record<string, number> {
  const out: Record<string, number> = {};
  if (!p) return out;
  if (p.firstStepRmse !== null) out.valFirstStepRmse = p.firstStepRmse;
  if (p.lastStepRmse !== null) out.valLastStepRmse = p.lastStepRmse;
  if (p.crossoverStep !== null) out.valControlCrossoverStep = p.crossoverStep;
  if (p.decorrelationStep !== null) out.valDecorrelationStep = p.decorrelationStep;
  if (p.growth) {
    out.valErrorGrowthExponent = p.growth.exponent;
    out.valErrorGrowthR2 = p.growth.r2;
    out.valErrorGrowthFitSteps = p.growth.steps;
  }
  return out;
}

/** Rows shown in full before the table is subsampled. 32 is the standing selection horizon, so the
 *  common case prints every step. */
const FULL_TABLE_LIMIT = 40;

const fmt = (v: number | null | undefined, digits = 4): string =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "—";

/** Step indices (1-based) to print: every step up to `FULL_TABLE_LIMIT`, else a geometric ladder
 *  (1,2,4,8,…) plus the final step, so a long horizon stays readable without hiding the endpoints. */
export function tableSteps(horizon: number): number[] {
  if (horizon <= FULL_TABLE_LIMIT) return Array.from({ length: horizon }, (_, i) => i + 1);
  const steps = new Set<number>([1, horizon]);
  for (let s = 2; s < horizon; s *= 2) steps.add(s);
  for (let s = Math.ceil(horizon / 8); s < horizon; s += Math.ceil(horizon / 8)) steps.add(s);
  return [...steps].sort((a, b) => a - b);
}

/** The agent-facing block. Reference points only — no target, no objective, and the text says so.
 *
 *  `opts.band` renders the wavenumber-axis reading inside this same block, deliberately: the two
 *  exponents are readings of ONE attempt on two axes, and putting them in separate blocks is how the
 *  time axis came to be the only one anybody read. It rides this block's presence, so an attempt with
 *  no per-step curve shows neither. */
export function horizonProfileLines(
  p: HorizonProfile | null,
  opts: { simulationId?: string; band?: BandProfile | null } = {},
): string[] {
  if (!p) return [];
  const who = opts.simulationId ? ` (${opts.simulationId})` : "";
  const lines = [`## Error growth over the rollout horizon — your last scored attempt${who}`];
  lines.push(
    "The selection RMSE you see elsewhere is this curve AVERAGED over all " + p.horizon + " steps, and " +
    "that average is dominated by the tail. Read the curve instead: it says WHERE the rollout stops " +
    "being predictive, which the single number cannot.",
  );
  const header = p.correlation
    ? "step │ val RMSE │ ×control │ state corr"
    : "step │ val RMSE │ ×control";
  lines.push("```");
  lines.push(header);
  for (const s of tableSteps(p.horizon)) {
    const v = p.rmse[s - 1] ?? null;
    const ref = (p.referenceCurve?.[s - 1] ?? p.referenceRmse) ?? null;
    const ratio = usable(v) && usable(ref) ? v / ref : null;
    const corr = p.correlation ? p.correlation[s - 1] ?? null : null;
    const row = `${String(s).padStart(4)} │ ${fmt(v).padStart(8)} │ ${fmt(ratio, 3).padStart(8)}`;
    lines.push(p.correlation ? `${row} │ ${fmt(corr, 3).padStart(10)}` : row);
  }
  lines.push("```");
  const reads: string[] = [];
  if (p.firstStepRmse !== null) reads.push(`one-step error=${p.firstStepRmse}`);
  if (p.lastStepRmse !== null) reads.push(`final-step error=${p.lastStepRmse}`);
  if (p.crossoverStep !== null) {
    reads.push(`the curve reaches the spatial-mean control at step ${p.crossoverStep}`);
  } else if (p.referenceRmse !== null) {
    reads.push("the curve stays below the spatial-mean control for the whole horizon");
  }
  if (p.decorrelationStep !== null) {
    reads.push(`state correlation reaches 0 at step ${p.decorrelationStep} (the predictable horizon)`);
  } else if (p.correlation) {
    reads.push("state correlation is still positive at the final step");
  }
  if (p.growth) {
    reads.push(
      `error grows as step^${p.growth.exponent.toFixed(2)} (R²=${p.growth.r2.toFixed(3)}, ` +
      `${p.growth.steps} pre-saturation steps)`,
    );
  }
  if (reads.length) lines.push(`readings — ${reads.join("; ")}`);
  const band = bandProfileLine(opts.band ?? null);
  if (band) lines.push(band);
  lines.push(
    "How to read the exponent: a power law (not an exponential) means the error is ACCUMULATED " +
    "truncation/splitting error, which scheme order, operator splitting and substepping attack; " +
    "p≈0.5 is incoherent random-walk accumulation and p≈1 is a coherent per-step bias. A curve that " +
    "is already near the control at step 1 is a model-form problem instead. Note also that once " +
    "correlation reaches 0 the error metric FAVOURS a damped prediction over a live one, so a lower " +
    "average there is not evidence of better physics.",
  );
  lines.push(
    "These are reference points, not a target: nothing here is scored, gated, or optimised, and " +
    "flattening the curve by damping the prediction is not progress.",
  );
  lines.push("");
  return lines;
}

/** One-line summary for the durable records the next iterations read (analysis diagnostics, the
 *  dataset dead-end note). Empty when nothing is measurable. */
export function horizonProfileNote(p: HorizonProfile | null): string {
  if (!p) return "";
  const bits: string[] = [];
  if (p.firstStepRmse !== null) bits.push(`step1=${p.firstStepRmse}`);
  if (p.lastStepRmse !== null) bits.push(`step${p.horizon}=${p.lastStepRmse}`);
  if (p.crossoverStep !== null) bits.push(`reaches the spatial-mean control at step ${p.crossoverStep}`);
  if (p.decorrelationStep !== null) bits.push(`decorrelates at step ${p.decorrelationStep}`);
  if (p.growth) bits.push(`growth step^${p.growth.exponent.toFixed(2)} (R²=${p.growth.r2.toFixed(3)})`);
  return bits.length ? `horizon profile: ${bits.join(", ")}` : "";
}
