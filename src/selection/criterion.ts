// The minimal condition: the framework's only hard gate. Pure function of the eval verdict; never
// KB-mutable. A candidate is admitted when it satisfies the tier `execution` (MC-0: it runs and
// returns the right shape). The tier a candidate satisfies is recorded on its simulation:
// `mc1_finite` (rendered `finite_in_band`) is finite AND temporal amplitude inside the band; the
// tier `error` (rendered `error_bounded`) is reached by a finite, in-band candidate whose val RMSE,
// stability ratio and conservation drift stay below fixed sanity bounds, so finite-but-diverged
// simulations are labelled.
//
// Every tier above `execution` requires the SELECTION-horizon amplitude band (`AMP_BAND`), because an
// out-of-band candidate returns `execution` before any RMSE bound is read.

import type { McTier } from "../protocol/records.js";
import type { EvalResponse } from "../protocol/evalProtocol.js";

/** The sanity bounds of the recorded `error` tier: val RMSE, diagnostic stability ratio, and the
 *  absolute per-field mean drift of every conservation diagnostic. */
const ERROR_LIMIT = 1e5;
const STABILITY_LIMIT = 1e3;
const DRIFT_LIMIT = 1e5;
const ORDER: McTier[] = ["none", "execution", "mc1_finite", "error"];
const rank = (t: McTier): number => ORDER.indexOf(t);

/** The tier a candidate must satisfy to enter the KB. */
export const ADMISSION_TIER: McTier = "execution";

/** Human-facing tier names. `error` is the ERROR-BOUNDED tier (`valRmse <= 1e5`), a pass two
 *  rungs above `execution`. Rendered raw it gives `admitted (error)`, which reads as a failure. The
 *  stored value is unchanged; only the prose moves.
 *
 *  `mc1_finite` has the same problem: the name says "finite" and reads as "finite is sufficient",
 *  but the tier is a conjunction (a finite rollout AND a temporal amplitude inside the
 *  selection-horizon `tempVarRatioMin` band). `finite_in_band` names the conjunction. The stored
 *  value stays `mc1_finite` in KB `mcTier` and every written bundle. */
const TIER_LABEL: Record<McTier, string> = {
  none: "none",
  execution: "execution",
  mc1_finite: "finite_in_band",
  error: "error_bounded",
};
export const tierLabel = (t: McTier): string => TIER_LABEL[t] ?? t;

/** The SELECTION-horizon amplitude band. Its input is `ev.tempVarRatioMin`: per scored field, the
 *  predicted/true temporal-std ratio sample-MEANED over ICs, then MINned over fields
 *  (`py/autosim_eval/seed/rollout_rmse.py:_temporal_var_ratio`). Below `lo` a scored field is
 *  frozen, above `hi` it is unstable. */
export const AMP_BAND = { lo: 0.5, hi: 2.5 } as const;

export interface McResult {
  /** Whether the candidate clears the gate and enters the KB. */
  admit: boolean;
  /** The highest tier the candidate actually satisfies (recorded on the simulation). */
  tier: McTier;
}

/** Highest tier a verdict satisfies. */
export function satisfiedTier(ev: EvalResponse): McTier {
  const ranShape = ev.ran && ev.shapeOk;
  if (!ranShape) return "none";
  if (!ev.finite) return "execution";
  if (ev.tempVarRatioMin !== null) {
    if (ev.tempVarRatioMin < AMP_BAND.lo || ev.tempVarRatioMin > AMP_BAND.hi) {
      return "execution";
    }
  }
  const stability = ev.errorTrace.stability;
  const stabilityOk = stability === null || (Number.isFinite(stability) && stability <= STABILITY_LIMIT);
  const conservationVals = Object.values(ev.errorTrace.conservation ?? {});
  const driftOk = conservationVals.every((v) => Number.isFinite(v) && Math.abs(v) <= DRIFT_LIMIT);
  const physicsOk = stabilityOk && driftOk;
  if (physicsOk && ev.valRmse !== null && Number.isFinite(ev.valRmse) && ev.valRmse <= ERROR_LIMIT) return "error";
  return "mc1_finite";
}

/** Apply the admission gate to an eval verdict. */
export function evaluateMc(ev: EvalResponse): McResult {
  const tier = satisfiedTier(ev);
  return { admit: rank(tier) >= rank(ADMISSION_TIER), tier };
}
