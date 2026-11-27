// The SELECTION horizon a dataset's candidates are evaluated at, and the horizon the terminal
// report pass rolls to.
//
// There is no expanding-window curriculum: the selection horizon is the seed-baked one or a PINNED
// horizon, clamped by what the dataset can actually supply.
//
// Two horizons live here and they are deliberately separate:
//   - the SELECTION horizon (`selectionHorizonFor`) — what each iteration's eval requests;
//   - the TERMINAL horizon (`terminalHorizonFor`) — what the end-of-run held-out pass rolls to.
// Both step DOWN when the data cannot supply the request, but for different reasons and by
// different rules, so neither is derived from the other.

/** The selection horizon for a dataset, given the run's pin.
 *
 *  Returns `undefined` when nothing is pinned — the caller must then OMIT `rolloutHorizon` from the
 *  eval request entirely, so the seed-baked registry horizon applies. This is not the same as
 *  passing a default: a number here sets `$AUTOSIM_INTERNAL_RP_HORIZON` and BYPASSES any per-dataset horizon cap
 *  an access code bakes, so "no pin" has to stay expressible.
 *
 *  A pin is an EXPLICIT request and is clamped ONLY by dataset FEASIBILITY (`datasetMax`, the
 *  longest rollout this dataset's trajectories can supply). It is deliberately NOT clamped by any
 *  curriculum ceiling: that would silently cap a fixed H=512 at 256 and run short.
 *  A dataset with `maxHorizon` 95 still clamps to 95; a dataset with no known bound honours the full
 *  pin. */
export function selectionHorizonFor(
  horizon: number | undefined,
  datasetMax?: number | null,
): number | undefined {
  if (horizon === undefined) return undefined; // omit ⇒ seed-baked horizon
  const feasible = datasetMax === null || datasetMax === undefined ? horizon : datasetMax;
  return Math.max(1, Math.min(horizon, feasible));
}

/** The horizon the terminal report pass should actually roll to on this dataset.
 *
 *  The hazard is starvation, not feasibility: measured on a 101-frame dataset (`maxHorizon` 95), the
 *  train/val/test window draw goes
 *    h=16 → 720 windows (8/8/8) · h=64 → 288 (8/8/8) · h=95 → **9** (8/1/**0**)
 *  so at the raw ceiling the TEST split is EMPTY and the terminal eval returns no metric at all.
 *  Clamping to "the largest horizon the data can technically supply" therefore guarantees a missing
 *  number on exactly the datasets it was meant to rescue.
 *
 *  So step DOWN a doubling ladder until the horizon fits, rather than sitting on the edge. Ceiling 95:
 *  256 → 128 → 64. Ceiling 194: 256 → 128. A dataset with no bound: 256.
 *
 *  This is a heuristic — TypeScript cannot see window counts. Two guards sit behind it: `seed_kb`'s
 *  access template warns loudly when `n < need`, and `scoreHeldOutTest` persists `terminalFailed` if
 *  the pass still yields nothing. It never silently reports a number from a starved draw. */
/** The end-of-run held-out TEST pass rolls the reported versions to this many steps (clamped per
 *  dataset by `terminalHorizonFor`) and persists the long-horizon terminal metrics
 *  (`testTerminalRmse`, terminal facets, `divergedFrac`, `sigmaClim`). */
export const TERMINAL_HORIZON = 256;

export function terminalHorizonFor(terminalHorizon: number, datasetMax?: number | null): number {
  if (terminalHorizon <= 0) return terminalHorizon; // 0 = terminal pass disabled
  if (datasetMax === null || datasetMax === undefined || terminalHorizon <= datasetMax) return terminalHorizon;
  let h = terminalHorizon;
  while (h > datasetMax && h > 1) h = Math.floor(h / 2);
  return Math.max(1, h);
}
