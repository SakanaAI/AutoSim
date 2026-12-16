// Whether a stored version's validation rollout stayed finite on every case.
//
// The child truncates a rollout to its finite leading steps (`simulation_runner.py`), and the scorer
// averages each case's error over the steps it received (`seed/rollout_rmse.py`, `_score_split`). A
// version that went non-finite on a validation case (evaluation `finite: false`) is therefore scored
// on a shorter horizon than a finite one. Its `valRmse` can be the lowest of a run because it stops
// before the error grows, so it is not comparable with the `valRmse` of a finite version. Under
// the admission tier `execution` such a version is admitted, and before this rule it
// could become the reported version and the version the solved stop reads.
//
// The scorer records the number of validation cases that stayed finite (`valNScoredIc`) beside the
// number of validation cases (`valNTotalIc`), both from the evaluation the version was admitted with.
// Fewer finite cases than cases is the evaluation's `finite: false`: both read the same per-case flag
// of the selection split. A record without both counts (a `predict` problem, a KB written before the
// counts existed) reads as finite, so its selection is unchanged.

/** False when the stored metrics say that at least one validation case went non-finite. */
export function hasFiniteRollout(metrics: Readonly<Record<string, unknown>> | null | undefined): boolean {
  const scored = metrics?.valNScoredIc;
  const total = metrics?.valNTotalIc;
  if (typeof scored !== "number" || typeof total !== "number") return true;
  if (!Number.isFinite(scored) || !Number.isFinite(total)) return true;
  return scored >= total;
}

/** The versions whose validation rollout stayed finite, or all of them when none did, so a caller
 *  that needs a pick from a non-empty set still gets one. `allNonFinite` says which applied. */
export function preferFiniteRollouts<T extends { metrics: Readonly<Record<string, unknown>> }>(
  versions: readonly T[],
): { versions: readonly T[]; allNonFinite: boolean } {
  const finite = versions.filter((v) => hasFiniteRollout(v.metrics));
  if (finite.length > 0 || versions.length === 0) return { versions: finite, allNonFinite: false };
  return { versions, allNonFinite: true };
}
