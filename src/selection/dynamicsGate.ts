// Dynamics-gate selection. A pure selection preference (NOT an admission
// condition — that stays in criterion.ts): among candidates, prefer those that actually
// EVOLVE (`valDynamicsPenalty < τ`) over frozen persistence carriers, break ties by the
// existing objective score. `valDynamicsPenalty` is the one domain-informed metric that separates
// frozen from moving — every persistence carrier scores it exactly 1.0000, every evolving
// carrier < 1.0. The other four facets are anti-aligned, so this is the one named metric, not
// the domain-informed metrics generically.

/** Default motion threshold: a candidate passes iff `valDynamicsPenalty < τ`. 0.7: the folded dp is
 *  `|1 − var_ratio|`, so `dp<0.7` keeps only >30%-motion carriers — rejecting frozen (dp=1.0),
 *  over-energized (dp>1), AND the 5–10%-motion "soft shoulder" (dp about 0.9) that reads as static by
 *  eye. In a τ sweep every hand-labeled genuine solver had dp≤0.45, so 0.7 has no genuine
 *  false-negatives. */
export const DYNAMICS_GATE_DEFAULT_TAU = 0.7;

export interface GateConfig {
  /** Upper motion threshold; a candidate passes iff dynamicsPenalty < tau (frozen 1.0 never passes).
   *  The folded `valDynamicsPenalty` is `|1 − var_ratio|`, so this one bound already bands the ratio
   *  on both sides. */
  tau: number;
}

export interface GateCandidate {
  /** The tie-break objective (objectiveScore ?? valRmse); lower is better. Non-finite / absent
   *  ranks last (Infinity), matching the ungated selector. */
  score: number;
  /** valDynamicsPenalty for this candidate; null/undefined = unknown motion → does NOT pass. */
  dynamicsPenalty: number | null | undefined;
  /** Static code-genuineness as a number: 1 genuine, 0 code-persistence or replay, null/undefined =
   *  unknown (the source could not be read). */
  codeGenuine?: number | null;
}

/** Why the gate rejects a candidate, or null when it is eligible. A candidate is eligible iff it clears
 *  the motion gate AND is not affirmatively read as a code-copy (`codeGenuine === 0`): a persistence
 *  or replay whose code is a copy is rejected even when it moves at runtime (`dp < τ`), which the
 *  motion gate alone cannot see. Unknown code (null/undefined, a source the reader could not parse, in
 *  either language) falls back to the motion gate alone. The reason is the text a run logs for a
 *  version the gate skipped. */
export function gateRejection(c: GateCandidate, cfg: GateConfig): string | null {
  const dp = c.dynamicsPenalty;
  if (typeof dp !== "number" || !Number.isFinite(dp)) {
    return "valDynamicsPenalty unknown, so the motion gate cannot confirm that the rollout evolves";
  }
  if (!passesDynamicsGate(dp, cfg)) {
    return `valDynamicsPenalty ${dp.toPrecision(3)} is not below ${cfg.tau}: the rollout's variance over time does not follow the data`;
  }
  if (c.codeGenuine === 0) {
    return "codeGenuine 0: the rollout copies the observed frames, or (Julia) each cell evolves without its neighbours";
  }
  return null;
}

/** Does a candidate clear the motion gate? A null/undefined penalty is UNKNOWN motion and does NOT pass
 *  (can't confirm it evolves). `1.0` (frozen) never passes at the default τ. Accepts either a bare `tau`
 *  or a full `GateConfig`. */
export function passesDynamicsGate(dynamicsPenalty: number | null | undefined, cfg: number | GateConfig): boolean {
  if (typeof dynamicsPenalty !== "number" || !Number.isFinite(dynamicsPenalty)) return false;
  const c = typeof cfg === "number" ? { tau: cfg } : cfg;
  return dynamicsPenalty < c.tau;
}

/** Pick the best candidate under the dynamics gate.
 *
 *  Preference: among candidates with `dynamicsPenalty < τ` (the MOVING ones), return the
 *  min-score one and `gateBound: true`. If NONE pass (all frozen / all null-penalty — the
 *  frozen-carrier trap), fall back to the min-score candidate over ALL of them and
 *  `gateBound: false`, so the caller's contract (always a pick when the set is non-empty)
 *  holds and the fallback is auditable, never silent. Returns null only for an empty input.
 *
 *  `skipped` lists the candidates with a lower score than the pick that the gate rejected, lowest
 *  score first, each with its `gateRejection` reason (empty on the fallback).
 *
 *  `index` is the position in the input array, so a caller mapping back to richer objects
 *  (e.g. Simulation rows) needs no id plumbing. Ties break on the FIRST minimum (stable),
 *  matching `Array.reduce`'s strict-less-than behaviour in the ungated selector. */
export function selectGated<T extends GateCandidate>(
  candidates: readonly T[],
  cfg: GateConfig,
): { candidate: T; index: number; gateBound: boolean; skipped: { index: number; reason: string }[] } | null {
  if (candidates.length === 0) return null;
  const argmin = (pool: readonly { c: T; i: number }[]) =>
    pool.reduce((best, x) => (x.c.score < best.c.score ? x : best));
  const indexed = candidates.map((c, i) => ({ c, i, reason: gateRejection(c, cfg) }));
  const passing = indexed.filter((x) => x.reason === null);
  if (passing.length > 0) {
    const { c, i } = argmin(passing);
    const skipped = indexed
      .filter((x) => x.reason !== null && x.c.score < c.score)
      .sort((a, b) => a.c.score - b.c.score)
      .map((x) => ({ index: x.i, reason: x.reason! }));
    return { candidate: c, index: i, gateBound: true, skipped };
  }
  const { c, i } = argmin(indexed);
  return { candidate: c, index: i, gateBound: false, skipped: [] };
}
