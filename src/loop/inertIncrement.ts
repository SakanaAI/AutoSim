// Detection of an admitted increment that did not change the computed trajectory.
//
// THE DEFECT THIS EXISTS TO EXPOSE. An iteration can produce a genuinely new PROGRAM — different
// source, different code hash, more bytes — whose numbers are the parent's, exactly: every metric,
// including each per-channel value, bit-identical. One mechanism is a fitted blend between the
// parent's behaviour and an alternative, whose coefficient the fit drives to ~0 (`blend=0.0`,
// `beta=-0.00025`): the new branch is multiplied by nothing, so the program grows and the
// trajectory does not move. Without this detector each such iteration is reported back to the agent
// as a completed single increment, and NOTHING in the record says the edit was inert.
//
// Detection is on the METRICS, not on the mechanism. A fitted blend collapsing to zero is one way
// to compute the parent's trajectory from a different program; a dead branch, an unreachable term,
// a coefficient clamped to its parent's value and a no-op refactor are others, and the metric
// signature is common to all of them. Nothing here reads the source.
//
// ⚠️ EXPOSURE ONLY, and this boundary is deliberate. The marker is recorded and shown; the
// candidate is admitted exactly as before, the gate/minimal condition/objective/replacement and
// parent choice do not read it, and nothing about the search's freedom to keep going down the same
// path changes. The defect was that the search could not SEE the fact, not that it chose wrongly.

/** A metric that is a property of the TRUTH or the run rather than of the candidate (target
 *  homogenization, the control floors, zero-region fractions) is identical across every candidate
 *  on a dataset and would make any two attempts look alike. Only candidate-dependent readings of
 *  the produced trajectory are compared, and `valRmse` — the selection quantity — is required. */
const SCALAR_KEYS = [
  "valRmse",
  "trainRmse",
  "objectiveScore",
  "valEnergyFraction",
  "valEnergyFractionMin",
  "valSpectralPenalty",
  "valDynamicsPenalty",
  "valVariancePenalty",
  "tempVarRatioMinIcObs",
  "tempVarRatioMaxIcObs",
  "phaseTrackMinIcObs",
  "spectralMaxIcObs",
  "stability",
] as const;

/** Per-channel families, compared key-by-key under the same rule. The pooled scalar can tie while
 *  the channels move; requiring the channel sets to MATCH keeps that case out of the marker. */
const PER_CHANNEL_PREFIXES = [
  "valRmsePerChannel::",
  "trainRmsePerChannel::",
  "valEnergyFractionPerChannel::",
] as const;

/**
 * Relative tolerance below which two metric values are "the same number".
 *
 * 1e-9 is ~7 orders above float64 round-off and ~7 orders below any difference a changed
 * trajectory produces: a real edit to a PDE solve moves an RMSE in its leading digits, not its
 * tenth. It is set here rather than at 0 because the observed family included a candidate that
 * differed only at the tenth significant figure — summation order, not physics — and calling that
 * one "different" while calling its four bit-identical siblings inert would report the mechanism
 * inconsistently.
 */
export const INERT_INCREMENT_EPSILON = 1e-9;

export interface InertIncrement {
  /** The node this candidate was built on — the one whose numbers it reproduced. */
  parentId: string;
  /** `metrics_identical` = every compared value bit-identical; `metrics_within_epsilon` = at least
   *  one differed, by less than `epsilon` relatively. */
  reason: "metrics_identical" | "metrics_within_epsilon";
  /** Exactly which metric keys were compared, so the verdict is auditable from the record alone. */
  comparedMetrics: string[];
  /** The largest relative difference found across those keys (0 when bit-identical). */
  maxRelativeDelta: number;
  epsilon: number;
}

/** What the NEXT iteration's prompt is given: the marker plus the id of the candidate it describes.
 *  Ids are the KB ids. */
export interface InertIncrementFeedback {
  simulationId: string;
  parentId: string;
  reason: InertIncrement["reason"];
  comparedMetrics: string[];
}

function relativeDelta(a: number, b: number): number {
  if (Object.is(a, b)) return 0;
  const scale = Math.max(Math.abs(a), Math.abs(b));
  return scale === 0 ? 0 : Math.abs(a - b) / scale;
}

function usable(v: number | undefined): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

/**
 * Decide whether this candidate's scored metrics are numerically indistinguishable from its
 * parent's. Returns the marker, or null when they differ — or when the comparison cannot be made
 * at all (no parent, no parent metrics, no finite `valRmse` on either side, or a per-channel key
 * set that does not match, which means the scored surface itself changed).
 *
 * Conservative by construction: every ambiguity returns null. A marker that fires on a genuinely
 * different candidate would tell the agent something false about its own work, which is worse than
 * staying silent.
 */
export function detectInertIncrement(args: {
  parentId: string | null;
  parentMetrics: Record<string, number> | null;
  metrics: Record<string, number>;
  epsilon?: number;
}): InertIncrement | null {
  const { parentId, parentMetrics, metrics } = args;
  const epsilon = args.epsilon ?? INERT_INCREMENT_EPSILON;
  if (!parentId || !parentMetrics) return null;
  // The selection quantity must be present and finite on BOTH sides, or there is no comparison —
  // only an absence that would otherwise read as agreement.
  if (!usable(metrics.valRmse) || !usable(parentMetrics.valRmse)) return null;

  const compared: string[] = [];
  let maxDelta = 0;

  for (const key of SCALAR_KEYS) {
    const a = metrics[key];
    const b = parentMetrics[key];
    if (!usable(a) || !usable(b)) continue; // present on one side only: not evidence either way
    const delta = relativeDelta(a, b);
    if (delta > epsilon) return null;
    maxDelta = Math.max(maxDelta, delta);
    compared.push(key);
  }

  for (const prefix of PER_CHANNEL_PREFIXES) {
    const mine = Object.keys(metrics).filter((k) => k.startsWith(prefix)).sort();
    const theirs = Object.keys(parentMetrics).filter((k) => k.startsWith(prefix)).sort();
    // A different set of scored channels is a different measurement, not an inert increment.
    if (mine.length !== theirs.length || mine.some((k, i) => k !== theirs[i])) return null;
    for (const key of mine) {
      const a = metrics[key];
      const b = parentMetrics[key];
      if (!usable(a) || !usable(b)) return null;
      const delta = relativeDelta(a, b);
      if (delta > epsilon) return null;
      maxDelta = Math.max(maxDelta, delta);
      compared.push(key);
    }
  }

  return {
    parentId,
    reason: maxDelta === 0 ? "metrics_identical" : "metrics_within_epsilon",
    comparedMetrics: compared,
    maxRelativeDelta: maxDelta,
    epsilon,
  };
}

/**
 * The agent-facing block, rendered into the NEXT iteration's prompt.
 *
 * States the fact and its scope, and stops there. It prescribes no move — not "try something
 * else", not "avoid blends" — because the framework does not own what the search does next; the
 * whole defect was that this fact was invisible, and naming it is the entire remedy.
 */
export function inertIncrementLines(
  marker: InertIncrementFeedback | null | undefined,
): string[] {
  if (!marker) return [];
  const how = marker.reason === "metrics_identical"
    ? "bit-identical"
    : "identical to within round-off";
  return [
    "## Your last admitted increment did not change the computed trajectory",
    `\`${marker.simulationId}\` was admitted, and every scored metric it produced is ${how} to ` +
    `its parent \`${marker.parentId}\`'s — ${marker.comparedMetrics.length} metrics compared, ` +
    "including the per-channel values. Whatever changed in the program, it computes the same " +
    "trajectory as the node it was built on, so the edit is untested: the numbers say nothing " +
    "about whether the idea in it is right or wrong.",
    "One way this happens without any visible sign in the source: a fitted blend or coefficient " +
    "that multiplies the new term, whose fit selects the parent's behaviour (a blend that fits to " +
    "0). The program grows; the trajectory does not move.",
    "This is a statement of fact about the measurement, not an instruction. Nothing about it was " +
    "scored, gated or penalised — the candidate was admitted exactly as any other.",
    "",
  ];
}
