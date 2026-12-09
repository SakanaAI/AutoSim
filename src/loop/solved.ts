// The solved-stop criterion, extracted so it is testable on its own and so the run can STATE which
// criterion it applied rather than leaving it implied.
//
// WHY PER CHANNEL. The stop is terminal: when it fires the dataset is abandoned mid-budget. A
// field-averaged bar can be cleared by a candidate that models two channels
// well and one badly — the pooled RMSE is an average, so a single very wrong channel is diluted by
// its better siblings. One very wrong channel means the system is not solved, so every scored
// channel must clear the bar on its own.
//
// The calibration set is one 3-channel dataset. Its two genuine solves cleared the bar on every
// channel with room to spare (`{pressure 4.04e-07, velocity_x 7.04e-08, velocity_y 7.23e-08}` and
// `{2.06e-05, 3.58e-06, 3.70e-06}`), so the per-channel criterion costs them nothing. The hazard it
// closes is structural: a pooled criterion cannot prevent a stop on a channel average that hides a
// bad channel.

import { hasFiniteRollout } from "../selection/finiteRollout.js";

/** A KB simulation's flat metric dict. Per-channel readouts live under `valRmsePerChannel::<field>`
 *  (flattened in `discovery.ts`, keyed by the SCORED FIELD NAME the data plane resolved). */
type MetricDict = Record<string, number | undefined>;

const PER_CHANNEL_PREFIX = "valRmsePerChannel::";

/** Which rule actually decided. Recorded, never inferred by a reader:
 *   - `per-channel`     — every scored channel was below the bar (the intended criterion);
 *   - `pooled-fallback` — the record carried NO per-channel keys, so the pooled `valRmse` decided.
 *
 *  The fallback exists because per-channel readouts are not universal: a single-channel dataset has
 *  nothing to break out, a KB row written before the per-channel flattening landed has no such keys,
 *  and a scorer that emitted none leaves the map null. Falling back SILENTLY would make the
 *  per-channel guarantee unfalsifiable — a run could report the strict criterion while applying the
 *  loose one — so the applied rule travels with the decision. */
type SolvedCriterion = "per-channel" | "pooled-fallback";

export interface SolvedVerdict {
  solved: boolean;
  criterion: SolvedCriterion;
  threshold: number;
  /** The pooled val RMSE the old criterion would have used. Reported on every verdict so a reader
   *  can see the two rules agreeing or disagreeing. */
  pooledValRmse: number | null;
  /** Every scored channel's own val RMSE, by field name. Empty on the pooled fallback. */
  perChannel: Record<string, number>;
  /** The channels that did NOT clear the bar, worst first. Empty when `solved`. On a near-miss this
   *  is the whole diagnosis: it names the channel that is holding the run open. */
  breaching: string[];
}

/** Read the per-channel val RMSE map out of a flat metric dict. */
export function perChannelValRmse(metrics: MetricDict | undefined): Record<string, number> {
  const out: Record<string, number> = {};
  for (const [key, value] of Object.entries(metrics ?? {})) {
    if (!key.startsWith(PER_CHANNEL_PREFIX)) continue;
    if (typeof value === "number" && Number.isFinite(value)) out[key.slice(PER_CHANNEL_PREFIX.length)] = value;
  }
  return out;
}

/**
 * Is this record solved at `threshold`?
 *
 * A non-finite or absent pooled `valRmse` is NEVER solved — the sentinel case matters here, because
 * "nothing scored" can arrive as a finite number rather than a null.
 *
 * A record whose validation rollout went non-finite on a case is never solved either: that case was
 * scored on its finite leading steps only (`selection/finiteRollout.ts`), so a low val RMSE does not
 * show that the system is reproduced over the horizon. The selector reports such a record only when
 * no version of the dataset stayed finite.
 */
export function isSolved(metrics: MetricDict | undefined, threshold: number): SolvedVerdict {
  const pooledRaw = metrics?.valRmse;
  const pooledValue = typeof pooledRaw === "number" && Number.isFinite(pooledRaw) ? pooledRaw : null;
  // The pooled value is reported as measured; only the decision treats a cut rollout as unsolved.
  const finiteRollout = hasFiniteRollout(metrics);
  const pooled = finiteRollout ? pooledValue : null;
  const perChannel = perChannelValRmse(metrics);
  const names = Object.keys(perChannel);
  if (names.length === 0) {
    return {
      solved: pooled !== null && pooled <= threshold,
      criterion: "pooled-fallback",
      threshold, pooledValRmse: pooledValue, perChannel: {}, breaching: [],
    };
  }
  // The pooled value still has to be a real number under the per-channel rule. A record whose
  // channels all read low while the pooled key is absent or non-finite is incoherent, and the
  // conservative reading of an incoherent record is "not solved".
  const breaching = names.filter((f) => !((perChannel[f] as number) <= threshold))
    .sort((a, b) => (perChannel[b] as number) - (perChannel[a] as number));
  return {
    solved: pooled !== null && breaching.length === 0,
    criterion: "per-channel",
    threshold, pooledValRmse: pooledValue, perChannel, breaching,
  };
}

/** One line for the job log / trace at the moment the criterion is evaluated and passes. States the
 *  effective threshold, the rule applied and every channel's own number, so the stop is auditable
 *  from the log alone rather than from the schema default. */
export function describeSolved(datasetId: string, verdict: SolvedVerdict): string {
  const channels = Object.entries(verdict.perChannel)
    .map(([field, value]) => `${field}=${value}`).join(", ");
  return `[solved] ${datasetId} stopping: criterion=${verdict.criterion} threshold=${verdict.threshold}`
    + ` pooledValRmse=${verdict.pooledValRmse}`
    + (channels ? ` perChannel={${channels}}` : " perChannel=none (pooled fallback)");
}
