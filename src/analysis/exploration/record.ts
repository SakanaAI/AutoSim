// Per-attempt exploration record (`trace.jsonl` field `exploration`, KB table `exploration_marks`)
// and its run-level aggregate (`metrics.json` block `exploration`): the change kind of every attempt
// against its parent, the fit effect of every attempt, and why an attempt produced no evaluated
// program. Log-only: nothing here is a gate or selection input.

import type { AttemptChange, AttemptChangeKind } from "./changeGate.js";

/** What the attempt's `fit()` did.
 *  `none` = no hook; `not_run` = defined and not executed (not staged, or it failed);
 *  `inert` = ran and changed no module state; `state_changed` = changed module state;
 *  `unknown` = the state could not be digested. */
type FitEffectClass = "none" | "not_run" | "inert" | "state_changed" | "unknown";

export function fitEffectClass(f: {
  fitDefined?: boolean;
  fitExecuted?: boolean;
  fitMutatedState?: boolean | null;
}): FitEffectClass {
  if (!f.fitDefined) return "none";
  if (!f.fitExecuted) return "not_run";
  if (f.fitMutatedState === false) return "inert";
  if (f.fitMutatedState === true) return "state_changed";
  return "unknown";
}

export interface AttemptExploration {
  parentId: string | null;
  /** Change kind of the candidate that reached the loop (after any repair) against its parent. */
  changeKind: AttemptChangeKind;
  /** Numeric or string literals that differ from the parent (classifier count). */
  changedLiteralCount?: number;
  /** Normalised statements deleted plus inserted (0 unless the change kind is structural). */
  changedLines?: number;
  fitEffect: FitEffectClass;
  /** Why the attempt produced no evaluated program (absent when it produced one). */
  lostCause?: string;
}

export function attemptExploration(p: {
  parentId: string | null | undefined;
  change: AttemptChange;
  fit: Parameters<typeof fitEffectClass>[0];
  lostCause?: string | null;
}): AttemptExploration {
  return {
    parentId: p.parentId ?? null,
    changeKind: p.change.kind,
    ...(p.lostCause ? { lostCause: p.lostCause } : {}),
    ...(p.change.detail ? {
      changedLiteralCount: p.change.detail.changedLiteralCount,
      changedLines: p.change.detail.changedLines,
    } : {}),
    fitEffect: fitEffectClass(p.fit),
  };
}

interface ExplorationMetrics {
  attempts: number;
  changeKinds: Record<AttemptChangeKind, number>;
  /** Change kinds of admitted attempts only. */
  admittedChangeKinds: Record<AttemptChangeKind, number>;
  fitEffects: Record<FitEffectClass, number>;
  admittedFitEffects: Record<FitEffectClass, number>;
  /** Attempts without an evaluated program, per cause class (the text before any `:`). */
  lostCauses: Record<string, number>;
}

const KINDS: AttemptChangeKind[] = ["root", "identical", "parameter_only", "fit_only", "structural", "unclassified"];
const EFFECTS: FitEffectClass[] = ["none", "not_run", "inert", "state_changed", "unknown"];

function zero<K extends string>(keys: readonly K[]): Record<K, number> {
  return Object.fromEntries(keys.map((k) => [k, 0])) as Record<K, number>;
}

/** The run-level aggregate. Null when no attempt carries a record (a run written before it). */
export function explorationMetrics(
  logs: ReadonlyArray<{ admitted?: boolean; exploration?: AttemptExploration }>,
): ExplorationMetrics | null {
  const recs = logs.filter((l) => l.exploration);
  if (recs.length === 0) return null;
  const out: ExplorationMetrics = {
    attempts: recs.length,
    changeKinds: zero(KINDS),
    admittedChangeKinds: zero(KINDS),
    fitEffects: zero(EFFECTS),
    admittedFitEffects: zero(EFFECTS),
    lostCauses: {},
  };
  for (const l of recs) {
    const e = l.exploration!;
    out.changeKinds[e.changeKind] += 1;
    out.fitEffects[e.fitEffect] += 1;
    if (l.admitted) {
      out.admittedChangeKinds[e.changeKind] += 1;
      out.admittedFitEffects[e.fitEffect] += 1;
    }
    if (e.lostCause) {
      const cls = e.lostCause.split(":")[0]!;
      out.lostCauses[cls] = (out.lostCauses[cls] ?? 0) + 1;
    }
  }
  return out;
}

/** The cause of an attempt that produced no evaluated program, in a few fixed classes followed by
 *  the framework's reason where one exists: `stall` (the wrapper's idle watchdog stopped every
 *  session), `timeout` (its wall cap), `preflight refusal after repair: <reason>`,
 *  `no usable program` (the sessions ended normally without a program the framework could take),
 *  `provider failure`. Undefined when the attempt produced an evaluated program. */
export function lostCause(p: {
  evaluated: boolean;
  message: string | null | undefined;
  wrapper?: { served: number; stalled: number; timedOut: number } | null;
  /** The per-session wrapper records of every round (`providerRounds[].attempts[].wrapper`). The
   *  summary counts a session as served when its outcome is `solution` even if the wrapper stopped
   *  it as stalled, so a stall is read here. */
  sessions?: ReadonlyArray<{ stalled: boolean; timedOut: boolean; durationSeconds?: number } | undefined>;
}): string | undefined {
  if (p.evaluated) return undefined;
  const msg = (p.message ?? "").replace(/\s+/g, " ");
  const w = p.wrapper;
  const sessions = (p.sessions ?? []).filter((s): s is NonNullable<typeof s> => Boolean(s));
  const stalled = sessions.filter((s) => s.stalled);
  if (stalled.length > 0) {
    return `stall: ${stalled.length} of ${sessions.length} sessions stopped by the wrapper's idle limit` +
      ` (${stalled.map((s) => `${Math.round(s.durationSeconds ?? 0)} s`).join(", ")})`;
  }
  const timedOut = sessions.filter((s) => s.timedOut);
  if (timedOut.length > 0) return `timeout: ${timedOut.length} of ${sessions.length} sessions hit the wall cap`;
  if (w && w.served === 0 && w.stalled > 0) return "stall";
  if (w && w.served === 0 && w.timedOut > 0) return "timeout";
  const after = /preflight failed after one repair: (.*)$/.exec(msg);
  if (after) return `preflight refusal after repair: ${after[1]!.slice(0, 120)}`;
  const pre = /preflight failed: (.*)$/.exec(msg);
  if (pre) return `preflight refusal: ${pre[1]!.slice(0, 120)}`;
  if (w && w.served > 0) return "no usable program";
  return "provider failure";
}
