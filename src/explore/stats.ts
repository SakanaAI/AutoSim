// Exploration measures of one dataset's search: lineage shape, change kinds of each child against
// its parent, metric movement along parent edges, repeated outcomes, fit use, structural labels.
//
// Pure computation over `RunInput` (built by `readers.ts` from a KB, a trace and the version
// records of a bundle). A measure that the inputs cannot support is `null` with a reason in
// `nullReasons`; it is never reported as 0. The definitions are in docs/exploration-measures.md.

import type { ChangeKind, ChangeLang } from "./changeKind.js";
import { attemptChangeKind, type AttemptChangeKind } from "../analysis/exploration/changeGate.js";

export const EXPLORE_STATS_SCHEMA = "autosim-explore-stats/1";

/** Relative band of the metric-movement measures: a child is "within" when |child - parent| is at
 *  most this fraction of |parent|. */
const MOVEMENT_BAND = 0.01;
/** Default relative tolerance under which two validation metric vectors count as the same outcome. */
const REPEAT_REL_TOL = 1e-6;
/** A structural change of at most this fraction of the parent's tokens counts as small. */
const SMALL_STRUCTURAL_FRACTION = 0.01;

/** One attempt of the search, admitted or rejected. */
export interface VersionInput {
  /** Simulation id of an admitted version; attempt id of a rejected one. */
  id: string;
  /** Position in the dataset's attempt sequence (0 = first attempt). */
  order: number;
  admitted: boolean;
  /** Id of the parent version, or null for a version started without a parent. */
  parentId: string | null;
  language: ChangeLang | null;
  source: string | null;
  /** Recorded numeric metrics (finite values only). */
  metrics: Record<string, number>;
  /** `fromDigest`: `mutated` comes from differing state digests (the witness left its flag null). */
  fit: { defined: boolean | null; executed: boolean | null; mutated: boolean | null; fromDigest?: boolean };
  /** Change kind recorded by the loop for this attempt, when it recorded one. */
  recordedChangeKind: ChangeKind | null;
  /** The loop recorded the kind `fit_only` (a structural change with the fit-only flag). */
  recordedFitOnly?: boolean;
  /** Fit effect class recorded by the loop (`none`, `not_run`, `inert`, `state_changed`,
   *  `unknown`), when recorded. */
  fitEffect?: string | null;
}

export interface RunInput {
  datasetId: string;
  /** Which inputs were read: `kb`, `trace`, `attempts`. */
  sources: string[];
  versions: VersionInput[];
  /** Objective key chosen by the caller; resolved from the versions when absent. */
  objectiveKey?: string | null;
  /** Names of the prediction entry functions (default `rollout`; a `predict` problem declares one). */
  entry?: string[];
  /** Enabled goal metrics of the problem with their direction (runs with a goal). */
  goalMetrics?: Array<{ name: string; direction: "lower" | "higher" | "none" }>;
  /** Which kinds of evidence the inputs carry (a false entry makes the dependent measure null). */
  has: {
    rejectedAttempts: boolean;
    fitExecution: boolean;
  };
}

interface MovementStats {
  key: string;
  n: number;
  withinBand: number | null;
  down: number | null;
  up: number | null;
  /** Lower is better for the objective and for RMSE: `improves` equals `down` for those keys; for a
   *  goal metric it follows the metric's declared direction. */
  improves?: number | null;
  /** Set on a goal metric: its declared direction (`none`: no better end, so no `improves`). */
  goalDirection?: "lower" | "higher" | "none";
}

interface ChangeKindStats {
  n: number;
  identical: number;
  parameterOnly: number;
  structural: number;
  fractions: { identical: number | null; parameterOnly: number | null; structural: number | null };
  /** Median changed masked tokens and statements over the structural changes. */
  structuralMedianTokens: number | null;
  structuralMedianLines: number | null;
  /** Median of changed tokens divided by the parent's token count, over the structural changes. */
  structuralMedianRelativeSize: number | null;
  /** Structural changes of at most `SMALL_STRUCTURAL_FRACTION` of the parent's tokens. */
  smallStructural: number;
  /** Structural changes whose prediction path is unchanged after parameter-plumbing normalisation
   *  (the kind `fit_only` of the measures and of the preflight gate, `attemptChangeKind`). */
  fitOnly: number;
  /** Structural changes that are parameter plumbing only (`plumbingOnly`). */
  plumbingOnly: number;
  /** Structural changes by changed tokens in the prediction path: 0, 1 to 10, 11 to 50, more. */
  predictionTokens: { zero: number; upTo10: number; upTo50: number; over50: number };
  /** Structural changes whose regions could not be read (a program without the entry function). */
  regionUnknown: number;
  /** Attempts with a parent whose source or parent source was not available. */
  missingSource: number;
  /** How many kinds came from the loop's own record and how many were computed here. */
  recorded: number;
  computed: number;
  /** The kind of each version with a parent (`identical`, `parameter_only`, `fit_only`,
   *  `structural`), keyed by version id (simulation id, or attempt id of a rejected attempt). */
  byVersion: Record<string, string>;
  /** Versions whose recorded kind differs from the kind computed now (a run recorded by an earlier
   *  classifier, for example `structural` before the kind `fit_only` existed). */
  recordedDisagreements: Array<{ id: string; recorded: string; computed: string }>;
}

export interface ExploreStats {
  datasetId: string;
  sources: string[];
  objectiveKey: string | null;
  attempts: number;
  admitted: number;
  lineage: {
    roots: number;
    maxDepth: number | null;
    branchPoints: number;
    leaves: number;
    maxChildren: number;
    topChildCounts: number[];
    attemptsWithParent: number;
    distinctParents: number;
    parentIsNewest: number | null;
    parentIsLeader: number | null;
    parentIsRoot: number | null;
  };
  changeKinds: { admitted: ChangeKindStats; all: ChangeKindStats | null };
  metricMovement: { edges: number; primary: MovementStats[]; other: MovementStats[] };
  repeats: {
    byMetricVector: { n: number; repeats: number; distinct: number; fraction: number | null; relTol: number } | null;
  };
  fit: {
    /** Attempts whose fit definition is known (recorded by the loop, or read from the source). */
    n: number;
    withSource: number;
    defines: number | null;
    executed: number | null;
    effective: number | null;
    inert: number | null;
    unknown: number | null;
    /** Executed fits whose `effective` count comes from differing state digests (flag null). */
    fromDigest: number | null;
    /** Counts per fit effect class recorded by the loop (trace `exploration.fitEffect`). */
    effects: Record<string, number> | null;
  };
  nullReasons: Record<string, string>;
}

const median = (xs: number[]): number | null => {
  if (xs.length === 0) return null;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
};
const frac = (k: number, n: number): number | null => (n > 0 ? k / n : null);

const FIT_DEFINITION = [
  /\b(?:def|function)\s+fit\s*\(/,
  /^[ \t]*fit\s*\([^)\n]*\)\s*(?:::[^\n=]*)?=(?!=)/m,
];
/** Same rule as the loop's fit detection: Python `def fit(`, Julia `function fit(` or `fit(x) = …`. */
function sourceDefinesFit(source: string): boolean {
  return FIT_DEFINITION.some((re) => re.test(source));
}

/** The objective key of a run: the caller's choice, else `objectiveScore`, else `valRmse`, when the
 *  key is present on at least half of the admitted versions. */
function resolveObjectiveKey(versions: VersionInput[], requested?: string | null): string | null {
  const admitted = versions.filter((v) => v.admitted);
  const present = (k: string): boolean => admitted.filter((v) => Number.isFinite(v.metrics[k])).length * 2 >= admitted.length && admitted.length > 0;
  if (requested) return requested;
  for (const k of ["objectiveScore", "valRmse"]) if (present(k)) return k;
  return null;
}

interface KindRow {
  id: string;
  /** The kind used: computed with the gate's `attemptChangeKind` when both sources are present,
   *  otherwise the loop's record. */
  as: Exclude<AttemptChangeKind, "root" | "unclassified">;
  /** The loop's recorded kind, when recorded, and whether it differs from the computed one. */
  recordedAs: string | null;
  kind: ChangeKind;
  tokens: number;
  lines: number;
  parentTokens: number;
  recorded: boolean;
  fitOnly: boolean;
  plumbingOnly: boolean;
  predictionTokens: number | null;
}

function changeKindStats(rows: KindRow[], missing: number): ChangeKindStats {
  const n = rows.length;
  const count = (k: ChangeKind) => rows.filter((r) => r.kind === k).length;
  const identical = count("identical");
  const parameterOnly = count("parameter_only");
  const structural = count("structural");
  const s = rows.filter((r) => r.kind === "structural");
  return {
    n,
    identical,
    parameterOnly,
    structural,
    fractions: { identical: frac(identical, n), parameterOnly: frac(parameterOnly, n), structural: frac(structural, n) },
    structuralMedianTokens: median(s.map((r) => r.tokens)),
    structuralMedianLines: median(s.map((r) => r.lines)),
    structuralMedianRelativeSize: median(s.filter((r) => r.parentTokens > 0).map((r) => r.tokens / r.parentTokens)),
    smallStructural: s.filter((r) => r.parentTokens > 0 && r.tokens <= SMALL_STRUCTURAL_FRACTION * r.parentTokens).length,
    fitOnly: s.filter((r) => r.fitOnly).length,
    plumbingOnly: s.filter((r) => r.plumbingOnly).length,
    predictionTokens: {
      zero: s.filter((r) => r.predictionTokens === 0).length,
      upTo10: s.filter((r) => r.predictionTokens !== null && r.predictionTokens >= 1 && r.predictionTokens <= 10).length,
      upTo50: s.filter((r) => r.predictionTokens !== null && r.predictionTokens >= 11 && r.predictionTokens <= 50).length,
      over50: s.filter((r) => r.predictionTokens !== null && r.predictionTokens > 50).length,
    },
    regionUnknown: s.filter((r) => r.predictionTokens === null).length,
    missingSource: missing,
    recorded: rows.filter((r) => r.recorded).length,
    computed: rows.filter((r) => !r.recorded).length,
    byVersion: Object.fromEntries(rows.map((r) => [r.id, r.as])),
    recordedDisagreements: rows.filter((r) => !r.recorded && r.recordedAs !== null && r.recordedAs !== r.as)
      .map((r) => ({ id: r.id, recorded: r.recordedAs!, computed: r.as })),
  };
}

function sameOutcome(a: Record<string, number>, b: Record<string, number>, keys: string[], tol: number): boolean {
  for (const k of keys) {
    const x = a[k]!;
    const y = b[k];
    if (y === undefined) return false;
    if (x === y) continue;
    if (Math.abs(x - y) > tol * Math.max(Math.abs(x), Math.abs(y))) return false;
  }
  return true;
}

export function computeExploreStats(run: RunInput): ExploreStats {
  const nullReasons: Record<string, string> = {};
  const versions = [...run.versions].sort((a, b) => a.order - b.order);
  const byId = new Map(versions.map((v) => [v.id, v]));
  const admitted = versions.filter((v) => v.admitted);
  const admittedIds = new Set(admitted.map((v) => v.id));
  const objectiveKey = resolveObjectiveKey(versions, run.objectiveKey);
  if (!objectiveKey) nullReasons.objectiveKey = "no objective key on at least half of the admitted versions";
  const metric = (v: VersionInput | undefined): number | null => {
    if (!v || !objectiveKey) return null;
    const x = v.metrics[objectiveKey];
    return Number.isFinite(x) ? x! : null;
  };

  // Lineage over admitted versions.
  const children = new Map<string, string[]>(admitted.map((v) => [v.id, []]));
  let roots = 0;
  for (const v of admitted) {
    if (v.parentId === null) roots++;
    else children.get(v.parentId)?.push(v.id);
  }
  const depth = new Map<string, number>();
  const depthOf = (id: string, seen: Set<string>): number => {
    const known = depth.get(id);
    if (known !== undefined) return known;
    const p = byId.get(id)?.parentId ?? null;
    const d = p === null || !admittedIds.has(p) || seen.has(id) ? 0 : 1 + depthOf(p, new Set([...seen, id]));
    depth.set(id, d);
    return d;
  };
  for (const v of admitted) depthOf(v.id, new Set());
  const childCounts = [...children.values()].map((c) => c.length).sort((a, b) => b - a);
  const rootIds = new Set(admitted.filter((v) => v.parentId === null).map((v) => v.id));

  // Parent choice against the newest admitted version and the objective leader at that time.
  let withParent = 0;
  let isNewest = 0;
  let isLeader = 0;
  let isRoot = 0;
  let leaderComparable = 0;
  const parents = new Set<string>();
  const earlier: VersionInput[] = [];
  for (const v of versions) {
    if (v.order >= 1 && earlier.length > 0 && v.parentId !== null) {
      withParent++;
      parents.add(v.parentId);
      let best: { m: number; id: string } | null = null;
      for (const e of earlier) {
        const m = metric(e);
        if (m === null) continue;
        if (best === null || m < best.m || (m === best.m && e.id < best.id)) best = { m, id: e.id };
      }
      if (best !== null) {
        leaderComparable++;
        if (v.parentId === best.id) isLeader++;
      }
      if (v.parentId === earlier[earlier.length - 1]!.id) isNewest++;
      if (rootIds.has(v.parentId)) isRoot++;
    }
    if (v.admitted) earlier.push(v);
  }
  if (withParent === 0) nullReasons["lineage.parentIsNewest"] = "no attempt after the first has a parent";
  if (objectiveKey === null) nullReasons["lineage.parentIsLeader"] = "no objective key";

  // Change kinds.
  const kindRows = (pool: VersionInput[]) => {
    const rows: KindRow[] = [];
    const none = { fitOnly: false, plumbingOnly: false, predictionTokens: null };
    let missing = 0;
    for (const v of pool) {
      if (v.parentId === null) continue;
      const p = byId.get(v.parentId);
      const recordedAs = v.recordedChangeKind === null ? null
        : v.recordedChangeKind === "structural" && v.recordedFitOnly ? "fit_only" : v.recordedChangeKind;
      // The function and arguments of the preflight gate (`attemptChangeKind`), so a measure and a
      // refusal cannot disagree on a pair.
      const computed = v.source !== null && p?.source != null && v.language !== null && (p.language ?? v.language) === v.language
        ? attemptChangeKind(p.source, v.source, v.language, run.entry?.[0])
        : null;
      const r = computed?.detail;
      if (computed && r && computed.kind !== "root" && computed.kind !== "unclassified") {
        const structural = r.kind === "structural";
        rows.push({
          id: v.id, as: computed.kind, recordedAs,
          kind: r.kind, tokens: r.changedTokens, lines: r.changedLines, parentTokens: r.tokens.parent, recorded: false,
          fitOnly: computed.kind === "fit_only", plumbingOnly: structural && r.plumbingOnly,
          predictionTokens: structural ? (r.changedTokensByRegion?.prediction ?? null) : null,
        });
      } else if (v.recordedChangeKind !== null) {
        rows.push({
          id: v.id, as: recordedAs as KindRow["as"], recordedAs,
          kind: v.recordedChangeKind, tokens: 0, lines: 0, parentTokens: 0, recorded: true, ...none, fitOnly: v.recordedFitOnly === true,
        });
      } else if (v.source !== null && p?.source != null && p.language !== null && v.language !== null && p.language !== v.language) {
        rows.push({ id: v.id, as: "structural", recordedAs: null, kind: "structural", tokens: 0, lines: 0, parentTokens: 0, recorded: false, ...none });
      } else missing++;
    }
    return changeKindStats(rows, missing);
  };
  const admittedKinds = kindRows(admitted);
  let allKinds: ChangeKindStats | null = null;
  if (!run.has.rejectedAttempts) nullReasons["changeKinds.all"] = "the inputs list admitted versions only (no trace or version records of rejected attempts)";
  else allKinds = kindRows(versions);

  // Metric movement along admitted parent edges.
  const edges = admitted.filter((v) => v.parentId !== null && byId.has(v.parentId));
  const half = admitted.length / 2;
  const keyCounts = new Map<string, number>();
  for (const v of admitted) for (const k of Object.keys(v.metrics)) keyCounts.set(k, (keyCounts.get(k) ?? 0) + 1);
  const movement = (key: string, lowerBetter: boolean, goalDirection?: "lower" | "higher" | "none"): MovementStats => {
    let n = 0;
    let within = 0;
    let down = 0;
    let up = 0;
    for (const v of edges) {
      const c = v.metrics[key];
      const p = byId.get(v.parentId!)!.metrics[key];
      if (!Number.isFinite(c) || !Number.isFinite(p) || p === 0) continue;
      n++;
      const rel = (c! - p!) / Math.abs(p!);
      if (rel < -MOVEMENT_BAND) down++;
      else if (rel > MOVEMENT_BAND) up++;
      else within++;
    }
    if (goalDirection === "none") return { key, n, withinBand: frac(within, n), down: frac(down, n), up: frac(up, n), goalDirection };
    if (goalDirection) {
      return { key, n, withinBand: frac(within, n), down: frac(down, n), up: frac(up, n), improves: frac(goalDirection === "lower" ? down : up, n), goalDirection };
    }
    return { key, n, withinBand: frac(within, n), down: frac(down, n), up: frac(up, n), ...(lowerBetter ? { improves: frac(down, n) } : {}) };
  };
  const primaryKeys = [...new Set([objectiveKey, "valRmse"].filter((k): k is string => k !== null && (keyCounts.get(k) ?? 0) > 0))];
  const goals = (run.goalMetrics ?? []).filter((g) => (keyCounts.get(g.name) ?? 0) > 0 && !primaryKeys.includes(g.name));
  const primary = [...primaryKeys.map((k) => movement(k, true)), ...goals.map((g) => movement(g.name, false, g.direction))];
  const goalNames = new Set(goals.map((g) => g.name));
  const other = [...keyCounts.entries()]
    .filter(([k, c]) => c >= half && !primaryKeys.includes(k) && !goalNames.has(k))
    .map(([k]) => k)
    .sort()
    .map((k) => movement(k, false));
  if (primary.length === 0) nullReasons["metricMovement.primary"] = "neither the objective key nor valRmse is recorded";

  // Repeated outcomes.
  const tol = REPEAT_REL_TOL;
  const withVal = versions
    .map((v) => ({ v, keys: Object.keys(v.metrics).filter((k) => k.startsWith("val")).sort() }))
    .filter((x) => x.keys.length > 0);
  let byMetricVector: ExploreStats["repeats"]["byMetricVector"] = null;
  if (withVal.length > 0) {
    const classes: Array<{ keys: string[]; metrics: Record<string, number> }> = [];
    let repeats = 0;
    for (const x of withVal) {
      const hit = classes.some((c) => c.keys.length === x.keys.length && c.keys.every((k, i) => k === x.keys[i]) && sameOutcome(c.metrics, x.v.metrics, c.keys, tol));
      if (hit) repeats++;
      else classes.push({ keys: x.keys, metrics: x.v.metrics });
    }
    byMetricVector = { n: withVal.length, repeats, distinct: classes.length, fraction: frac(repeats, withVal.length), relTol: tol };
  } else nullReasons["repeats.byMetricVector"] = "no version records a validation metric (key starting with val)";

  // Fit.
  const withSource = versions.filter((v) => v.source !== null);
  const fitCount = (sel: (v: VersionInput) => boolean | null): number => versions.filter((v) => sel(v) === true).length;
  // The loop's own record wins; the source decides for an attempt without one.
  const definedOf = (v: VersionInput): boolean | null => v.fit.defined ?? (v.source !== null ? sourceDefinesFit(v.source) : null);
  const fitKnown = versions.filter((v) => definedOf(v) !== null);
  let defines: number | null = null;
  if (fitKnown.length > 0) defines = fitKnown.filter((v) => definedOf(v) === true).length;
  else nullReasons["fit.defines"] = "no version source and no recorded fit definition";
  let executed: number | null = null;
  let effective: number | null = null;
  let inert: number | null = null;
  let unknown: number | null = null;
  let fromDigest: number | null = null;
  if (run.has.fitExecution) {
    executed = fitCount((v) => v.fit.executed);
    effective = fitCount((v) => (v.fit.executed ? v.fit.mutated : null));
    inert = versions.filter((v) => v.fit.executed === true && v.fit.mutated === false).length;
    unknown = versions.filter((v) => v.fit.executed === true && v.fit.mutated === null).length;
    fromDigest = versions.filter((v) => v.fit.executed === true && v.fit.fromDigest === true).length;
  } else {
    for (const k of ["executed", "effective", "inert", "unknown", "fromDigest"]) nullReasons[`fit.${k}`] = "the inputs record no fit execution (needs trace.jsonl eval.fitExecuted and eval.fitMutatedState)";
  }

  let effects: Record<string, number> | null = null;
  const withEffect = versions.filter((v) => typeof v.fitEffect === "string" && v.fitEffect.length > 0);
  if (withEffect.length > 0) {
    effects = {};
    for (const v of withEffect) effects[v.fitEffect!] = (effects[v.fitEffect!] ?? 0) + 1;
  } else nullReasons["fit.effects"] = "the run recorded no fit effect class per attempt";


  return {
    datasetId: run.datasetId,
    sources: run.sources,
    objectiveKey,
    attempts: versions.length,
    admitted: admitted.length,
    lineage: {
      roots,
      maxDepth: admitted.length > 0 ? Math.max(...depth.values()) : null,
      branchPoints: childCounts.filter((c) => c >= 2).length,
      leaves: childCounts.filter((c) => c === 0).length,
      maxChildren: childCounts[0] ?? 0,
      topChildCounts: childCounts.slice(0, 5),
      attemptsWithParent: withParent,
      distinctParents: parents.size,
      parentIsNewest: frac(isNewest, withParent),
      // Denominator: every attempt with a parent, as for `parentIsNewest`; an attempt with no
      // scored earlier version counts as a non-leader choice.
      parentIsLeader: objectiveKey === null || leaderComparable === 0 ? null : frac(isLeader, withParent),
      parentIsRoot: frac(isRoot, withParent),
    },
    changeKinds: { admitted: admittedKinds, all: allKinds },
    metricMovement: { edges: edges.length, primary, other },
    repeats: { byMetricVector },
    fit: { n: fitKnown.length, withSource: withSource.length, defines, executed, effective, inert, unknown, fromDigest, effects },
    nullReasons,
  };
}

