// A continuation (`--previous-kb`) after the application files changed.
//
// The copied KB holds the earlier run's dataset rows and versions. The continuation keeps the
// versions (code, write-ups, lineage, journal) and brings the rest up to date with the current
// application files:
//  - the dataset's description, rubric, reference sources and interface contract are replaced by
//    those of the current seed when they changed (the description is compared with the earlier run's
//    seed, because the selection call rewrites the stored description during a run);
//  - when the scoring definition changed (metric definitions, metric code, scored channels, goal), or
//    the earlier run did not record it, every earlier version of the dataset is evaluated again on
//    the validation split under the current definition, so its metric values and selection score
//    compare with those of the new versions. No agent call is made.
// A continuation whose data changed (access code, fields, horizon ceiling) is refused before
// anything else is written: the earlier scores and programs would refer to other data.

import { createHash } from "node:crypto";
import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

import type { KB } from "../../kb/store.js";
import type { EvalClient } from "../../eval/client.js";
import type { EvalResponse } from "../../protocol/evalProtocol.js";
import type { RunSpec } from "../../protocol/runspec.js";
import { SeedFile, type SeedDataset } from "../../protocol/seed.js";
import { forecastSkillMetrics } from "../../analysis/forecastSkill.js";
import { datasetDefaultMetric } from "../../config/defaultMetric.js";
import { readGoalState, type GoalState } from "../../goal/goal.js";
import { evalObjective, reEvalSplits } from "../../loop/discovery.js";
import { deliversStaticFields } from "../../loop/staticFields.js";

/** The seed file `autosim run --app` writes beside the KB of a run. */
const RUN_SEED_FILE = "application-seed.json";
/** KB meta key of the fingerprints of a dataset's definition at the start of the KB's latest run
 *  (`DefinitionFingerprint`): what a later continuation compares the application files with. */
export const definitionMetaKey = (datasetId: string): string => `autosim.definition.${datasetId}`;
/** The objective score of an earlier version that no longer runs under the current definition: the
 *  scorer's sentinel for a missing metric value, so it is never the reported version. */
const RESCORE_FAILED_SCORE = 1e6;

/** What a continuation refreshed for one dataset. */
export interface ContinuationRefresh {
  datasetId: string;
  /** The application directory the definition came from ("" for a seed without applications). */
  appDir: string;
  /** Refreshed parts, in display order: description, rubric, references, interface contract. */
  refreshed: string[];
}

/** The seed the earlier run was started from (`application-seed.json` beside its KB), if any. */
export function previousRunSeed(previousKb: string): SeedFile | null {
  const path = resolve(previousKb);
  const dir = existsSync(path) && statSync(path).isDirectory() ? path : dirname(path);
  const file = join(dir, RUN_SEED_FILE);
  if (!existsSync(file)) return null;
  try { return SeedFile.parse(JSON.parse(readFileSync(file, "utf8"))); } catch { return null; }
}

const same = (a: unknown, b: unknown): boolean => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);

/** The refusal of a continuation whose data changed. */
export function continuationDataChangedMessage(datasetId: string, changed: readonly string[]): string {
  return `previous_kb: the data of ${datasetId} changed since the earlier run (${changed.join(", ")}). ` +
    "The earlier versions were fitted and scored on other data, so the run stops here. Restore the " +
    "earlier data definition, or start a new run without --previous-kb.";
}

/**
 * Bring the dataset rows of a continuation up to date with the current seed, before the run writes
 * anything else. Refuses (throws) when the data of a dataset changed. Datasets absent from the KB
 * are left to the seeding step.
 */
export function refreshContinuedDatasets(
  kb: KB, seed: SeedFile, spec: RunSpec, previousSeed: SeedFile | null,
): ContinuationRefresh[] {
  const out: ContinuationRefresh[] = [];
  for (const { id } of spec.datasets) {
    const stored = kb.getDataset(id);
    const current = seed.datasets.find((d) => d.id === id);
    if (!stored || !current) continue;
    const changed: string[] = [];
    if (stored.accessCode.trim() !== current.accessCode.trim()) changed.push("access code: data location, split or horizon");
    if (!same(stored.fieldNames, current.fieldNames)) changed.push(`fields ${stored.fieldNames.join(",")} -> ${current.fieldNames.join(",")}`);
    if (!same(stored.staticFieldNames, current.staticFieldNames)) changed.push("static fields");
    if (!same(stored.maxHorizon, current.maxHorizon)) changed.push("trajectory length (horizon ceiling)");
    const recordedData = storedDefinition(kb, id)?.data;
    const data = dataFingerprint(seed, id);
    if (recordedData && data && recordedData !== data) changed.push("data file or split (split manifest)");
    if (changed.length) throw new Error(continuationDataChangedMessage(id, changed));
  }
  for (const { id } of spec.datasets) {
    const stored = kb.getDataset(id);
    const current = seed.datasets.find((d) => d.id === id);
    if (!stored || !current) continue;
    const earlier: SeedDataset | undefined = previousSeed?.datasets.find((d) => d.id === id);
    const recorded = storedDefinition(kb, id);
    const refreshed: string[] = [];
    const patch: Parameters<KB["refreshDatasetDefinition"]>[1] = {};
    // The stored description is the selection call's restatement during the earlier run, so the
    // file's text is compared with what the earlier run started from: its recorded fingerprint, else
    // its seed file, else the stored description.
    const descriptionChanged = recorded ? recorded.description !== descriptionFingerprint(current.description)
      : earlier ? !same(earlier.description, current.description)
      : !same(stored.description, current.description);
    if (descriptionChanged && current.description) { patch.description = current.description; refreshed.push("description"); }
    if (!same(stored.rubric, current.rubric)) { patch.rubric = current.rubric; refreshed.push("rubric"); }
    const references = current.references.map((r) => ({ code: r.runCode, source: r.source, notes: r.notes }));
    if (!same(stored.references, references)) { patch.references = references; refreshed.push("references"); }
    if (!same(stored.promptContract, current.promptContract)) { patch.promptContract = current.promptContract; refreshed.push("interface contract"); }
    if (refreshed.length) kb.refreshDatasetDefinition(id, patch);
    const app = (seed.applications ?? []).find((a) => a.datasets.includes(id));
    out.push({ datasetId: id, appDir: app?.dir ?? "", refreshed });
  }
  return out;
}

/** Fingerprints of a dataset's definition: the description of its application files, what scores
 *  its versions (the problem's metric definitions and code with the scored channels), and the goal
 *  (`goalFingerprint`). */
interface DefinitionFingerprint { description: string | null; metrics: string; goal: string | null; data?: string | null }

/** The fingerprint of a dataset's data and split: the data digest, split digest, windows and horizons
 *  of its split manifest (`<app dir>/data/<id>/split_manifest.json`, written by `autosim problem
 *  new`). Null for a dataset without one: its access code carries the data definition. */
export function dataFingerprint(seed: SeedFile | null, datasetId: string): string | null {
  const app = (seed?.applications ?? []).find((a) => a.datasets.includes(datasetId));
  if (!app) return null;
  const candidates = [join(app.dir, "data", datasetId, "split_manifest.json")];
  const root = app.datasetRoots[datasetId];
  if (root) candidates.push(join(root, "split_manifest.json"));
  const file = candidates.find((f) => existsSync(f));
  if (!file) return null;
  try {
    const m = JSON.parse(readFileSync(file, "utf8")) as Record<string, unknown>;
    const data = (m.data ?? {}) as Record<string, unknown>;
    return sha256(JSON.stringify({
      data: data.sha256 ?? null, split: m.splitSha256 ?? null, windows: m.windows ?? null,
      windowInput: m.windowInput ?? null, horizons: m.horizons ?? null,
    }));
  } catch {
    return null;
  }
}

function sha256(text: string): string {
  return createHash("sha256").update(text).digest("hex");
}

function descriptionFingerprint(description: string | null | undefined): string | null {
  return description ? sha256(description) : null;
}

/** The definition fingerprint of a dataset under the current seed and goals (after the goals are prepared). */
export function definitionFingerprint(kb: KB, seed: SeedFile | null, spec: RunSpec, datasetId: string): DefinitionFingerprint {
  const app = (seed?.applications ?? []).find((a) => a.metricDefinitions?.[datasetId]);
  const defs = app?.metricDefinitions?.[datasetId];
  const code = app && defs ? join(app.dir, "metrics", `${defs.kind}.py`) : "";
  const metrics = sha256(JSON.stringify({
    definitions: defs ?? null,
    code: code && existsSync(code) ? readFileSync(code, "utf8") : null,
    nScoredFields: spec.nScoredFieldsBy?.[datasetId] ?? null,
  }));
  const description = descriptionFingerprint(seed?.datasets.find((d) => d.id === datasetId)?.description);
  return {
    description, metrics, goal: goalFingerprint(readGoalState((k) => kb.getMeta(k), datasetId)),
    data: dataFingerprint(seed, datasetId),
  };
}

/** The fingerprint of a goal: its record, its metric definitions and its metric code (null without a
 *  goal). The problem directory digest is not used: it also covers the check report of the run. */
export function goalFingerprint(state: GoalState | null): string | null {
  if (!state) return null;
  const code = join(state.problemDir, "metrics", "goal.py");
  return sha256(JSON.stringify({
    goal: state.goal,
    metrics: state.metrics.map((m) => [m.name, m.title, m.description, m.unit, m.direction, m.builtin ?? false]),
    code: existsSync(code) ? readFileSync(code, "utf8") : null,
  }));
}

/** The recorded definition fingerprint of a dataset (null: the KB's run did not record one). */
export function storedDefinition(kb: KB, datasetId: string): DefinitionFingerprint | null {
  const raw = kb.getMeta(definitionMetaKey(datasetId));
  if (!raw) return null;
  try {
    const v = JSON.parse(raw) as Partial<DefinitionFingerprint>;
    if (typeof v.metrics !== "string") return null;
    const text = (x: unknown) => (typeof x === "string" ? x : null);
    return { description: text(v.description), metrics: v.metrics, goal: text(v.goal), data: text(v.data) };
  } catch { return null; }
}

/** The metric patch of an earlier version from its evaluation under the current definition. */
export function rescoredMetrics(ev: EvalResponse): { patch: Record<string, number>; clear: string[] } {
  const patch: Record<string, number> = {};
  const clear: string[] = [];
  const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
  const ok = ev.ran && finite(ev.valRmse);
  if (finite(ev.valRmse)) patch.valRmse = ev.valRmse;
  if (finite(ev.objectiveScore)) patch.objectiveScore = ev.objectiveScore;
  else if (ok) clear.push("objectiveScore");
  if (!ok) patch.objectiveScore = RESCORE_FAILED_SCORE;
  const skill = ev.valForecastSkill ?? {};
  Object.assign(patch, forecastSkillMetrics(skill));
  for (const [k, v] of Object.entries(skill)) if (!finite(v)) clear.push(k);
  for (const [field, v] of Object.entries(ev.valRmsePerChannel ?? {})) {
    if (finite(v)) patch[`valRmsePerChannel::${field}`] = v;
  }
  return { patch, clear };
}

/**
 * Evaluate every earlier version of `datasetId` again on the validation split under the current
 * definition (CPU, no agent call) and replace its validation metrics and selection score. The values
 * of metrics the current definition no longer has (`staleKeys`) are removed. Returns the number of
 * versions evaluated and the number that no longer run.
 */
export async function rescoreEarlierVersions(
  kb: KB, evalClient: EvalClient, spec: RunSpec, datasetId: string, staleKeys: readonly string[] = [],
): Promise<{ rescored: number; failed: number }> {
  const dataset = kb.getDataset(datasetId);
  if (!dataset) return { rescored: 0, failed: 0 };
  const comparisonCode = kb.getMeta("comparisonCode") ?? "";
  const nScoredFields = spec.nScoredFieldsBy?.[datasetId];
  let rescored = 0;
  let failed = 0;
  for (const sim of kb.listSimulations({ datasetId })) {
    let ev: EvalResponse | null = null;
    try {
      ev = await evalClient.evaluate({
        simulationId: sim.id, datasetId, runCode: sim.runCode, language: sim.language,
        capabilityBundle: sim.capabilityBundle ?? undefined,
        usedCapabilities: sim.capabilityUses ?? [],
        accessCode: dataset.accessCode, comparisonCode, fieldNames: dataset.fieldNames,
        staticFieldNames: dataset.staticFieldNames, exposeStaticFields: deliversStaticFields(dataset),
        splits: reEvalSplits(sim.runCode, sim.capabilityBundle), fit: true, feedback: false,
        objective: evalObjective(),
        ...(nScoredFields !== undefined ? { nScoredFields } : {}),
      });
    } catch {
      ev = null;
    }
    if (ev) {
      const { patch, clear } = rescoredMetrics(ev);
      kb.updateSimulationMetrics(sim.id, patch, [...clear, ...staleKeys.filter((k) => !(k in patch))]);
      if (!(ev.ran && typeof ev.valRmse === "number" && Number.isFinite(ev.valRmse))) failed += 1;
    } else {
      kb.updateSimulationMetrics(sim.id, { objectiveScore: RESCORE_FAILED_SCORE }, staleKeys);
      failed += 1;
    }
    rescored += 1;
  }
  return { rescored, failed };
}

/** The stderr line of a continued dataset. */
export function continuationLine(
  r: ContinuationRefresh, scoring: string[], rescore: { rescored: number; failed: number } | null,
): string {
  const parts = [...r.refreshed, ...scoring];
  const from = r.appDir ? ` from ${r.appDir}` : "";
  const head = parts.length
    ? `previous_kb: refreshed definition of ${r.datasetId}${from} (${parts.join(", ")})`
    : `previous_kb: definition of ${r.datasetId}${from} unchanged`;
  const tail = rescore
    ? `; ${rescore.rescored} earlier versions re-scored${rescore.failed ? ` (${rescore.failed} failed under the current definition, objectiveScore 1e6)` : ""}`
    : "; earlier versions keep their scores";
  return head + tail;
}

/** The metric keys of a dataset's problem definition and goal: its metric names other than the
 *  builtin `valRmse`. */
export function definitionMetricKeys(seed: SeedFile | null, goal: GoalState | null, datasetId: string): string[] {
  const defs = (seed?.applications ?? []).find((a) => a.metricDefinitions?.[datasetId])?.metricDefinitions?.[datasetId];
  const names = [...(defs?.metrics ?? []).map((m) => m.name), ...(goal?.metrics ?? []).map((m) => m.name)];
  return [...new Set(names)].filter((n) => n !== "valRmse" && /^val[A-Z_]/.test(n));
}

/** KB meta key of the continuation events of a KB: a JSON array, oldest first. The array is copied
 *  with the KB, so a KB continued several times holds the boundary of every continuation. */
export const CONTINUATIONS_META = "autosim.continuations";

/** What changed for one dataset at a continuation, for viewers that draw the boundary between the
 *  earlier versions and the new ones (`run.json` `continuation` and KB meta `autosim.continuations`).
 *  No prompt reads it. */
export type ContinuationDatasetEvent = {
  datasetId: string;
  /** The index, counted from 0 over every run of the KB, of this run's first iteration on the dataset:
   *  the number of attempts the copied KB records for it (exploration marks). */
  fromIteration: number;
  /** The ids of the dataset's versions before the boundary. */
  earlierVersions: string[];
  /** The refreshed parts, as on the stderr line: description, rubric, references, interface contract,
   *  goal, metrics (empty when the definition is unchanged). */
  refreshed: string[];
  /** Names of the problem's metrics (the metric display file) in the earlier and the current seed;
   *  `previous` is null when the earlier run left no seed. */
  metricKeys: { previous: string[] | null; current: string[] };
  /** Names of the goal metrics before and after the continuation prepared the goal. */
  goalMetricKeys: { previous: string[]; current: string[] };
  /** The metric a viewer shows by default, in the earlier seed (null without one) and now. */
  defaultMetric: { previous: string | null; current: string };
  /** Earlier versions evaluated again under the current definition (null when they kept their scores). */
  rescored: { versions: number; failed: number } | null;
};

/** One continuation (`--previous-kb`): the run that continued, the KB it copied, and per dataset what
 *  changed. */
export type ContinuationEvent = {
  schema: "autosim-continuation/1";
  runId: string;
  previousKb: string;
  at: string;
  datasets: ContinuationDatasetEvent[];
};

/** The metric names of a dataset's problem definition in a seed: its `metrics` entries other than
 *  `valRmse`. */
function problemMetricKeys(seed: SeedFile, datasetId: string): string[] {
  const defs = (seed.applications ?? []).find((a) => a.metricDefinitions?.[datasetId])?.metricDefinitions?.[datasetId];
  return (defs?.metrics ?? []).map((m) => m.name).filter((n) => n !== "valRmse");
}

/** The continuation event of one continued dataset, after its earlier versions were scored again
 *  (or kept their scores). */
export function continuationDatasetEvent(
  kb: KB, r: ContinuationRefresh,
  o: {
    scoring: readonly string[]; rescore: { rescored: number; failed: number } | null;
    previousSeed: SeedFile | null; seed: SeedFile | null;
    previousGoal: GoalState | null; goal: GoalState | null;
  },
): ContinuationDatasetEvent {
  const id = r.datasetId;
  const goalKeys = (g: GoalState | null) => (g?.metrics ?? []).map((m) => m.name);
  return {
    datasetId: id,
    fromIteration: kb.listExplorationMarks({ datasetId: id }).length,
    earlierVersions: kb.listSimulations({ datasetId: id }).map((s) => s.id),
    refreshed: [...r.refreshed, ...o.scoring],
    metricKeys: { previous: o.previousSeed ? problemMetricKeys(o.previousSeed, id) : null, current: o.seed ? problemMetricKeys(o.seed, id) : [] },
    goalMetricKeys: { previous: goalKeys(o.previousGoal), current: goalKeys(o.goal) },
    defaultMetric: {
      previous: o.previousSeed ? datasetDefaultMetric(o.previousSeed, id).metric : null,
      current: datasetDefaultMetric(o.seed, id).metric,
    },
    rescored: o.rescore ? { versions: o.rescore.rescored, failed: o.rescore.failed } : null,
  };
}

/** Record a continuation: append its event to the KB's continuation events and return it for run.json. */
export function recordContinuation(
  kb: KB, spec: RunSpec, datasets: ContinuationDatasetEvent[], at: Date = new Date(),
): ContinuationEvent {
  const event: ContinuationEvent = {
    schema: "autosim-continuation/1", runId: spec.id, previousKb: resolve(spec.previousKb ?? ""), at: at.toISOString(), datasets,
  };
  let earlier: unknown[] = [];
  try {
    const parsed = JSON.parse(kb.getMeta(CONTINUATIONS_META) ?? "[]") as unknown;
    if (Array.isArray(parsed)) earlier = parsed;
  } catch { /* an unreadable record is replaced */ }
  kb.setMeta(CONTINUATIONS_META, JSON.stringify([...earlier, event]));
  return event;
}
