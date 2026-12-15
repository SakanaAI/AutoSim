// The scientific goal of a problem and the goal metrics that measure it. The user supplies a goal
// in the application directory (`goals/<dataset id>.json`, or `goals/<dataset id>/goal.json` with
// optional metric files); a dataset without one is searched without a goal.
//
// A goal record states the scientific question a search on one dataset is for, the hypothesis the
// problem tests, and what a program that answers it must show. Its metrics are domain metrics in
// the schema `autosim-metrics/1` (the format of an application's problem-defined metrics,
// `config/application.ts` `ProblemMetric`), computed by the trusted eval parent beside RMSE
// (`py/autosim_eval/goal_metrics.py`). RMSE stays computed and shown; no scalar objective is formed.
//
// Every run with a goal keeps one problem directory per dataset inside its bundle:
//
//   <bundle>/problem/<dataset id>/goal.json          the goal record (schema autosim-goal/1)
//   <bundle>/problem/<dataset id>/metrics/goal.json  the metric definitions (autosim-metrics/1)
//   <bundle>/problem/<dataset id>/metrics/goal.py    one function per metric
//   <bundle>/problem/<dataset id>/setup/check.json   the check of the user's metrics on training cases
//
// The run exports `AUTOSIM_INTERNAL_PROBLEM_ROOT=<bundle>/problem` for the evaluator. The directory is hidden
// from the candidate child and from every agent call, and the variable is withheld from both; the
// search prompts show each metric's name, title, description, unit and direction only.

import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

import { z } from "zod";

import { applicationContentSha256, applicationDirs, ProblemMetric } from "../config/application.js";

const GOAL_SCHEMA = "autosim-goal/1";
const METRICS_SCHEMA = "autosim-metrics/1";
/** Exported by the run for the evaluator; withheld from agents and the candidate child. */
export const PROBLEM_ROOT_ENV = "AUTOSIM_INTERNAL_PROBLEM_ROOT";
/** The problem root's directory name inside a run bundle. */
export const PROBLEM_DIR = "problem";
const GOAL_FILE = "goal.json";
/** The metric kind of a goal: `metrics/goal.json` and `metrics/goal.py`. */
const GOAL_KIND = "goal";

/** The goal record of one problem (`goal.json`). */
export const GoalRecord = z.object({
  schema: z.literal(GOAL_SCHEMA).default(GOAL_SCHEMA),
  datasetId: z.string().optional(),
  /** The scientific question about the system that the search is for. */
  question: z.string().trim().min(1),
  /** The hypothesis the problem tests, as a statement a program can confirm or refute. */
  hypothesis: z.string().trim().min(1),
  /** Observable criteria: what a program that answers the question must show. */
  criteria: z.array(z.string().trim().min(1)).min(1),
  /** Names of the goal metrics that measure it (filled after the check). */
  metrics: z.array(z.string()).default([]),
  notes: z.string().optional(),
});
export type GoalRecord = z.infer<typeof GoalRecord>;

/** The metric file of a goal (`metrics/goal.json`). `penalties` is not read for a goal. */
const GoalMetricFile = z.object({
  schema: z.string().default(METRICS_SCHEMA),
  metrics: z.array(ProblemMetric),
});
export type GoalMetricFile = z.infer<typeof GoalMetricFile>;

/** A goal metric as the prompts and the reports show it. */
export interface GoalMetric {
  name: string;
  title: string;
  description: string;
  unit: string;
  /** `none` only for a builtin entry: a reported value with no better end. */
  direction: "lower" | "higher" | "none";
  /** A metric the goal file names but does not compute (`builtin: true`): a value the framework or
   *  the application stores on a version, for example a refit comparison (`refit_metrics`). */
  builtin?: boolean;
  /** A user's metric that failed the check on training cases and stays in the goal: what the check found. */
  warning?: string;
  /** Training cases on which the truth gave the metric a value, and cases the check loaded. */
  definedCases?: number;
  checkCases?: number;
}

/** Everything a run records about the goal of one dataset (KB meta, run.json, summary). */
export interface GoalState {
  datasetId: string;
  goal: GoalRecord;
  /** The goal's own metrics (builtin entries such as `valRmse` are not listed). */
  metrics: GoalMetric[];
  /** Where the goal came from: the application directory. */
  origin: "application";
  /** The goal file in the application directory. */
  originPath: string;
  /** Absolute path of the problem directory. */
  problemDir: string;
  /** SHA-256 of the problem directory (the application content digest, `docs/applications.md`). */
  contentSha256: string;
}

/** The KB meta key of a dataset's goal state. */
export const goalMetaKey = (datasetId: string): string => `autosim.goal.${datasetId}`;
/** The KB meta key of the run's goal notes: datasets that asked for a goal and run without one. */
export const GOAL_NOTES_META = "autosim.goal.notes";

const problemRoot = (bundleDir: string): string => resolve(bundleDir, PROBLEM_DIR);
export const problemDirFor = (bundleDir: string, datasetId: string): string => join(problemRoot(bundleDir), datasetId);
export const metricFiles = (dir: string): { json: string; py: string } => ({
  json: join(dir, "metrics", `${GOAL_KIND}.json`), py: join(dir, "metrics", `${GOAL_KIND}.py`),
});

/** Where a dataset's goal is: the goal file and, when the user wrote them, the directory that holds
 *  `metrics/goal.json` and `metrics/goal.py`. */
export interface GoalSource {
  goalPath: string;
  metricsDir?: string;
}

function isFile(p: string): boolean {
  try { return statSync(p).isFile(); } catch { return false; }
}

/** A goal file and its optional metric files under a directory that holds `goal.json`. */
function fromProblemDir(dir: string): { goalPath: string; metricsDir?: string } | null {
  const goalPath = join(dir, GOAL_FILE);
  if (!isFile(goalPath)) return null;
  const files = metricFiles(dir);
  return { goalPath, ...(isFile(files.json) && isFile(files.py) ? { metricsDir: dir } : {}) };
}

/** The goal of one dataset: `<app dir>/goals/<id>.json`, or `<app dir>/goals/<id>/goal.json` (with
 *  optional `metrics/goal.json` and `metrics/goal.py`), of the first loaded application that has
 *  one. Null: the dataset is searched without a goal. */
export function resolveGoalSource(datasetId: string, appDirs: readonly string[] = applicationDirs()): GoalSource | null {
  for (const app of appDirs) {
    const file = join(app, "goals", `${datasetId}.json`);
    if (isFile(file)) return { goalPath: file };
    const dir = fromProblemDir(join(app, "goals", datasetId));
    if (dir) return dir;
  }
  return null;
}

/** Parse a goal file. Throws with the file name on a malformed record. */
export function readGoalFile(path: string): GoalRecord {
  const parsed = GoalRecord.safeParse(JSON.parse(readFileSync(path, "utf8")));
  if (!parsed.success) {
    throw new Error(`${path}: not a goal record (${GOAL_SCHEMA}): ${parsed.error.issues.map((i) => `${i.path.join(".") || "record"}: ${i.message}`).join("; ")}`);
  }
  return parsed.data;
}

/** Parse a goal metric file. Throws on a malformed file. */
export function readGoalMetricFile(path: string): GoalMetricFile {
  const parsed = GoalMetricFile.safeParse(JSON.parse(readFileSync(path, "utf8")));
  if (!parsed.success) {
    throw new Error(`${path}: not a metric file (${METRICS_SCHEMA}): ${parsed.error.issues.map((i) => `${i.path.join(".") || "file"}: ${i.message}`).join("; ")}`);
  }
  return parsed.data;
}

/** Write the metric file and the module of a problem directory. */
function writeMetricFiles(dir: string, file: GoalMetricFile, module: string): void {
  const files = metricFiles(dir);
  mkdirSync(join(dir, "metrics"), { recursive: true });
  writeFileSync(files.json, JSON.stringify(file, null, 2) + "\n");
  writeFileSync(files.py, module.endsWith("\n") ? module : module + "\n");
}

/** Write the goal record (and, when given, the metric files) of a problem directory. The
 *  evaluator reads a problem directory only once its `goal.json` exists. */
export function writeProblemDir(
  dir: string, goal: GoalRecord, metrics?: { file: GoalMetricFile; module: string },
): void {
  mkdirSync(dir, { recursive: true });
  if (metrics) writeMetricFiles(dir, metrics.file, metrics.module);
  writeFileSync(join(dir, GOAL_FILE), JSON.stringify(goal, null, 2) + "\n");
}

/** SHA-256 of a problem directory, over the same file walk as an application directory. */
export function problemDirSha256(dir: string): string {
  return applicationContentSha256(dir);
}

/** The prompt view of a metric file's entries: its own metrics, and the builtin entries other than
 *  `valRmse` (values stored by the framework or the application, shown beside the goal metrics). */
export function goalMetricsOf(
  file: GoalMetricFile, warnings: Record<string, string> = {},
  counts: Record<string, { definedCases?: number; cases?: number }> = {},
): GoalMetric[] {
  return file.metrics.filter((m) => !m.builtin || m.name !== "valRmse").map((m) => ({
    name: m.name, title: m.title, description: m.description, unit: m.unit, direction: m.direction,
    ...(warnings[m.name] ? { warning: warnings[m.name] } : {}),
    ...(m.builtin ? { builtin: true } : {}),
    ...(typeof counts[m.name]?.definedCases === "number" ? { definedCases: counts[m.name]!.definedCases } : {}),
    ...(typeof counts[m.name]?.cases === "number" ? { checkCases: counts[m.name]!.cases } : {}),
  }));
}

/** A goal state as stored in the KB, or null when the dataset has none (or it does not parse). */
export function readGoalState(getMeta: (key: string) => string | null, datasetId: string): GoalState | null {
  const raw = getMeta(goalMetaKey(datasetId));
  if (!raw) return null;
  try { return JSON.parse(raw) as GoalState; } catch { return null; }
}

// ── the goals of this process ────────────────────────────────────────────────────────────────────
//
// Set once by `autosim run` / `init` / `iter` after the goals are prepared or read back from the KB,
// and read by the loop at its prompt call sites. Empty in every run without a goal, so every prompt
// renders exactly as without this module.

const active = new Map<string, GoalState>();

export function setActiveGoals(states: readonly GoalState[]): void {
  active.clear();
  for (const s of states) active.set(s.datasetId, s);
}

export function activeGoal(datasetId: string): GoalState | undefined {
  return active.get(datasetId);
}

export function clearActiveGoals(): void {
  active.clear();
}

/** Point the evaluator at the problem root when it exists (`AUTOSIM_INTERNAL_PROBLEM_ROOT`). */
export function exportProblemRoot(bundleDir: string, env: NodeJS.ProcessEnv = process.env): string | null {
  const root = problemRoot(bundleDir);
  if (!existsSync(root)) return null;
  env[PROBLEM_ROOT_ENV] = root;
  return root;
}
