// The goal of one dataset, prepared before the search: the goal record and the optional metric
// files the user wrote in the application directory are copied into the run's problem directory,
// and the user's metrics are checked on training cases of the dataset.
//
// Trust: the metric code runs in the trusted evaluator (`autosim_eval goal-check`, then the eval
// parent); the search agents see each metric's name, title, description, unit and direction only.

import { spawn } from "node:child_process";
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

import { clipDiagnostic } from "../util/diagnostic.js";
import { evalPython, pyDir } from "../util/pythonPlane.js";
import {
  goalMetricsOf, metricFiles, problemDirSha256, readGoalFile, readGoalMetricFile, writeProblemDir,
  type GoalRecord, type GoalSource, type GoalState,
} from "./goal.js";

// ── the check ────────────────────────────────────────────────────────────────────────────────────

interface MetricCheck {
  ok: boolean;
  error: string | null;
  /** Training cases on which the truth gave the metric a value, and cases loaded. */
  definedCases?: number;
  cases?: number;
  readings?: Record<string, number | null>;
  finite?: boolean;
  identityNotWorseThanPersistence?: boolean | null;
  separatesTruth?: boolean | null;
  slowestCallSeconds?: number;
  withinBudget?: boolean;
}

export interface GoalCheckReport {
  ok: boolean;
  cases: number;
  metrics: Record<string, MetricCheck>;
  error: string | null;
}

/** A goal-check request (`python -m autosim_eval goal-check`). The case counts and the time budget
 *  per call are fixed by the evaluator (`check_request` in `py/autosim_eval/goal_metrics.py`). */
interface GoalCheckRequest {
  problemDir: string; accessCode: string; datasetId: string;
  /** The dataset's problem protocol; `predict` selects the check on training examples. */
  protocol?: unknown;
}

export interface GoalCheckClient {
  check(req: GoalCheckRequest): Promise<GoalCheckReport>;
}

/** `python -m autosim_eval goal-check`: the trusted evaluator runs the metric code on training cases. */
export class SubprocessGoalCheck implements GoalCheckClient {
  constructor(private readonly timeoutMs = 600_000) {}

  check(req: GoalCheckRequest): Promise<GoalCheckReport> {
    return autosimEvalJson<GoalCheckReport>("goal-check", req, this.timeoutMs);
  }
}

/** Run `python -m autosim_eval <command>` with a JSON request on stdin and parse its JSON stdout. */
function autosimEvalJson<T>(command: string, request: unknown, timeoutMs = 600_000): Promise<T> {
  return new Promise((resolvePromise, rejectPromise) => {
    const child = spawn(evalPython(), ["-m", "autosim_eval", command], { cwd: pyDir(), stdio: ["pipe", "pipe", "pipe"], detached: true });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      try { process.kill(-child.pid!, "SIGKILL"); } catch { child.kill("SIGKILL"); }
      rejectPromise(new Error(`autosim-eval ${command} timed out after ${timeoutMs}ms`));
    }, timeoutMs);
    child.stdout.on("data", (c) => { stdout += c.toString(); });
    child.stderr.on("data", (c) => { stderr += c.toString(); });
    child.on("error", (e) => { clearTimeout(timer); rejectPromise(new Error(`autosim-eval ${command} spawn failed: ${e.message}`)); });
    child.on("close", (code) => {
      clearTimeout(timer);
      if (code !== 0) { rejectPromise(new Error(`autosim-eval ${command} exited ${code}: ${clipDiagnostic(stderr)}`)); return; }
      try { resolvePromise(JSON.parse(stdout.trim()) as T); } catch (e) {
        rejectPromise(new Error(`autosim-eval ${command} returned no JSON: ${(e as Error).message}`));
      }
    });
    child.stdin.on("error", () => {});
    child.stdin.end(JSON.stringify(request));
  });
}

/** A failure reason per metric of a check report (empty when every metric passed). */
export function checkFailures(report: GoalCheckReport, names: readonly string[]): Record<string, string> {
  const out: Record<string, string> = {};
  for (const name of names) {
    const r = report.metrics[name];
    if (r?.ok) continue;
    if (!r) { out[name] = report.error ? `not checked: ${report.error}` : "not checked"; continue; }
    if (r.error) { out[name] = `raised or missing: ${r.error}`; continue; }
    const fmt = (v: number | null | undefined): string => (typeof v === "number" ? v.toPrecision(4) : "none");
    const readings = r.readings ?? {};
    const values = `identity ${fmt(readings.identity)}, persistence ${fmt(readings.persistence)}, frozen ${fmt(readings.frozen)}`;
    if (!r.finite) out[name] = `a value is not finite (${values})`;
    else if (!r.identityNotWorseThanPersistence) out[name] = `the truth scores worse than persistence in the metric's direction (${values})`;
    else if (!r.separatesTruth) out[name] = `the truth scores the same as a static prediction (${values})`;
    else if (!r.withinBudget) out[name] = `too slow: ${fmt(r.slowestCallSeconds)} s per call`;
    else out[name] = `failed (${values})`;
  }
  return out;
}

// ── one dataset ──────────────────────────────────────────────────────────────────────────────────

interface PrepareGoalOptions {
  datasetId: string;
  source: GoalSource;
  /** Absolute path of `<bundle>/problem/<datasetId>`. */
  problemDir: string;
  dataset: {
    accessCode: string;
    /** The dataset's problem protocol (null or absent: rollout). */
    protocol?: { kind: string; inputs?: string[]; outputs?: string[] } | null;
  };
  checker: GoalCheckClient;
}

/**
 * Prepare the goal of one dataset in its problem directory: copy the user's goal record and, when the
 * user wrote them, the metric definitions and functions, then check the metrics on training cases.
 * The user's metrics are the user's decision: the check never disables one; a failure is kept as a
 * warning on the metric (setup record, run.json goalNotes, summary.md).
 */
export async function prepareGoal(o: PrepareGoalOptions): Promise<GoalState> {
  const goal: GoalRecord = { ...readGoalFile(o.source.goalPath), datasetId: o.datasetId };
  let file = null;
  let warnings: Record<string, string> = {};
  let counts: GoalCheckReport["metrics"] = {};
  if (o.source.metricsDir) {
    const from = metricFiles(o.source.metricsDir);
    const to = metricFiles(o.problemDir);
    mkdirSync(dirname(to.json), { recursive: true });
    file = readGoalMetricFile(from.json); // refuse a malformed user file before the run
    copyFileSync(from.json, to.json);
    copyFileSync(from.py, to.py);
    let report: GoalCheckReport;
    try {
      report = await o.checker.check({
        problemDir: o.problemDir, accessCode: o.dataset.accessCode, datasetId: o.datasetId,
        ...(o.dataset.protocol?.kind === "predict" ? { protocol: o.dataset.protocol } : {}),
      });
    } catch (e) {
      report = { ok: false, cases: 0, metrics: {}, error: (e as Error).message };
    }
    const setupDir = join(o.problemDir, "setup");
    mkdirSync(setupDir, { recursive: true });
    writeFileSync(join(setupDir, "check.json"), JSON.stringify(report, null, 2) + "\n");
    warnings = checkFailures(report, file.metrics.filter((m) => !m.builtin).map((m) => m.name));
    counts = report.metrics;
  }
  const metricNames = file ? file.metrics.filter((m) => m.name !== "valRmse").map((m) => m.name) : [];
  const record: GoalRecord = { ...goal, metrics: metricNames };
  const files = metricFiles(o.problemDir);
  writeProblemDir(o.problemDir, record, file ? { file, module: readFileSync(files.py, "utf8") } : undefined);
  return {
    datasetId: o.datasetId,
    goal: record,
    metrics: file ? goalMetricsOf(file, warnings, counts) : [],
    origin: "application",
    originPath: o.source.goalPath,
    problemDir: o.problemDir,
    contentSha256: problemDirSha256(o.problemDir),
  };
}
