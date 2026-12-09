// The check of an application's own code before a run starts.
//
// `autosim run` and `autosim init` run the application's code once before the first iteration, and
// before a continuation (`--previous-kb`) copies the earlier KB: `python -m autosim_eval app-check`
// (`py/autosim_eval/app_checks.py`) loads each dataset's metric files, checks the arguments of its
// functions and runs them, with `objective(values)`, on the first training cases, and runs each view
// of its view file (`views/<dataset id>.py`, docs/views.md) once on those cases. An error stops
// the start with the file, the function, the error and the fix; a warning is printed and the run
// goes on. During a search the same mistakes would only leave notes in the evaluation messages: a
// metric hook that raises yields no values, and an objective that fails ranks every candidate last.
//
// Only runs that evaluate with the Python evaluator (`--eval subprocess`, the default) run the
// check, and only for datasets of a loaded application: the stub evaluator never runs application
// code. The check is one data plane call; other application code is checked by adding a check to
// `CHECKS` in `app_checks.py`.

import { spawn } from "node:child_process";

import { z } from "zod";

import { exportMetricSandbox } from "../goal/metricSandbox.js";
import { applicationCodeRunError, type RunError } from "../loop/runError.js";
import type { RunSpec } from "../protocol/runspec.js";
import type { SeedFile } from "../protocol/seed.js";
import { evalPython, pyDir } from "../util/pythonPlane.js";

const AppCheckProblem = z.object({
  severity: z.enum(["error", "warning"]),
  file: z.string(),
  function: z.string().nullable(),
  error: z.string(),
  fix: z.string(),
});
export type AppCheckProblem = z.infer<typeof AppCheckProblem>;

const AppCheckReport = z.object({
  datasets: z.array(z.object({
    datasetId: z.string(),
    /** The checks that applied to the dataset (for example `metrics`). */
    checked: z.array(z.string()),
    problems: z.array(AppCheckProblem),
  })),
});
export type AppCheckReport = z.infer<typeof AppCheckReport>;

/** One dataset of a check request. */
export interface AppCheckDataset {
  datasetId: string;
  accessCode: string;
  fieldNames: string[];
  nScoredFields?: number;
}

/** Runs the check of a request and returns its report. */
export type AppCheckRunner = (datasets: readonly AppCheckDataset[]) => Promise<AppCheckReport>;

/** The run's datasets that a loaded application registers, as check request entries. */
export function applicationDatasets(seed: SeedFile, spec: RunSpec): AppCheckDataset[] {
  const fromApps = new Set((seed.applications ?? []).flatMap((a) => a.datasets));
  return spec.datasets.flatMap(({ id }) => {
    const d = seed.datasets.find((s) => s.id === id);
    if (!d || !fromApps.has(id)) return [];
    const n = spec.nScoredFieldsBy?.[id];
    return [{ datasetId: id, accessCode: d.accessCode, fieldNames: d.fieldNames, ...(n !== undefined ? { nScoredFields: n } : {}) }];
  });
}

/** `python -m autosim_eval app-check` with the environment of the run's evaluator (the metric
 *  sandbox on, as `exportMetricSandbox` sets it for the run). */
export function subprocessAppCheck(timeoutMs = 600_000): AppCheckRunner {
  return (datasets) => new Promise((resolvePromise, rejectPromise) => {
    const env = { ...process.env };
    exportMetricSandbox(env);
    const child = spawn(evalPython(), ["-m", "autosim_eval", "app-check"], {
      cwd: pyDir(), env, stdio: ["pipe", "pipe", "pipe"], detached: true,
    });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      try { process.kill(-child.pid!, "SIGKILL"); } catch { child.kill("SIGKILL"); }
      rejectPromise(new Error(`the check of the application code timed out after ${timeoutMs / 1000} s`));
    }, timeoutMs);
    child.stdout.on("data", (c) => { stdout += c.toString(); });
    child.stderr.on("data", (c) => { stderr += c.toString(); });
    child.on("error", (e) => {
      clearTimeout(timer);
      rejectPromise(new Error(`the check of the application code could not start ${evalPython()}: ${e.message}`));
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      const tail = stderr.trim().split("\n").slice(-5).join("\n");
      if (code !== 0) {
        rejectPromise(new Error(`the check of the application code failed (exit ${code}): ${tail}`));
        return;
      }
      try {
        resolvePromise(AppCheckReport.parse(JSON.parse(stdout.trim())));
      } catch (e) {
        rejectPromise(new Error(`the check of the application code returned no report: ${(e as Error).message}`));
      }
    });
    child.stdin.on("error", () => {});
    child.stdin.end(JSON.stringify({ datasets }));
  });
}

/** One problem as printed: `<file>, function <name>: <error>` and its fix. */
function problemText(p: AppCheckProblem): string {
  const where = [p.file, p.function ? `function ${p.function}` : ""].filter(Boolean).join(", ");
  return `${where ? `${where}: ` : ""}${p.error}`;
}

/** The refusal of a run whose application code has errors. */
export class ApplicationCodeError extends Error {
  constructor(readonly problems: readonly (AppCheckProblem & { datasetId: string })[], readonly continuation: boolean) {
    const datasets = [...new Set(problems.map((p) => p.datasetId))].join(", ");
    const lines = problems.flatMap((p) => [`  - ${p.datasetId}: ${problemText(p)}`, `    fix: ${p.fix}`]);
    super(
      `the application code of ${datasets} has ${problems.length} error(s), found by the check before the run starts:\n` +
      `${lines.join("\n")}\n` +
      `No iteration ran${continuation ? " and the earlier run's KB was not copied" : ""}. ` +
      "Correct the files and start the run again with the same command.",
    );
    this.name = "ApplicationCodeError";
  }

  /** The refusal as a run error (`loop/runError.ts`), which the CLI prints without a stack. */
  runError(): RunError {
    return applicationCodeRunError(this.problems, this.continuation);
  }
}

/**
 * Check the application code of the run's datasets before anything of the run is written. Prints
 * one line per checked dataset and per warning; throws `ApplicationCodeError` on an error. Does
 * nothing (and starts no process) when no dataset of the run comes from a loaded application.
 */
export async function checkApplicationCode(
  seed: SeedFile, spec: RunSpec, write: (line: string) => void, run: AppCheckRunner = subprocessAppCheck(),
): Promise<void> {
  const datasets = applicationDatasets(seed, spec);
  if (!datasets.length) return;
  const report = await run(datasets);
  const errors: (AppCheckProblem & { datasetId: string })[] = [];
  for (const entry of report.datasets) {
    for (const p of entry.problems) {
      if (p.severity === "error") errors.push({ ...p, datasetId: entry.datasetId });
      else write(`[check] warning: ${entry.datasetId}: ${problemText(p)}; fix: ${p.fix}\n`);
    }
    const failed = entry.problems.filter((p) => p.severity === "error").length;
    if (entry.checked.length) {
      write(`[check] ${entry.datasetId}: ${entry.checked.join(", ")} checked before the run, ${failed ? `${failed} error(s)` : "no error"}\n`);
    }
  }
  if (errors.length) throw new ApplicationCodeError(errors, Boolean(spec.previousKb));
}
