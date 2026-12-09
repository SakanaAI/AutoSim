// Where the evaluator runs problem-defined and goal metric functions (`py/autosim_eval/metric_sandbox.py`):
// every call of them in a worker process under bubblewrap (no network, no write outside its scratch
// directory, no dataset roots, no credentials); without bubblewrap in the evaluator parent.

import { spawnSync } from "node:child_process";
import { bwrapAvailable } from "../analysis/agentSandbox.js";
import { evalPython, pyDir } from "../util/pythonPlane.js";

/** Start one metric worker as an evaluation does (`python -m autosim_eval metric-preflight`) and report
 *  whether it answered, with the worker's error text otherwise (for example a scratch directory it
 *  cannot enter). Run before the first agent call of a run. */
export function metricWorkerPreflight(
  python: string = evalPython(),
): { ok: boolean; error?: string } {
  const r = spawnSync(python, ["-m", "autosim_eval", "metric-preflight"], { cwd: pyDir(), encoding: "utf8", timeout: 180_000 });
  const line = (r.stdout ?? "").trim().split("\n").pop() ?? "";
  try {
    const report = JSON.parse(line) as { ok?: boolean; error?: string };
    return report.ok ? { ok: true } : { ok: false, error: report.error ?? "metric worker start-up check failed" };
  } catch {
    return { ok: false, error: `metric worker start-up check gave no report (exit ${r.status ?? r.signal}): ${(r.stderr ?? "").slice(-400)}` };
  }
}

const METRIC_SANDBOX_ENV = "AUTOSIM_INTERNAL_METRIC_SANDBOX";

/** What a run records of the metric sandbox (`run.json` `metricSandbox`). */
interface MetricSandboxRecord {
  requested: "on";
  /** `bwrap`: the worker ran under bubblewrap; `in-parent`: bubblewrap is unavailable on this host,
   *  so the functions ran in the evaluator parent. */
  isolation: "bwrap" | "in-parent";
}

/** Turn the metric sandbox on for the evaluator processes of this run. Returns the record for
 *  run.json. */
export function exportMetricSandbox(
  env: NodeJS.ProcessEnv = process.env, bwrap: () => boolean = bwrapAvailable,
): MetricSandboxRecord {
  env[METRIC_SANDBOX_ENV] = "on";
  return { requested: "on", isolation: bwrap() ? "bwrap" : "in-parent" };
}
