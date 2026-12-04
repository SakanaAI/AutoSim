// The check of an application's code before a run starts (`appCheck.ts`, `py/autosim_eval/app_checks.py`):
// the report handling with a stubbed check, and `autosim init` on an application whose objective
// reads a name the values never hold (real evaluator; skipped without Python and NumPy).

import { afterEach, describe, expect, it } from "vitest";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

import { initCommand, type RunCmdOpts } from "../cli/commands/run.js";
import { RunSpec } from "../protocol/runspec.js";
import { SeedFile } from "../protocol/seed.js";
import { ApplicationCodeError, applicationDatasets, checkApplicationCode, type AppCheckReport } from "./appCheck.js";

const SEED = SeedFile.parse({
  datasets: [
    { id: "rotation", accessCode: "def load_samples(): ...", fieldNames: ["re", "im"] },
    { id: "disk_ds", accessCode: "def load_samples(): ...", fieldNames: ["c"] },
  ],
  applications: [{ name: "disks", dir: "/apps/disks", datasets: ["disk_ds"] }],
});
const spec = (ids: string[], previousKb?: string): RunSpec => RunSpec.parse({
  id: "t", agent: "a", datasets: ids.map((id) => ({ id, role: "probe" })), iterations: 1,
  ...(previousKb ? { previousKb } : {}),
});
const problem = (severity: "error" | "warning", fn: string | null = "objective") => ({
  severity, file: "/apps/disks/metrics/disk.py", function: fn, error: `${severity} text`, fix: `${severity} fix`,
});

describe("checkApplicationCode", () => {
  it("checks only the datasets of a loaded application, and starts nothing without one", async () => {
    expect(applicationDatasets(SEED, spec(["rotation", "disk_ds"]))).toEqual([
      { datasetId: "disk_ds", accessCode: "def load_samples(): ...", fieldNames: ["c"] },
    ]);
    let calls = 0;
    await checkApplicationCode(SEED, spec(["rotation"]), () => {}, async () => { calls += 1; return { datasets: [] }; });
    expect(calls).toBe(0);
  });

  it("prints warnings and the checked line, and refuses on an error with the file, function and fix", async () => {
    const lines: string[] = [];
    const report: AppCheckReport = { datasets: [{ datasetId: "disk_ds", checked: ["metrics"], problems: [problem("warning", "rmse")] }] };
    await checkApplicationCode(SEED, spec(["disk_ds"]), (l) => lines.push(l), async () => report);
    expect(lines).toEqual([
      "[check] warning: disk_ds: /apps/disks/metrics/disk.py, function rmse: warning text; fix: warning fix\n",
      "[check] disk_ds: metrics checked before the run, no error\n",
    ]);

    const failing: AppCheckReport = { datasets: [{ datasetId: "disk_ds", checked: ["metrics"], problems: [problem("error")] }] };
    const run = checkApplicationCode(SEED, spec(["disk_ds"], "/old/kb.sqlite"), () => {}, async () => failing);
    await expect(run).rejects.toBeInstanceOf(ApplicationCodeError);
    await expect(checkApplicationCode(SEED, spec(["disk_ds"], "/old/kb.sqlite"), () => {}, async () => failing)).rejects.toThrow(
      "the application code of disk_ds has 1 error(s), found by the check before the run starts:\n" +
      "  - disk_ds: /apps/disks/metrics/disk.py, function objective: error text\n" +
      "    fix: error fix\n" +
      "No iteration ran and the earlier run's KB was not copied. Correct the files and start the run again with the same command.",
    );
  });
});

const REPO = process.cwd();
const PY = process.env.AUTOSIM_EVAL_PYTHON ?? "python3";
const available = spawnSync(PY, ["-c", "import numpy"], { cwd: resolve(REPO, "py") }).status === 0;

const INIT = `
NAME = "disks"

ACCESS = '''
import numpy as np

def _disk(cx):
    yy, xx = np.mgrid[0:12, 0:12]
    return (((xx - cx) ** 2 + (yy - 6.0) ** 2) <= 4.0).astype(np.float64)

def load_samples():
    cases = []
    for start in range(6):
        frames = np.stack([_disk(2.0 + start * 0.5 + k) for k in range(5)])[..., None]
        cases.append({"data_in": frames[:1], "data_out": frames[1:], "scalars": np.zeros(0), "dt": 1.0})
    return {"train": cases[:4], "val": cases[4:5], "test": cases[5:]}
'''

def problems(registry):
    yield registry.ProblemSpec(
        problem_id="disk_ds", field_names=["c"], scalar_names=[], n_steps_input=1, rollout_horizon=4,
        access_code=ACCESS, metric_kind="disk")
`;
const MODULE = (objectiveReads: string) => `
import numpy as np

def rmse(pred, truth, sample, profile):
    return float(np.sqrt(np.mean((pred - truth) ** 2)))

def objective(values):
    r = values.get(${JSON.stringify(objectiveReads)})
    return (None, "undefined") if r is None else (r, "rmse")
`;
const DISPLAY = { metrics: [{ name: "valDiskRmse", function: "rmse", direction: "lower" }] };

describe.skipIf(!available)("autosim init on an application whose objective is wrong", () => {
  const roots: string[] = [];
  const savedApp = process.env.AUTOSIM_APP_DIR;
  afterEach(() => {
    if (savedApp === undefined) delete process.env.AUTOSIM_APP_DIR; else process.env.AUTOSIM_APP_DIR = savedApp;
    for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true });
  });

  function app(objectiveReads: string): { root: string; dir: string } {
    const root = mkdtempSync(join(tmpdir(), "autosim-app-check-"));
    roots.push(root);
    const dir = join(root, "autosim");
    for (const sub of ["descriptions", "metrics"]) mkdirSync(join(dir, sub), { recursive: true });
    writeFileSync(join(dir, "__init__.py"), INIT);
    writeFileSync(join(dir, "descriptions", "disk_ds.md"), "# disks\n");
    writeFileSync(join(dir, "metrics", "disk.py"), MODULE(objectiveReads));
    writeFileSync(join(dir, "metrics", "disk.json"), JSON.stringify(DISPLAY));
    return { root, dir };
  }
  const opts = (root: string, dir: string, extra: Partial<RunCmdOpts> = {}): RunCmdOpts => ({
    kb: join(root, "run", "kb.sqlite"), datasets: "disk_ds", agent: "stub", iterations: 1,
    eval: "subprocess", analysis: "stub", quiet: true, modelLang: "python", app: [dir], ...extra,
  });

  it("stops before the KB and the bundle are written, and starts once the objective is corrected", async () => {
    const { root, dir } = app("valRmse");
    await expect(initCommand(opts(root, dir))).rejects.toThrow(/function objective: .*reads valRmse.*\n    fix: values never holds valRmse/);
    expect(existsSync(join(root, "run", "kb.sqlite"))).toBe(false);
    expect(existsSync(join(root, "run", "run.json"))).toBe(false);
    await expect(initCommand(opts(root, dir, { kb: join(root, "next", "kb.sqlite"), previousKb: join(root, "old", "kb.sqlite") })))
      .rejects.toThrow("the earlier run's KB was not copied");
    expect(existsSync(join(root, "next", "kb.sqlite"))).toBe(false);

    writeFileSync(join(dir, "metrics", "disk.py"), MODULE("valDiskRmse"));
    await initCommand(opts(root, dir));
    expect(existsSync(join(root, "run", "run.json"))).toBe(true);
  }, 120_000);

  it("prints the problems through the CLI as a run error, with the fix and no stack frames", () => {
    const { root, dir } = app("valRmse");
    const r = spawnSync(process.execPath, [join(REPO, "dist", "cli", "index.js"), "run", "--app", dir, "--datasets", "disk_ds",
      "--kb", join(root, "run", "kb.sqlite"), "--agent", "stub", "--analysis", "stub", "--iterations", "1", "--quiet"],
    { encoding: "utf8", env: { ...process.env, AUTOSIM_EVAL_PYTHON: PY }, timeout: 120_000 });
    expect(r.status).toBe(1);
    expect(r.stderr).toContain("[error] the application code failed its check before the run (startup, dataset disk_ds)\n");
    expect(r.stderr).toMatch(/\[error\] message: disk_ds: \S*disk\.py, function objective: .*reads valRmse/);
    expect(r.stderr).toMatch(/\[error\] {5}fix: values never holds valRmse/);
    expect(r.stderr).toContain("[error] fix: correct the files and start the run again with the same command (no iteration ran)\n");
    expect(r.stderr).toContain("[error] the run stopped with exit code 1\n");
    expect(r.stderr).not.toMatch(/^\s+at \S.*:\d+:\d+\)?$/m);
    expect(r.stderr).not.toContain("ApplicationCodeError");
    expect(existsSync(join(root, "run", "kb.sqlite"))).toBe(false);
  }, 120_000);
});
