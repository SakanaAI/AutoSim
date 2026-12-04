// `autosim viz` — post-hoc visualization of a completed experiment. Reads the
// experiment KB (read-only) and renders it; the trajectory/animation paths spawn
// the Python post-hoc analysis (data plane).

import { KB } from "../../kb/store.js";
import { APP_DIR_ENV, applicationDirs, applyAppOption } from "../../config/application.js";
import { resolveExperiment, type Experiment } from "../../viz/experiment.js";
import { buildExperimentGraph, renderAscii } from "../../viz/graph.js";
import { runRollout } from "../../viz/rollout.js";
import { renderAnimation, cachedAnimations } from "../../viz/animate.js";
import { renderFrames } from "../../viz/frames.js";
import { exportRunView, writeRunViewAtomic, withIsolatedKb } from "../../viz/export.js";
import { resolveStagedRollout } from "../../loop/rolloutStaging.js";
import { rerunViews } from "../../viz/views.js";
import { spawn, spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { delimiter, dirname, join, resolve } from "node:path";
import { copyFileSync, readFileSync, readdirSync, existsSync, mkdirSync, mkdtempSync, statSync } from "node:fs";
import { isInstalledPackage, pyDir, resolveEvalPython } from "../../util/pythonPlane.js";

export function vizGraph(pathArg: string): void {
  const exp = resolveExperiment(pathArg);
  const kb = KB.openReadOnly(exp.kbPath);
  try {
    const graph = buildExperimentGraph(kb);
    process.stdout.write(renderAscii(graph) + "\n");
  } finally {
    kb.close();
  }
}

/**
 * Load the application directories the run used (`run.json` `spec.applications`), so the renderer
 * and the dataset access code find the application's loader, hooks and data as the run did. An
 * exported `AUTOSIM_APP_DIR` takes precedence (for a bundle moved to another machine), and a recorded
 * directory that no longer exists is skipped with a note.
 */
function loadRunApplications(exp: Experiment): void {
  if (applicationDirs().length > 0) return;
  const runJson = join(exp.dir, "run.json");
  if (!existsSync(runJson)) return;
  const recorded = (JSON.parse(readFileSync(runJson, "utf8")) as { spec?: { applications?: string[] } })
    .spec?.applications ?? [];
  const present = recorded.filter((dir) => existsSync(join(dir, "__init__.py")));
  for (const dir of recorded) {
    if (!present.includes(dir)) {
      process.stderr.write(`note: application directory ${dir} of run.json not found; export ${APP_DIR_ENV} to name it\n`);
    }
  }
  if (present.length > 0) applyAppOption(present);
}

const fmt = (v: number | null | undefined): string =>
  v === null || v === undefined || Number.isNaN(v)
    ? "—"
    : Math.abs(v) >= 1e-3 && Math.abs(v) < 1e6 ? v.toFixed(6) : v.toExponential(3);

/** Roll a simulation out against its dataset's real data and print per-step RMSE. */
export async function vizRmse(pathArg: string, opts: { simulation: string; maxSamples?: number }): Promise<void> {
  const exp = resolveExperiment(pathArg);
  loadRunApplications(exp);
  const kb = KB.openReadOnly(exp.kbPath);
  let accessCode: string;
  let runCode: string;
  let datasetId: string;
  try {
    const simulation = kb.getSimulation(opts.simulation);
    if (!simulation) throw new Error(`simulation '${opts.simulation}' not found in ${exp.kbPath}`);
    if (!simulation.runCode) throw new Error(`simulation '${opts.simulation}' has no run code (non-running candidate)`);
    datasetId = simulation.datasetId;
    const dataset = kb.getDataset(datasetId);
    if (!dataset) throw new Error(`dataset '${datasetId}' not found`);
    if (!dataset.accessCode) throw new Error(`dataset '${datasetId}' has no access code`);
    accessCode = dataset.accessCode;
    runCode = simulation.runCode;
  } finally {
    kb.close();
  }

  process.stderr.write(`rolling out ${opts.simulation} on ${datasetId} (real data via access code)…\n`);
  const res = await runRollout({ accessCode, runCode, maxSamples: opts.maxSamples });
  if (!res.ok) {
    process.stdout.write(JSON.stringify({ simulation: opts.simulation, datasetId, ok: false, message: res.message }, null, 2) + "\n");
    process.exitCode = 1;
    return;
  }
  const lines = [
    `simulation:    ${opts.simulation}`,
    `dataset:  ${datasetId}`,
    `samples:  ${res.nSamples}   horizon: ${res.horizon}`,
    `mean RMSE: ${fmt(res.meanRmse)}`,
    `per-step RMSE (error over time):`,
    ...res.perStepRmse.map((v, i) => {
      const bar = Number.isFinite(v) ? "█".repeat(Math.min(40, Math.round((v / Math.max(...res.perStepRmse.filter(Number.isFinite), 1e-12)) * 40))) : "";
      return `  step ${String(i + 1).padStart(2)}: ${fmt(v).padStart(12)}  ${bar}`;
    }),
  ];
  process.stdout.write(lines.join("\n") + "\n");
}

/** Recover the agent command from a simulation's tags. Agent runs are tagged ["agent", <cmd>]
 *  (src/analysis/agent.ts); returns <cmd>, or undefined for reference/stub/seeded sims. */
export function agentFromTags(tags: string[]): string | undefined {
  return tags[0] === "agent" ? tags[1] : undefined;
}

/** Generate (or reuse a cached) rollout-comparison animation for a simulation. */
export async function vizAnimate(
  pathArg: string,
  opts: { simulation: string; force?: boolean; nSteps?: number; nSamples?: number; fps?: number; outDir?: string },
): Promise<void> {
  const exp = resolveExperiment(pathArg);
  loadRunApplications(exp);
  // Media goes to the CALLER's directory, never into the experiment. `<experiment>` is routinely a
  // run bundle that must stay byte-identical (a pulled or archived result).
  // `--out-dir <experiment>/viz` writes into the bundle explicitly, for a workflow where `viz export`
  // discovers the media there.
  const outDir = resolve(opts.outDir ?? process.cwd());
  mkdirSync(outDir, { recursive: true });
  if (!opts.force) {
    const hits = cachedAnimations(outDir, opts.simulation);
    if (hits.length) {
      process.stdout.write(JSON.stringify({ simulation: opts.simulation, ok: true, cached: true, paths: hits }, null, 2) + "\n");
      return;
    }
  }
  // If the scorer staged this sim's rollout, REPLAY it (no re-simulation / re-fit)
  // Existence
  // is a bundle fact, so it works on a pulled bundle where no loop ran; the python side re-rolls if absent.
  // Staged rollouts are keyed by attempt (`<simId>@<attempt>.npz`).
  const replayArtifact = resolveStagedRollout(exp.rolloutsDir, opts.simulation);
  const hasReplay = replayArtifact !== null;
  // Read the KB through a cold copy. Opening `exp.kbPath` in place creates `-wal`/`-shm` sidecars
  // beside a bundle's `kb.sqlite` on a purely read-only workflow, so rendering a pulled or archived
  // bundle would mutate it. `withIsolatedKb` snapshots db+wal+shm to a temp dir and opens that.
  const { runCode, datasetId, accessCode, agent, fieldNames, language, haveRecord } = withIsolatedKb(
    exp.kbPath,
    (kb) => {
      const simulation = kb.getSimulation(opts.simulation);
      if (!simulation) {
        return { runCode: "", datasetId: "", accessCode: undefined, agent: undefined, fieldNames: undefined,
                 language: undefined as string | undefined, haveRecord: false };
      }
      return {
        runCode: simulation.runCode ?? "",
        datasetId: simulation.datasetId,
        // The loader of a re-roll when the application defines no `load_trajectory`.
        accessCode: kb.getDataset(simulation.datasetId)?.accessCode ?? undefined,
        // agent runs tag ["agent", <cmd>] → the title's <agent>
        agent: agentFromTags(simulation.tags),
        // Read the RUN's channel layout inside the callback — the KB closes when it returns.
        fieldNames: kb.getDataset(simulation.datasetId)?.fieldNames,
        language: simulation.language as string | undefined,
        haveRecord: true,
      };
    },
  );
  // A PURE replay draws dataset_id/fields/val_rmse from the self-describing npz, so it needs NO KB
  // record — retention can stage a rollout whose id was later overwritten by simId reuse (the row is
  // gone). Only a RE-ROLL needs the record's runCode. When replaying record-less,
  // the python side backfills dataset_id/field_names from the npz.
  if (!hasReplay && (!haveRecord || !runCode)) {
    process.stdout.write(JSON.stringify({ simulation: opts.simulation, ok: false, message:
      !haveRecord ? `simulation '${opts.simulation}' not found and no staged rollout to replay`
                  : `simulation '${opts.simulation}' has no run code and no staged rollout to replay` }, null, 2) + "\n");
    process.exitCode = 1;
    return;
  }
  // Render-honesty guard: a WARNING for a julia sim with no staged rollout. The renderer loads julia
  // through the EVAL CHILD's own juliacall loader (`autosim_render.animate.load_simulation_namespace`), so a
  // julia reroll executes the real program.
  //
  // The caveat is not julia's alone: a reroll re-executes the program instead of
  // replaying the scored trajectory, so it can diverge from the score. Julia adds environment
  // sensitivity on top (the bundle's juliaProject/juliaVersion may not be the active one), so say so
  // on stderr and let the render proceed rather than withholding the picture.
  if (language === "julia" && !hasReplay) {
    process.stderr.write(
      `note: '${opts.simulation}' is a julia simulation with no staged rollout npz, so this is a ` +
      `RE-ROLL, not a replay of the scored trajectory — and a julia re-roll additionally depends on ` +
      `the ACTIVE julia project matching the one the run used (bundle juliaProject/juliaVersion). ` +
      `Read it as the program re-executed here, not as the scored result.\n`,
    );
  }
  // The run's spatial subsampling (run.json spec.spatialScale): fields were scored on that grid, so a
  // coarse render is correct — pass it through to be captioned + recorded, not read as low-res.
  let spatialScale: number | undefined;
  try {
    const rj = JSON.parse(readFileSync(join(exp.dir, "run.json"), "utf8"));
    const s = rj?.spec?.spatialScale;
    if (typeof s === "number") spatialScale = s;
  } catch { /* no run.json / no scale — omit */ }
  process.stderr.write(`rendering animation for ${opts.simulation} on ${datasetId}` +
    `${hasReplay ? " (replaying staged rollout)" : " (re-rolling; costly)"}…\n`);
  const res = await renderAnimation({
    datasetId,
    runCode,
    ...(accessCode ? { accessCode } : {}),
    simulationId: opts.simulation,
    outPath: join(outDir, `${opts.simulation}.mp4`),
    nSteps: opts.nSteps,
    nSamples: opts.nSamples,
    fps: opts.fps,
    agent,
    fieldNames,
    ...(language !== undefined ? { language } : {}),
    ...(hasReplay ? { replayArtifact } : {}),
    ...(spatialScale !== undefined ? { spatialScale } : {}),
  });
  process.stdout.write(JSON.stringify({ simulation: opts.simulation, ...res }, null, 2) + "\n");
  if (!res.ok) process.exitCode = 1;
}

/** Render static 2-panel [GT | sim] frame PNGs at selected timesteps for post-hoc visual inspection
 *  (freeze / phase-drift / boundary artifacts the scalar RMSE buries). Writes to
 *  <experiment>/viz/frames/<sim>/step_###.png. */
export async function vizFrames(
  pathArg: string,
  opts: { simulation: string; steps?: string; nSteps?: number; nSamples?: number; field?: number; seed?: number },
): Promise<void> {
  const exp = resolveExperiment(pathArg);
  loadRunApplications(exp);
  const kb = KB.openReadOnly(exp.kbPath);
  let runCode: string;
  let datasetId: string;
  let accessCode: string | undefined;
  let fieldNames: string[] | undefined;
  try {
    const simulation = kb.getSimulation(opts.simulation);
    if (!simulation) throw new Error(`simulation '${opts.simulation}' not found in ${exp.kbPath}`);
    if (!simulation.runCode) throw new Error(`simulation '${opts.simulation}' has no run code (non-running candidate)`);
    runCode = simulation.runCode;
    datasetId = simulation.datasetId;
    const dataset = kb.getDataset(datasetId); // read before the finally closes the KB
    fieldNames = dataset?.fieldNames;
    accessCode = dataset?.accessCode ?? undefined;
  } finally {
    kb.close();
  }
  const steps = opts.steps
    ? opts.steps.split(",").map((s) => parseInt(s.trim(), 10)).filter((n) => Number.isFinite(n))
    : undefined;
  const outDir = join(exp.vizDir, "frames", opts.simulation);
  process.stderr.write(`rendering frames for ${opts.simulation} on ${datasetId} → ${outDir}…\n`);
  const res = await renderFrames({
    datasetId,
    runCode,
    ...(accessCode ? { accessCode } : {}),
    simulationId: opts.simulation,
    outDir,
    steps,
    nSteps: opts.nSteps,
    nSamples: opts.nSamples,
    field: opts.field,
    seed: opts.seed,
    fieldNames,
  });
  process.stdout.write(JSON.stringify({ simulation: opts.simulation, datasetId, outDir, ...res }, null, 2) + "\n");
  if (!res.ok) process.exitCode = 1;
}

/** Run the application's views (`<app dir>/views/<dataset>.py`) again on a finished run, for every
 *  stored version or the one named, into `<experiment>/views/` (docs/views.md). Prints the version
 *  records as JSON; exits 1 when a view failed. */
export async function vizViews(pathArg: string, opts: { simulation?: string }): Promise<void> {
  const exp = resolveExperiment(pathArg);
  loadRunApplications(exp);
  // The stored versions, read through a cold copy of the KB (a pulled bundle stays unchanged).
  const sims = withIsolatedKb(exp.kbPath, (kb) =>
    (opts.simulation ? [kb.getSimulation(opts.simulation)] : kb.listSimulations())
      .filter((sim) => sim != null)
      .map((sim) => ({ id: sim.id, datasetId: sim.datasetId, metrics: sim.metrics ?? {} })));
  if (opts.simulation && sims.length === 0) throw new Error(`simulation '${opts.simulation}' not found in ${exp.kbPath}`);
  const { versions, skipped } = await rerunViews(exp.dir, sims);
  for (const id of skipped) process.stderr.write(`note: dataset ${id} has no view module (views/${id}.py) in the loaded applications\n`);
  process.stdout.write(JSON.stringify({ viewsDir: join(exp.dir, "views"), versions }, null, 2) + "\n");
  if (versions.some((v) => v.error || v.views.some((view) => view.error))) process.exitCode = 1;
}

export function vizExport(pathArg: string, opts: { output: string; omitCode?: boolean }): void {
  const view = exportRunView(pathArg, { includeCode: !opts.omitCode });
  if (opts.output === "-") process.stdout.write(`${JSON.stringify(view, null, 2)}\n`);
  else writeRunViewAtomic(view, opts.output);
}

export interface VizUiOptions {
  /** Open in editable notebook mode (`marimo edit --watch`) instead of app mode (`marimo run`, default). */
  edit?: boolean;
  /** Host to bind (default 127.0.0.1). */
  host?: string;
  /** Port to bind (omitted lets marimo choose). */
  port?: number;
  /** Do not open a browser window automatically. */
  headless?: boolean;
  /** Custom analysis notebook path (with `--edit`, copies the bundled notebook there if absent). */
  notebook?: string;
}

export interface VizUiPlan {
  python: string;
  args: string[];
  env: NodeJS.ProcessEnv;
  notebookPath: string;
  mode: "run" | "edit";
  targets: string[];
  copiedNote?: string;
}

function isRunDir(dir: string): boolean {
  return existsSync(join(dir, "kb.sqlite")) || existsSync(join(dir, "run.json")) || existsSync(join(dir, "trace.jsonl"));
}

/** Build the command and environment for `autosim viz ui` without spawning Marimo. */
export function buildVizUiPlan(
  experiments: readonly string[],
  opts: VizUiOptions = {},
  env: NodeJS.ProcessEnv = process.env,
): VizUiPlan {
  if (!experiments.length) throw new Error("viz ui: pass at least one run directory, kb.sqlite, or runs.toml");
  const targets = experiments.map((p) => {
    const abs = resolve(p);
    if (!existsSync(abs)) throw new Error(`viz ui: path not found: ${p}`);
    return abs;
  });
  const isTomlCatalog = targets.length === 1 && targets[0]!.toLowerCase().endsWith(".toml") && statSync(targets[0]!).isFile();
  if (!isTomlCatalog) {
    for (const t of targets) {
      if (t.toLowerCase().endsWith(".toml")) {
        throw new Error(`viz ui: pass a single runs.toml catalog or one or more run directories (got ${t})`);
      }
      if (statSync(t).isDirectory() && !isRunDir(t)) {
        const childRuns = readdirSync(t)
          .map((name) => join(t, name))
          .filter((p) => { try { return statSync(p).isDirectory() && isRunDir(p); } catch { return false; } });
        if (childRuns.length > 0) {
          throw new Error(
            `viz ui: ${t} is not a run directory (no kb.sqlite or run.json); found run directories: ` +
            `${childRuns.slice(0, 5).join(", ")}. Pass one or more of them directly.`
          );
        }
        throw new Error(`viz ui: ${t} is not a run directory (no kb.sqlite, run.json, or trace.jsonl)`);
      }
    }
  }

  const plane = pyDir(env);
  const bundled = join(plane, "autosim_viz", "notebooks", "analysis.py");
  if (!existsSync(bundled)) throw new Error(`viz ui: bundled analysis notebook missing at ${bundled}`);

  const mode: "run" | "edit" = opts.edit ? "edit" : "run";
  let notebookPath = bundled;
  let copiedNote: string | undefined;
  if (opts.notebook) {
    notebookPath = resolve(opts.notebook);
    if (!existsSync(notebookPath)) {
      if (mode === "edit") {
        mkdirSync(dirname(notebookPath), { recursive: true });
        copyFileSync(bundled, notebookPath);
        copiedNote = `copied the bundled analysis notebook to ${notebookPath}`;
      } else {
        throw new Error(`viz ui: notebook not found: ${opts.notebook}`);
      }
    }
  } else if (mode === "edit" && isInstalledPackage()) {
    const scratch = mkdtempSync(join(tmpdir(), "autosim-ui-"));
    notebookPath = join(scratch, "analysis.py");
    copyFileSync(bundled, notebookPath);
    copiedNote = `editing a writable copy at ${notebookPath} (pass --notebook <file> to keep edits at a chosen path)`;
  }

  const { python } = resolveEvalPython(env);
  const host = opts.host?.trim() || "127.0.0.1";
  const args = ["-m", "marimo", mode, "--no-sandbox"];
  if (mode === "edit") args.push("--watch");
  args.push("--host", host);
  if (opts.port !== undefined) {
    if (!Number.isInteger(opts.port) || opts.port < 1 || opts.port > 65535) {
      throw new Error(`viz ui: --port must be an integer between 1 and 65535, got '${opts.port}'`);
    }
    args.push("--port", String(opts.port));
  }
  if (opts.headless) args.push("--headless");
  args.push(notebookPath, "--");
  if (isTomlCatalog) args.push("--runs", targets[0]!);
  else for (const t of targets) args.push("--run", t);

  const nextEnv: NodeJS.ProcessEnv = { ...env };
  const existingPyPath = nextEnv.PYTHONPATH ?? "";
  nextEnv.PYTHONPATH = existingPyPath ? `${plane}${delimiter}${existingPyPath}` : plane;
  if (isTomlCatalog) {
    nextEnv.AUTOSIM_VIZ_RUNS = targets[0]!;
    delete nextEnv.AUTOSIM_VIZ_RUN_PATHS;
    delete nextEnv.AUTOSIM_VIZ_RUN;
  } else {
    nextEnv.AUTOSIM_VIZ_RUN_PATHS = JSON.stringify(targets);
    delete nextEnv.AUTOSIM_VIZ_RUNS;
  }

  return { python, args, env: nextEnv, notebookPath, mode, targets, ...(copiedNote ? { copiedNote } : {}) };
}

/** Launch the interactive Marimo analysis interface (`marimo run` by default; `marimo edit --watch` with `--edit`). */
export async function vizUi(experiments: readonly string[], opts: VizUiOptions = {}): Promise<void> {
  const plan = buildVizUiPlan(experiments, opts);
  if (plan.copiedNote) process.stderr.write(`[viz ui] ${plan.copiedNote}\n`);
  const code = await new Promise<number>((resolveExit, reject) => {
    const child = spawn(plan.python, plan.args, { env: plan.env, stdio: "inherit" });
    const forward = (sig: NodeJS.Signals) => {
      if (!child.killed) child.kill(sig);
    };
    process.on("SIGINT", forward);
    process.on("SIGTERM", forward);
    const cleanup = () => {
      process.off("SIGINT", forward);
      process.off("SIGTERM", forward);
    };
    child.on("error", (err) => {
      cleanup();
      reject(new Error(`viz ui: failed to start ${plan.python}: ${err.message}`));
    });
    child.on("close", (status, signal) => {
      cleanup();
      if (signal) resolveExit(0);
      else resolveExit(status ?? 1);
    });
  });
  if (code !== 0) {
    const probe = spawnSync(plan.python, ["-c", "import marimo"], { stdio: "ignore" });
    if (probe.status !== 0) {
      process.stderr.write(
        `[viz ui] marimo is not installed in ${plan.python}. Run \`autosim setup\` to install the UI dependencies and try again.\n`,
      );
    }
    process.exitCode = code;
  }
}
