// Generate (and cache) a rollout-comparison animation for a simulation by spawning
// the Python post-hoc renderer (`python -m autosim_render animate`). Costly, so the
// result is cached under <experiment>/viz/<simulation>.<ext>; callers pass force to
// regenerate.

import { spawn } from "node:child_process";
import { existsSync, readdirSync } from "node:fs";
import { join } from "node:path";

import { evalPython as python, pyDir } from "../util/pythonPlane.js";

interface AnimateRequest {
  datasetId: string;
  runCode: string;
  /** The dataset's access code (KB `accessCode`): the trajectory loader of a re-roll when the
   *  application defines no `load_trajectory`. */
  accessCode?: string;
  simulationId: string;
  outPath: string;
  nSteps?: number;
  nSamples?: number;
  fps?: number;
  /** Path to the scorer's staged rollout (`rollouts/<simId>.npz`). When it exists the
   *  render REPLAYS that trajectory (no re-simulation, no re-fit) instead of rolling the sim again. */
  replayArtifact?: string;
  /** The run's `--spatial-scale` (from run.json `spec.spatialScale`). Fields were scored on this
   *  downsampled grid, so a coarse panel is correct; captioned + recorded so it's not read as low-res. */
  spatialScale?: number;
  /** The RUN's channel LAYOUT (its KB/seed `fieldNames`, e.g. ["u","v","p","mask"]).
   *  Authoritative over the dataset rule default, so the simulation is fed exactly the channels the
   *  eval scored it on. The python loader RAISES on a channel-count mismatch. Omitted => rule default. */
  fieldNames?: string[];
  /** Cap how many trajectories a replay renders (default: all samples in the artifact). */
  maxSamples?: number;
  /** Omit the RMSE-over-time panel so visual inspection relies on spatial/temporal fields. */
  hideRmseCurve?: boolean;
  /** Agent command that produced the simulation — the title reads "<agent> · <dataset> · t=<step>". */
  agent?: string;
  /** The candidate's language. A RE-ROLL has to EXECUTE `runCode`, so the renderer needs
   *  to know which loader to use — python `exec`, or the eval child's juliacall loader. Omitted (and
   *  anything but "julia") takes the python path, so existing callers and bundles are unchanged. A
   *  pure REPLAY never executes the candidate and ignores this entirely. */
  language?: string;
}

/** The autosim_render child time-out in milliseconds (10 minutes). */
const VIZ_TIMEOUT_MS = 600_000;

interface AnimateResult {
  ok: boolean;
  path: string;
  paths?: string[];
  count?: number;
  format: string;
  steps: number;
  meanRmse: number | null;
  message: string;
  cached?: boolean;
  // Fit provenance. `fitStatus` disambiguates the two cases that BOTH leave `fitWarning`
  // absent — a healthy fit and a sim with no fit() — so a consumer no longer AST-parses runCode to
  // learn whether a render is fitted. `fitSplit`/`fitSeedBase`/`fitHorizon` attest what the render's
  // fit() used (NOT the scorer's train_fit.npz).
  fitWarning?: string;
  fitStatus?: "fitted" | "no_fit_defined" | "fit_skipped_no_data" | "fit_failed";
  fitSplit?: string;
  fitSeedBase?: number;
  fitHorizon?: number;
  /** Which layout produced the media: "grid" (all channels) for a run with more than one channel,
   *  "profile" for a dataset that declares `render_profile`, else "single". */
  layout?: "grid" | "single" | "profile";
  renderSource?: "replay" | "reroll";
  source?: string;
  spatialScale?: number | null;
}

/** All cached animation files for a simulation id in vizDir (multiple trajectories),
 *  sorted. Matches both `<id>.<ext>` (single) and `<id>.<i>.<ext>` (multi). */
export function cachedAnimations(vizDir: string, simulationId: string): string[] {
  if (!existsSync(vizDir)) return [];
  return readdirSync(vizDir)
    .filter((f) => f.startsWith(`${simulationId}.`) && /\.(mp4|gif)$/.test(f))
    .sort()
    .map((f) => join(vizDir, f));
}

export interface DataVideoRequest {
  datasetId: string;
  accessCode?: string;
  outPath: string;
  fps?: number;
  fieldNames?: string[];
}

export interface DataVideoResult {
  ok: boolean;
  path: string;
  format: string;
  steps: number;
  message: string;
}

export function renderDataVideo(req: DataVideoRequest, timeoutMs = VIZ_TIMEOUT_MS): Promise<DataVideoResult> {
  return new Promise((resolveP, rejectP) => {
    const child = spawn(python(), ["-m", "autosim_render", "data-video"], { cwd: pyDir(), stdio: ["pipe", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      rejectP(new Error(`autosim_render data-video timed out after ${timeoutMs}ms`));
    }, timeoutMs);
    child.stdout.on("data", (d) => (stdout += d.toString()));
    child.stderr.on("data", (d) => (stderr += d.toString()));
    child.on("error", (err) => {
      clearTimeout(timer);
      rejectP(new Error(`autosim_render data-video spawn failed: ${err.message}`));
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      try {
        resolveP(JSON.parse(stdout.trim()) as DataVideoResult);
      } catch {
        rejectP(new Error(`autosim_render data-video ${code !== 0 ? `exited ${code}` : "bad output"}:\n${(stderr || stdout).trim()}`));
      }
    });
    child.stdin.write(JSON.stringify(req));
    child.stdin.end();
  });
}

export function renderAnimation(req: AnimateRequest, timeoutMs = VIZ_TIMEOUT_MS): Promise<AnimateResult> {
  return new Promise((resolveP, rejectP) => {
    const child = spawn(python(), ["-m", "autosim_render", "animate"], { cwd: pyDir(), stdio: ["pipe", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      rejectP(new Error(`autosim_render animate timed out after ${timeoutMs}ms`));
    }, timeoutMs);
    child.stdout.on("data", (d) => (stdout += d.toString()));
    child.stderr.on("data", (d) => (stderr += d.toString()));
    child.on("error", (err) => {
      clearTimeout(timer);
      rejectP(new Error(`autosim_render animate spawn failed: ${err.message}`));
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      try {
        const parsed = JSON.parse(stdout.trim()) as AnimateResult;
        resolveP(parsed);
      } catch {
        rejectP(new Error(`autosim_render animate ${code !== 0 ? `exited ${code}` : "bad output"}:\n${(stderr || stdout).trim()}`));
      }
    });
    child.stdin.write(JSON.stringify(req));
    child.stdin.end();
  });
}
