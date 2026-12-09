// Render static ground-truth-vs-simulation frame PNGs at selected timesteps for post-hoc visual
// inspection, by spawning the Python renderer (`python -m autosim_render frames`). A standalone
// run-admin tool (not wired into the discovery loop) — point it at any run/sim to eyeball the
// rollout for freeze / phase-drift / boundary artifacts that global RMSE buries.

import { spawn } from "node:child_process";

import { evalPython as python, pyDir } from "../util/pythonPlane.js";

interface FramesRequest {
  datasetId: string;
  runCode: string;
  /** The dataset's access code (KB `accessCode`): the trajectory loader when the application defines
   *  no `load_trajectory`. */
  accessCode?: string;
  simulationId: string;
  /** Directory to write step_###.png into (created if absent). */
  outDir: string;
  /** 0-indexed timesteps to render; the terminal step is always added. Omit ⇒ default set. */
  steps?: number[];
  /** Max horizon to roll (capped at the trajectory length). */
  nSteps?: number;
  /** How many trajectories (seeds) to render; each gets a `.s<i>` suffix when >1. */
  nSamples?: number;
  /** Field/channel index to show, in the order of the dataset's fields (default 0: the first field). */
  field?: number;
  seed?: number;
  /** The RUN's channel LAYOUT (its KB/seed `fieldNames`, e.g. ["u","v","p","mask"]).
   *  Authoritative over the dataset rule default, so the simulation is fed exactly the channels the
   *  eval scored it on. The python loader RAISES on a channel-count mismatch. Omitted => rule default. */
  fieldNames?: string[];
}

interface FramesResult {
  ok: boolean;
  paths: string[];
  count: number;
  steps: number[];
  meanRmse: number | null;
  message: string;
}

export function renderFrames(req: FramesRequest, timeoutMs = 600_000): Promise<FramesResult> {
  return new Promise((resolveP, rejectP) => {
    const child = spawn(python(), ["-m", "autosim_render", "frames"], { cwd: pyDir(), stdio: ["pipe", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      rejectP(new Error(`autosim_render frames timed out after ${timeoutMs}ms`));
    }, timeoutMs);
    child.stdout.on("data", (d) => (stdout += d.toString()));
    child.stderr.on("data", (d) => (stderr += d.toString()));
    child.on("error", (err) => {
      clearTimeout(timer);
      rejectP(new Error(`autosim_render frames spawn failed: ${err.message}`));
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      try {
        resolveP(JSON.parse(stdout.trim()) as FramesResult);
      } catch {
        rejectP(new Error(`autosim_render frames ${code !== 0 ? `exited ${code}` : "bad output"}:\n${(stderr || stdout).trim()}`));
      }
    });
    child.stdin.write(JSON.stringify(req));
    child.stdin.end();
  });
}
