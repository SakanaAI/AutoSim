// Spawn the Python post-hoc rollout (`python -m autosim_render rollout`) for one
// simulation on its dataset, returning per-step RMSE. Same TS↔Python seam and env
// overrides (AUTOSIM_EVAL_PYTHON / AUTOSIM_EVAL_PYDIR) as the eval client.

import { spawn } from "node:child_process";

import { evalPython as python, pyDir } from "../util/pythonPlane.js";

interface RolloutRequest {
  accessCode: string;
  runCode: string;
  maxSamples?: number;
  /** Sample index to capture gt/pred frames for (for animation). */
  framesFrom?: number;
}

interface RolloutResult {
  ok: boolean;
  horizon: number;
  nSamples: number;
  perStepRmse: number[];
  meanRmse: number | null;
  frames?: { gt: number[][][]; pred: number[][][] };
  message: string;
}

export function runRollout(req: RolloutRequest, timeoutMs = 300_000): Promise<RolloutResult> {
  return new Promise((resolveP, rejectP) => {
    const child = spawn(python(), ["-m", "autosim_render", "rollout"], {
      cwd: pyDir(),
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      rejectP(new Error(`autosim_render rollout timed out after ${timeoutMs}ms`));
    }, timeoutMs);
    child.stdout.on("data", (d) => (stdout += d.toString()));
    child.stderr.on("data", (d) => (stderr += d.toString()));
    child.on("error", (err) => {
      clearTimeout(timer);
      rejectP(new Error(`autosim_render spawn failed: ${err.message}`));
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      if (code !== 0) return rejectP(new Error(`autosim_render exited ${code}:\n${stderr.trim()}`));
      try {
        resolveP(JSON.parse(stdout.trim()) as RolloutResult);
      } catch {
        rejectP(new Error(`autosim_render: non-JSON response:\n${(stderr || stdout).trim()}`));
      }
    });
    child.stdin.write(JSON.stringify(req));
    child.stdin.end();
  });
}
