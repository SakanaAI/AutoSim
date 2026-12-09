// Render the observation workbench's candidate residual card (`python -m autosim_render candidate`): a
// replay of the evaluator's retained selection rollout of the last admitted candidate, written into
// the agent's workdir.

import { spawn } from "node:child_process";

import { evalPython as python, pyDir } from "../util/pythonPlane.js";

interface CandidatePanelRequest {
  artifactPath: string;
  outPath: string;
  datasetLabel?: string;
  /** Display label for the card's suptitle (default = the artifact's own `simulation_id`). */
  simulationLabel?: string;
  fieldNames?: string[];
  /** Render resolution, clamped to [40, 100] by the renderer. Omitted = 100, the resolution the
   *  observation workbench delivers. A caller can pass a lower value to bound the file size. */
  dpi?: number;
  /** Reduce the PNG to a 256-colour palette after rendering (smaller file, same colour map). The
   *  option exists for callers with a byte cap. Omitted = false. */
  quantize?: boolean;
}

interface CandidatePanelResult {
  ok: boolean;
  path?: string;
  message: string;
  artifact?: string;
  mediaType?: string;
  toolVersion?: string;
  sha256?: string;
  bytes?: number;
  width?: number;
  height?: number;
  simulationId?: string;
  fields?: string[];
  fieldIndices?: number[];
  frameIndices?: number[];
  source?: string;
}

/** Candidate observation: replay the evaluator's retained selection rollout. Candidate
 * source is deliberately absent from this request, so this path cannot refit or re-simulate. */
export function renderCandidatePanel(
  req: CandidatePanelRequest, timeoutMs = 120_000,
): Promise<CandidatePanelResult> {
  return new Promise((resolveP, rejectP) => {
    const child = spawn(python(), ["-m", "autosim_render", "candidate"], {
      cwd: pyDir(), stdio: ["pipe", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      rejectP(new Error(`autosim_render candidate timed out after ${timeoutMs}ms`));
    }, timeoutMs);
    child.stdout.on("data", (d) => (stdout += d.toString()));
    child.stderr.on("data", (d) => (stderr += d.toString()));
    child.on("error", (err) => {
      clearTimeout(timer);
      rejectP(new Error(`autosim_render candidate spawn failed: ${err.message}`));
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      try {
        resolveP(JSON.parse(stdout.trim()) as CandidatePanelResult);
      } catch {
        rejectP(new Error(`autosim_render candidate ${code !== 0 ? `exited ${code}` : "bad output"}:\n${(stderr || stdout).trim()}`));
      }
    });
    child.stdin.write(JSON.stringify(req));
    child.stdin.end();
  });
}
