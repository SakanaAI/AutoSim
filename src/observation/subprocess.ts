import { spawn } from "node:child_process";

import type { ObservationClient } from "./client.js";
import {
  ObservationRequest,
  ObservationResponse,
  type ObservationResponse as ObservationResponseType,
} from "../protocol/observationProtocol.js";
import { clipDiagnostic } from "../util/diagnostic.js";
import { evalPython, pyDir } from "../util/pythonPlane.js";

interface SubprocessObservationOptions {
  python?: string;
  pyDir?: string;
  timeoutMs?: number;
}

export class SubprocessObservationClient implements ObservationClient {
  private readonly python: string;
  private readonly pyDir: string;
  private readonly timeoutMs: number;

  constructor(options: SubprocessObservationOptions = {}) {
    this.python = options.python ?? evalPython();
    this.pyDir = options.pyDir ?? pyDir();
    this.timeoutMs = options.timeoutMs ?? 600_000;
  }

  observe(request: ObservationRequest): Promise<ObservationResponseType> {
    const payload = JSON.stringify(ObservationRequest.parse(request));
    return new Promise((resolvePromise, rejectPromise) => {
      const child = spawn(this.python, ["-m", "autosim_eval", "observe"], {
        cwd: this.pyDir,
        stdio: ["pipe", "pipe", "pipe"],
        detached: true,
      });
      let stdout = "";
      let stderr = "";
      const killTree = () => {
        if (child.pid === undefined) return;
        try { process.kill(-child.pid, "SIGKILL"); } catch { child.kill("SIGKILL"); }
      };
      const timer = setTimeout(() => {
        killTree();
        rejectPromise(new Error(`autosim-eval observe timed out after ${this.timeoutMs}ms`));
      }, this.timeoutMs);
      child.stdout.on("data", (chunk) => { stdout += chunk.toString(); });
      child.stderr.on("data", (chunk) => { stderr += chunk.toString(); });
      child.on("error", (error) => {
        clearTimeout(timer);
        rejectPromise(new Error(`autosim-eval observe spawn failed (${this.python}): ${error.message}`));
      });
      child.on("close", (code) => {
        clearTimeout(timer);
        if (code !== 0) {
          // Head + tail, for the same reason as the eval seam: the exception class is on the LAST
          // line of a traceback and a head clip is exactly what removes it (`util/diagnostic.ts`).
          rejectPromise(new Error(`autosim-eval observe exited ${code}: ${clipDiagnostic(stderr)}`));
          return;
        }
        try {
          resolvePromise(ObservationResponse.parse(JSON.parse(stdout.trim())));
        } catch (error) {
          rejectPromise(new Error(`autosim-eval observe returned an invalid response: ${String(error)}`));
        }
      });
      child.stdin.on("error", () => {});
      try { child.stdin.end(payload); } catch { /* close/error handlers own failure */ }
    });
  }
}
