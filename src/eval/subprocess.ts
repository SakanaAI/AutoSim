// The real EvalClient: spawns the Python data-plane runner (`autosim-eval run`)
// as a subprocess, sends an EvalRequest as JSON on stdin, and parses the
// EvalResponse from stdout. This is the one TS↔Python seam (see planes.svg);
// agent-authored simulation code only ever runs inside this child process.

import { spawn } from "node:child_process";

import type { EvalClient } from "./client.js";
import { EvalRequest, EvalResponse } from "../protocol/evalProtocol.js";
import { clipDiagnostic } from "../util/diagnostic.js";
import { evalPython, pyDir } from "../util/pythonPlane.js";

interface SubprocessEvalOptions {
  python?: string;
  pyDir?: string;
  timeoutMs?: number;
}

/** Time-out of one evaluation in milliseconds: the candidate's wall cap (`AUTOSIM_EVAL_WALL_SECONDS`,
 *  default 3600 s) plus 120 s, so the data plane reports its own cap before this one fires. */
function evalTimeoutMs(env: NodeJS.ProcessEnv = process.env): number {
  const wall = Number(env.AUTOSIM_EVAL_WALL_SECONDS);
  return ((Number.isFinite(wall) && wall > 0 ? wall : 3600) + 120) * 1000;
}
/** Milliseconds between SIGTERM and SIGKILL of a timed-out evaluator. */
const KILL_GRACE_MS = 5_000;

export class SubprocessEvalClient implements EvalClient {
  private readonly python: string;
  private readonly pyDir: string;
  private readonly timeoutMs: number;

  constructor(opts: SubprocessEvalOptions = {}) {
    this.python = opts.python ?? evalPython();
    this.pyDir = opts.pyDir ?? pyDir();
    this.timeoutMs = opts.timeoutMs ?? evalTimeoutMs();
  }

  async evaluate(req: EvalRequest): Promise<EvalResponse> {
    const payload = JSON.stringify(EvalRequest.parse(req));
    const { stdout } = await this.spawnRun(payload);
    let parsed: unknown;
    try {
      parsed = JSON.parse(stdout.trim());
    } catch {
      throw new Error(`autosim-eval: non-JSON response: ${clipDiagnostic(stdout)}`);
    }
    return EvalResponse.parse(parsed);
  }

  private spawnRun(stdin: string): Promise<{ stdout: string; stderr: string }> {
    return new Promise((resolveP, rejectP) => {
      const child = spawn(this.python, ["-m", "autosim_eval", "run"], {
        cwd: this.pyDir,
        stdio: ["pipe", "pipe", "pipe"],
        // Own process group so a timeout kills the whole tree (python -> bwrap ->
        // simulation child), not just the top process — no orphaned simulation code.
        detached: true,
      });
      let stdout = "";
      let stderr = "";
      const killTree = (sig: NodeJS.Signals) => {
        if (child.pid === undefined) return;
        try {
          process.kill(-child.pid, sig); // negative pid => the process group
        } catch {
          child.kill(sig); // fall back to the single process if the group is gone
        }
      };
      // A timed-out eval is killed SIGTERM-first, SIGKILL after a grace period.
      //
      // This is a storage fix, not a politeness one. The data plane's per-eval scratch holds the
      // request/fit/response arrays — up to 29 GiB for a 3D dataset — and it is removed by a
      // `finally` plus a SIGTERM handler (`py/autosim_eval/scratch.py`). Going straight to SIGKILL gave
      // that code no chance to run, so EVERY timed-out eval stranded its whole scratch on the node's
      // root disk while the run carried calmly on to the next iteration. On a shared `/tmp` that is
      // how a healthy run fills a node.
      //
      // TIMEOUT ACCOUNTING IS UNCHANGED. The promise rejects at the timeout instant, BEFORE and
      // independently of the grace, so no recorded quantity — the eval's measured duration, the
      // timeout error, the iteration's timing — gains a millisecond from this. The grace only
      // governs how long a wedged process may linger before the uncatchable signal arrives, and the
      // timer is `unref`ed so it can never hold the event loop open either.
      //
      // Deliberately SHORT: deleting a scratch directory is a handful of unlinks (metadata only,
      // even for a 30 GB `.npz`), so sub-second is the expected cost and five seconds is already
      // generous. A long grace would buy nothing and let a runaway keep burning CPU.
      const graceMs = KILL_GRACE_MS;
      let hardKill: NodeJS.Timeout | undefined;
      const timer = setTimeout(() => {
        killTree("SIGTERM");
        hardKill = setTimeout(() => killTree("SIGKILL"), graceMs);
        hardKill.unref();
        rejectP(new Error(`autosim-eval timed out after ${this.timeoutMs}ms`));
      }, this.timeoutMs);
      const clearTimers = (): void => {
        clearTimeout(timer);
        if (hardKill) clearTimeout(hardKill);
      };

      child.stdout.on("data", (d) => (stdout += d.toString()));
      child.stderr.on("data", (d) => (stderr += d.toString()));
      child.on("error", (err) => {
        clearTimers();
        rejectP(new Error(`autosim-eval spawn failed (${this.python}): ${err.message}`));
      });
      child.on("close", (code) => {
        clearTimers();
        if (code !== 0) {
          // Head + TAIL: a Python traceback names its exception on the last line, and this string
          // is the whole record of the failure — it becomes the trace's `eval.message`, the
          // dataset's dead-end note and the job log's iteration line, none of which re-reads the
          // child's stderr. See `util/diagnostic.ts`.
          rejectP(new Error(`autosim-eval exited ${code}: ${clipDiagnostic(stderr)}`));
        } else {
          resolveP({ stdout, stderr });
        }
      });

      // If the child exits early (e.g. a transient startup failure), writing the
      // request to its stdin emits an async EPIPE 'error' event. Swallow it — the
      // child 'error'/'close' handlers above already reject — so a single failed
      // eval can't take down the whole run with an unhandled stream error.
      child.stdin.on("error", () => {});
      try {
        child.stdin.write(stdin);
        child.stdin.end();
      } catch {
        /* child gone; handled by the close/error listeners */
      }
    });
  }
}
