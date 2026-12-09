// Terminal progress of a run, and the numbers behind its live status file.
//
// Each step of an iteration prints one line when it starts and one when it ends, with its wall time,
// the tokens of an agent call, and the cause when the step failed. While a step runs, a heartbeat
// line says how long it has been running (every HEARTBEAT_TTY_SECONDS on a terminal, every
// HEARTBEAT_LOG_SECONDS when stderr is a file or a pipe, counted from the start of the step). After
// each iteration come its result and one line with the time spent in agent calls and in evaluation
// and the tokens, for the iteration and for the run so far. `--quiet` drops the progress lines; failures are printed in every mode.
// `RunProgress` writes the same facts to `status.json` (`runStatus.ts`).

import { basename } from "node:path";

import type { CallUsage } from "../analysis/callUsage.js";
import { USAGE_LIMIT_EXIT_CODE } from "../analysis/usageLimit.js";
import type { DiscoveryResult, IterationLog } from "./types.js";
import { FAILED_AGENT_CALLS_EXIT_CODE } from "./discovery.js";
import { INFRASTRUCTURE_FAILURE_EXIT_CODE } from "./infraFailure.js";
import { runError, type RunError, type RunErrorKind, type RunErrorWhere } from "./runError.js";
import {
  RECENT_LINES, RUN_STATUS_SCHEMA, STATUS_REFRESH_SECONDS, emptyTokens, readRunStatus, writeRunStatus,
  type RunState, type RunStatusRecord, type StatusError, type StatusIteration, type StatusTokens,
} from "./runStatus.js";
import { STALLED_SEARCH_EXIT_CODE } from "./stallGuard.js";
import { iterationMetricsText, iterationRmseText } from "./runSummary.js";
import { versionLabel } from "../util/versionIds.js";

/** The steps of a run that the progress output names. `controls` (the persistence and homogenizer
 *  references, scored once per dataset) and `test` (the held-out test of the reported version, at
 *  the end of a dataset) belong to a dataset; the other four to an iteration. */
export type LoopPhase = "controls" | "selection" | "generation" | "evaluation" | "confirm" | "write-up" | "test";
export type PhaseKey = LoopPhase | "preparing";

/** A step starts or ends. `ms`, `failure` and `usage` are set on the end. */
export interface PhaseEvent {
  phase: LoopPhase;
  state: "start" | "end";
  ms?: number;
  /** Why the step failed: a failed agent call, a candidate rejected before or by its evaluation.
   *  Null or absent when it succeeded. */
  failure?: string | null;
  /** The token and turn accounting of an agent call. */
  usage?: CallUsage | null;
}

/** Where a step runs: the dataset and its iteration counted from 1 (null for a dataset step). */
export interface PhaseContext {
  datasetId: string;
  iteration: number | null;
  of: number;
  agent: string;
}

/** The steps in plain words. */
export const PHASE_LABEL: Record<PhaseKey, string> = {
  preparing: "preparing the run",
  controls: "scoring the reference controls",
  selection: "selecting a parent",
  generation: "writing the candidate model",
  evaluation: "evaluating the simulation",
  confirm: "confirming on a second seed",
  "write-up": "writing the analysis",
  test: "scoring the held-out test",
};

/** The agent calls, by the names the logs, the bundle and the glossary use. */
const CALL_NAME: Partial<Record<PhaseKey, string>> = {
  selection: "selection call", generation: "generation call", "write-up": "write-up call",
};

const AGENT_PHASES: ReadonlySet<PhaseKey> = new Set(["selection", "generation", "write-up"]);
const EVAL_PHASES: ReadonlySet<PhaseKey> = new Set(["controls", "evaluation", "confirm", "test"]);

export const HEARTBEAT_TTY_SECONDS = 30;
export const HEARTBEAT_LOG_SECONDS = 120;
/** The characters of a failure cause printed on the terminal; status.json keeps the whole text. */
const CAUSE_CHARS = 2000;

/** The agent as the progress lines name it: an agent spec as given, an adapter path by its file name. */
export function agentName(agent: string): string {
  return agent.includes("/") ? basename(agent) : agent;
}

/** `41s`, `2m 05s`, `1h 03m`. */
export function formatDuration(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${String(s % 60).padStart(2, "0")}s`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
}

/** `812`, `3.0k`, `45.6k`, `489k`, `1.21M`. */
export function formatTokens(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e8 ? 0 : n >= 1e7 ? 1 : 2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(n >= 1e5 ? 0 : 1)}k`;
  return String(Math.round(n));
}

/** Tokens as one phrase: `1.21M input (88% cached), 43.2k output`. */
export function tokensText(t: StatusTokens): string {
  if (t.callsWithTokens === 0) return t.calls > 0 ? "tokens not reported by the agent" : "no agent call";
  const cached = t.input > 0 && t.cachedInput > 0 ? ` (${Math.round((100 * t.cachedInput) / t.input)}% cached)` : "";
  const missing = t.callsWithTokens < t.calls ? `; ${t.calls - t.callsWithTokens} call(s) reported none` : "";
  return `${formatTokens(t.input)} input tokens${cached}, ${formatTokens(t.output)} output${missing}`;
}

function addUsage(t: StatusTokens, u: CallUsage | null | undefined): void {
  t.calls += 1;
  if (!u || (u.inputTokens === null && u.outputTokens === null && u.totalTokens === null)) return;
  t.callsWithTokens += 1;
  t.input += u.inputTokens ?? 0;
  t.cachedInput += u.cachedInputTokens ?? 0;
  t.output += u.outputTokens ?? (u.totalTokens !== null && u.inputTokens !== null ? u.totalTokens - u.inputTokens : 0);
}

/** The status a finished command leaves: `complete` once the run ended on its own terms, `waiting`
 *  between two steps of a run executed in steps, otherwise the stop: `usage_limit`, `stopped` for
 *  the stalled-search guard, and `error` for every other stop (the evaluator, failed agent calls,
 *  an agent that could not run). */
export function finalState(result: Pick<DiscoveryResult, "status" | "cursor">, command: "run" | "init" | "iter"): RunState {
  const status = result.status ?? "ok";
  if (status === "providerUsageLimit") return "usage_limit";
  if (status === "stalledSearch") return "stopped";
  if (status !== "ok") return "error";
  if (command === "run") return "complete";
  return result.cursor?.done ? "complete" : "waiting";
}

/** The run error of each stop status, with the exit code `autosim` ends with. */
const STOP_KIND: Partial<Record<string, { kind: RunErrorKind; exitCode: number; resumable: boolean }>> = {
  providerUsageLimit: { kind: "usageLimit", exitCode: USAGE_LIMIT_EXIT_CODE, resumable: true },
  failedAgentCalls: { kind: "failedCalls", exitCode: FAILED_AGENT_CALLS_EXIT_CODE, resumable: true },
  infrastructureFailure: { kind: "evaluator", exitCode: INFRASTRUCTURE_FAILURE_EXIT_CODE, resumable: false },
  stalledSearch: { kind: "stalledSearch", exitCode: STALLED_SEARCH_EXIT_CODE, resumable: false },
};

/** The run error of a result that stopped, for a result that carries none: the stop's kind, the
 *  provider's text or the status detail verbatim, and `fix` (the continuation command of a resumable
 *  stop). Null for a run that ended on its own terms. */
export function resultError(
  result: Pick<DiscoveryResult, "status" | "statusDetail" | "stopped">, where: RunErrorWhere, fix: string | null = null,
): RunError | null {
  const stop = STOP_KIND[result.status ?? "ok"];
  if (!stop) return null;
  const message = result.stopped?.reason === "provider usage limit"
    ? result.stopped.text || result.statusDetail || "provider usage limit"
    : result.statusDetail ?? result.status ?? "";
  return runError({
    kind: stop.kind, message, where, resumable: stop.resumable, exitCode: stop.exitCode,
    fix: fix ?? (stop.resumable ? "continue the run once the cause is fixed" : "start the run again once the cause is fixed"),
  });
}

/** The status error of a thrown exception: its message verbatim. */
export function thrownError(error: unknown, where: RunErrorWhere, at: string): StatusError {
  return { kind: "exception", message: error instanceof Error ? error.message : String(error), fix: null, where, at, resumable: false, exitCode: 1 };
}

/** Exit codes of a process ended by a signal (128 + the signal number). */
const SIGNAL_EXIT: Record<string, number> = { SIGHUP: 129, SIGINT: 130, SIGTERM: 143 };

/** The first line of an iteration's outcome, as `autosim run` prints it: the dataset, the agent, the
 *  version as `V<n>` (`-` when the generation call produced no candidate), the evaluation message, the
 *  validation RMSE beside persistence, and the problem's own metrics. */
export function iterationLine(l: IterationLog, at: { iteration: number; of: number }): string {
  const rmse = iterationRmseText(l);
  const metrics = iterationMetricsText(l);
  return `[${at.iteration}/${at.of}] ${l.datasetId} <${agentName(l.agent)}> ` +
    `${l.failedCalls?.some((c) => c.kind === "generation") ? "-" : versionLabel(l.simulationId)} ${l.message}` +
    `${rmse ? `; ${rmse}` : ""}${metrics ? `; ${metrics}` : ""}`;
}

export interface RunProgressOptions {
  /** The run directory, where `status.json` is written; null writes no status file. */
  dir: string | null;
  runId: string;
  command: "run" | "init" | "iter";
  datasets: string[];
  totalIterations: number;
  /** Drop the progress lines (failures are still printed). */
  quiet?: boolean;
  /** Where lines go (default stderr). */
  write?: (text: string) => void;
  /** Whether stderr is a terminal (default `process.stderr.isTTY`): sets the heartbeat interval. */
  tty?: boolean;
  /** Test seam: the clock. */
  now?: () => number;
  /** Start the heartbeat timer and the signal and exit handlers (default true). */
  background?: boolean;
  /** Lines the command printed before the progress started (the agent line, the check of the
   *  application code, the copy of an earlier KB), kept first in `recentLines`. */
  earlierLines?: readonly string[];
}

interface IterationTally { startMs: number; agentMs: number; evalMs: number; tokens: StatusTokens }

/** One run's terminal progress and status file. `start` once, then `phase` and `iteration` from the
 *  loop's hooks, then `finish` or `fail`, and `close` in every case. */
export class RunProgress {
  private readonly write: (text: string) => void;
  private readonly now: () => number;
  private readonly heartbeatMs: number;
  private record: RunStatusRecord;
  private phaseStartMs: number | null = null;
  private lastLineMs = 0;
  private context: PhaseContext | null = null;
  private tally: IterationTally | null = null;
  private timer: ReturnType<typeof setInterval> | null = null;
  private detach: (() => void) | null = null;
  private partial = "";
  private teeing = true;

  constructor(private readonly o: RunProgressOptions) {
    this.now = o.now ?? Date.now;
    this.write = o.write ?? ((text) => { try { process.stderr.write(text); } catch { /* a closed stderr */ } });
    this.heartbeatMs = 1000 * ((o.tty ?? process.stderr.isTTY === true) ? HEARTBEAT_TTY_SECONDS : HEARTBEAT_LOG_SECONDS);
    // A step of a run executed in steps continues the run's clock, counters and recent lines.
    const previous = o.command === "iter" && o.dir ? readRunStatus(o.dir) : null;
    const startedAt = previous?.startedAt ?? new Date(this.now()).toISOString();
    this.record = {
      schema: RUN_STATUS_SCHEMA, status: "running", runId: o.runId, command: o.command, pid: process.pid,
      startedAt, updatedAt: startedAt, refreshSeconds: STATUS_REFRESH_SECONDS,
      datasets: o.datasets, datasetId: previous?.datasetId ?? o.datasets[0] ?? null, iteration: previous?.iteration ?? null,
      totalIterations: o.totalIterations, phase: null, phaseKey: null, phaseStartedAt: null, elapsedSeconds: 0,
      agentSeconds: previous?.agentSeconds ?? 0, evalSeconds: previous?.evalSeconds ?? 0,
      tokens: previous?.tokens ?? emptyTokens(), lastIteration: previous?.lastIteration ?? null,
      lastError: null, lastFailure: previous?.lastFailure ?? null, recentLines: [...(previous?.recentLines ?? [])],
    };
    for (const line of o.earlierLines ?? []) this.remember(line.trimEnd());
  }

  /** The status record as last written (tests, and the stop summary). */
  get status(): Readonly<RunStatusRecord> { return this.record; }

  /** The run starts: status `running`, step `preparing the run`. */
  start(): void {
    this.setPhase("preparing", this.now());
    this.flush();
    if (this.o.background === false) return;
    this.startTimer();
    this.detach = this.hookProcess();
  }

  /** (Re)start the timer of `tick`: every STATUS_REFRESH_SECONDS from now. Restarted when a step
   *  starts, so the heartbeat lines come at fixed times from the start of the step. */
  private startTimer(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = setInterval(() => this.tick(), STATUS_REFRESH_SECONDS * 1000);
    this.timer.unref?.();
  }

  /** A step of the run starts or ends. */
  phase(at: PhaseContext, e: PhaseEvent): void {
    const now = this.now();
    if (e.state === "start") {
      this.context = at;
      // The first step of an iteration opens its tally; `iteration` closes it.
      if (at.iteration !== null && !this.tally) this.tally = { startMs: now, agentMs: 0, evalMs: 0, tokens: emptyTokens() };
      this.record.datasetId = at.datasetId;
      if (at.iteration !== null) this.record.iteration = at.iteration;
      this.setPhase(e.phase, now);
      if (this.timer) this.startTimer();
      const call = CALL_NAME[e.phase];
      this.progress(`${prefix(at)}${PHASE_LABEL[e.phase]}${call ? ` (${call}, ${agentName(at.agent)})` : ""}\n`);
      this.flush();
      return;
    }
    const ms = e.ms ?? (this.phaseStartMs !== null ? now - this.phaseStartMs : 0);
    if (AGENT_PHASES.has(e.phase)) {
      this.record.agentSeconds += ms / 1000;
      addUsage(this.record.tokens, e.usage);
      if (this.tally && at.iteration !== null) { this.tally.agentMs += ms; addUsage(this.tally.tokens, e.usage); }
    } else if (EVAL_PHASES.has(e.phase)) {
      this.record.evalSeconds += ms / 1000;
      if (this.tally && at.iteration !== null) this.tally.evalMs += ms;
    }
    const tokens = AGENT_PHASES.has(e.phase) ? usageText(e.usage) : "";
    if (e.failure) {
      const cause = e.failure.length > CAUSE_CHARS ? `${e.failure.slice(0, CAUSE_CHARS)} ...` : e.failure;
      this.alert(`${prefix(at)}${PHASE_LABEL[e.phase]}: failed after ${formatDuration(ms)}${tokens ? ` (${tokens})` : ""}: ${cause}\n`);
      this.record.lastFailure = {
        where: { step: e.phase, datasetId: at.datasetId, ...(at.iteration !== null ? { iteration: at.iteration } : {}),
          ...(AGENT_PHASES.has(e.phase) ? { agent: at.agent } : {}) },
        message: e.failure, at: new Date(now).toISOString(),
      };
    } else {
      this.progress(`${prefix(at)}${PHASE_LABEL[e.phase]}: done in ${formatDuration(ms)}${tokens ? `; ${tokens}` : ""}\n`);
    }
    this.clearPhase();
    this.flush();
  }

  /** An iteration ended: its outcome, then its time and tokens beside the run's so far. */
  iteration(l: IterationLog, at: { iteration: number; of: number }): void {
    const now = this.now();
    const tally = this.tally ?? { startMs: now, agentMs: 0, evalMs: 0, tokens: emptyTokens() };
    this.progress(`${iterationLine(l, at)}\n`);
    const run = this.record;
    this.progress(
      `[${at.iteration}/${at.of}] ${l.datasetId}: iteration took ${formatDuration(now - tally.startMs)} ` +
      `(agent calls ${formatDuration(tally.agentMs)}, evaluation ${formatDuration(tally.evalMs)}), ${tokensText(tally.tokens)}; ` +
      `run so far ${formatDuration(now - Date.parse(run.startedAt))} (agent calls ${formatDuration(run.agentSeconds * 1000)}, ` +
      `evaluation ${formatDuration(run.evalSeconds * 1000)}), ${tokensText(run.tokens)}\n`,
    );
    const generationFailed = l.failedCalls?.some((c) => c.kind === "generation") ?? false;
    const lastIteration: StatusIteration = {
      datasetId: l.datasetId, iteration: at.iteration, simulationId: generationFailed ? null : l.simulationId,
      admitted: l.admitted, message: l.message,
      seconds: (now - tally.startMs) / 1000, agentSeconds: tally.agentMs / 1000, evalSeconds: tally.evalMs / 1000,
      tokens: tally.tokens,
    };
    this.record.lastIteration = lastIteration;
    this.record.datasetId = l.datasetId;
    this.record.iteration = at.iteration;
    this.tally = null;
    this.clearPhase();
    this.flush();
  }

  /** The command ended with a result: the final status and, for a stop, its run error (`error`
   *  when the loop produced one, else built from the result with `fix`). */
  finish(result: Pick<DiscoveryResult, "status" | "statusDetail" | "stopped" | "cursor">, error?: RunError | null, fix?: string | null): void {
    const where = this.where();
    this.clearPhase();
    this.record.status = finalState(result, this.o.command);
    this.record.lastError = error ?? resultError(result, where, fix ?? null);
    this.flush();
  }

  /** The command threw: status `error` with the message verbatim. */
  fail(error: unknown): void {
    const where = this.where();
    this.clearPhase();
    this.record.status = "error";
    this.record.lastError = thrownError(error, where, new Date(this.now()).toISOString());
    this.flush();
  }

  /** Stop the heartbeat and remove the process hooks. Idempotent. */
  close(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    this.detach?.();
    this.detach = null;
    if (this.partial) this.remember(this.partial);
    this.partial = "";
  }

  /** Heartbeat: rewrite the status file, and print how long the current step has run when the
   *  interval for this stderr has passed since the last line. */
  tick(): void {
    const now = this.now();
    if (this.phaseStartMs !== null && !this.o.quiet && now - this.lastLineMs >= this.heartbeatMs - 1000) {
      this.lastLineMs = now;
      // Not kept in `recentLines`: the status file carries the step and its start time.
      this.show(`${this.context ? prefix(this.context) : ""}${this.record.phase}: running for ${formatDuration(now - this.phaseStartMs)}\n`);
    }
    this.flush();
  }

  /** Where the run is: the step in progress (else the last failed one, else `startup` before the
   *  first iteration), the dataset and the iteration. */
  private where(): RunErrorWhere {
    const failed = this.record.lastFailure?.where;
    const step = this.record.phaseKey && this.record.phaseKey !== "preparing" ? this.record.phaseKey
      : failed?.step ?? (this.record.iteration === null ? "startup" : "iteration");
    return {
      step,
      ...(this.record.datasetId ? { datasetId: this.record.datasetId } : {}),
      ...(this.record.iteration !== null ? { iteration: this.record.iteration } : {}),
      ...(AGENT_PHASES.has(step as PhaseKey) && this.context ? { agent: this.context.agent } : {}),
    };
  }

  private setPhase(phase: PhaseKey, now: number): void {
    this.phaseStartMs = now;
    this.lastLineMs = now;
    this.record.phase = PHASE_LABEL[phase];
    this.record.phaseKey = phase;
    this.record.phaseStartedAt = new Date(now).toISOString();
  }

  private clearPhase(): void {
    this.phaseStartMs = null;
    this.record.phase = null;
    this.record.phaseKey = null;
    this.record.phaseStartedAt = null;
  }

  /** A progress line: kept in `recentLines`, printed unless `--quiet`. */
  private progress(line: string): void {
    this.lastLineMs = this.now();
    this.remember(line.trimEnd());
    if (!this.o.quiet) this.show(line);
  }

  /** A failure line: kept in `recentLines` and printed in every mode. */
  private alert(line: string): void {
    this.lastLineMs = this.now();
    this.remember(line.trimEnd());
    this.show(line);
  }

  /** Write a line of this class past the stderr hook, which keeps the lines other code writes. */
  private show(line: string): void {
    this.teeing = false;
    try { this.write(line); } finally { this.teeing = true; }
  }

  private remember(line: string): void {
    if (!line.trim()) return;
    const lines = this.record.recentLines;
    lines.push(line);
    if (lines.length > RECENT_LINES) lines.splice(0, lines.length - RECENT_LINES);
  }

  private flush(): void {
    const now = this.now();
    this.record.updatedAt = new Date(now).toISOString();
    this.record.elapsedSeconds = Math.max(0, (now - Date.parse(this.record.startedAt)) / 1000);
    if (this.o.dir) writeRunStatus(this.o.dir, this.record);
  }

  /** Keep the lines the run writes to stderr in `recentLines`, and record a signal or an early exit
   *  in the status file. Returns the function that removes both hooks. */
  private hookProcess(): () => void {
    const stderr = process.stderr;
    const original = stderr.write;
    const tee = (chunk: unknown, ...rest: unknown[]): boolean => {
      if (this.teeing) {
        const text = this.partial + (typeof chunk === "string" ? chunk : Buffer.isBuffer(chunk) ? chunk.toString("utf8") : "");
        const lines = text.split("\n");
        this.partial = lines.pop() ?? "";
        for (const line of lines) this.remember(line);
      }
      return (original as (...a: unknown[]) => boolean).call(stderr, chunk, ...rest);
    };
    stderr.write = tee as typeof stderr.write;
    const onExit = (code: number): void => {
      if (this.record.status !== "running") return;
      const where = this.where();
      this.clearPhase();
      this.record.status = "error";
      this.record.lastError = {
        kind: "exit", message: `the process exited with code ${code} before the command ended`, fix: null,
        where, at: new Date(this.now()).toISOString(), resumable: false, exitCode: code,
      };
      this.flush();
    };
    const handlers = new Map<NodeJS.Signals, () => void>();
    const remove = (): void => {
      if (stderr.write === tee) stderr.write = original;
      process.off("exit", onExit);
      for (const [signal, handler] of handlers) process.off(signal, handler);
      handlers.clear();
    };
    for (const signal of ["SIGINT", "SIGTERM", "SIGHUP"] as const) {
      const handler = (): void => {
        const where = this.where();
        this.clearPhase();
        this.record.status = "stopped";
        this.record.lastError = {
          kind: "signal", message: `stopped by ${signal}`, fix: null, where, at: new Date(this.now()).toISOString(),
          resumable: false, exitCode: SIGNAL_EXIT[signal] ?? 1,
        };
        this.flush();
        remove();
        // Re-raise so the process still ends on the signal it was sent (a handler suppresses Node's
        // default termination).
        process.kill(process.pid, signal);
      };
      handlers.set(signal, handler);
      process.on(signal, handler);
    }
    process.on("exit", onExit);
    return remove;
  }
}

/** `[2/3] rotation: ` for an iteration step, `rotation: ` for a dataset step. */
function prefix(at: PhaseContext): string {
  return at.iteration !== null ? `[${at.iteration}/${at.of}] ${at.datasetId}: ` : `${at.datasetId}: `;
}

/** The tokens of one agent call, or empty when it reported none. */
function usageText(u: CallUsage | null | undefined): string {
  if (!u || (u.inputTokens === null && u.outputTokens === null)) return "";
  const t = emptyTokens();
  addUsage(t, u);
  return tokensText(t);
}
