// The live status of a run: `status.json` in the run directory, beside `kb.sqlite`. It says what the
// run is doing now (the dataset, the iteration, the step and since when), how long the agent calls
// and the evaluations took so far, the tokens spent, the last error verbatim, and the last lines the
// run printed. `RunProgress` (`progress.ts`) rewrites it at the start of the run, at the start and
// end of each step, every STATUS_REFRESH_SECONDS while a step runs, at each iteration's end, on an
// error and at the stop. Each write goes to a temporary file that is renamed over `status.json`, so
// a reader never sees a partial file. The fields are documented in `docs/run-status.md`.

import { readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import type { RunError, RunErrorWhere } from "./runError.js";

export const RUN_STATUS_FILE = "status.json";
export const RUN_STATUS_SCHEMA = "autosim-run-status/1";
/** Lines kept in `recentLines`. */
export const RECENT_LINES = 40;
/** Seconds between two rewrites of `status.json` while a step runs. */
export const STATUS_REFRESH_SECONDS = 30;

/** `running`: the process is working on the run. `waiting`: a run executed in steps between two
 *  steps (`autosim init` or `autosim iter` returned and the next `autosim iter` continues it).
 *  `complete`: every dataset spent its budget or was solved. `usage_limit`: a provider usage limit
 *  stopped the run; a continuation resumes it. `error`: the run stopped on an error (`lastError`).
 *  `stopped`: a guard or a signal ended the run before its budget was spent. */
export type RunState = "running" | "waiting" | "complete" | "usage_limit" | "error" | "stopped";

/** The error that ended the run: a run error (`runError.ts`), or, for an end a run error does not
 *  describe, the same fields with the kind `exception` (the command threw), `signal` (SIGINT,
 *  SIGTERM or SIGHUP) or `exit` (the process exited before the command ended). */
export type StatusError = RunError | (Omit<RunError, "kind" | "fix"> & { kind: "exception" | "signal" | "exit"; fix: string | null });

/** A step that failed without ending the run (a failed agent call, a candidate that did not run or
 *  was rejected before evaluation): where, the cause verbatim, and when. */
export interface StepFailure {
  where: RunErrorWhere;
  message: string;
  at: string;
}

export interface StatusTokens {
  /** Input tokens, the cached part included. */
  input: number;
  /** The part of `input` the provider served from its cache. */
  cachedInput: number;
  output: number;
  /** Agent calls that reported tokens, of all agent calls. */
  callsWithTokens: number;
  calls: number;
}

export interface StatusIteration {
  datasetId: string;
  /** Counted from 1 within the dataset. */
  iteration: number;
  simulationId: string | null;
  admitted: boolean;
  message: string;
  seconds: number;
  agentSeconds: number;
  evalSeconds: number;
  tokens: StatusTokens;
}

export interface RunStatusRecord {
  schema: typeof RUN_STATUS_SCHEMA;
  status: RunState;
  runId: string;
  /** The command that wrote the file last. */
  command: "run" | "init" | "iter";
  pid: number;
  startedAt: string;
  updatedAt: string;
  /** While `running`, the file is rewritten at least this often. */
  refreshSeconds: number;
  datasets: string[];
  datasetId: string | null;
  /** The iteration of `datasetId` in progress, or the last one finished, counted from 1. */
  iteration: number | null;
  /** The iteration budget of each dataset. */
  totalIterations: number;
  /** The step in progress in plain words, and its key; null between steps. */
  phase: string | null;
  phaseKey: string | null;
  phaseStartedAt: string | null;
  elapsedSeconds: number;
  agentSeconds: number;
  evalSeconds: number;
  tokens: StatusTokens;
  lastIteration: StatusIteration | null;
  /** The error that ended the run; null while it runs and after an end on its own terms. */
  lastError: StatusError | null;
  /** The last step that failed, ended run or not. */
  lastFailure: StepFailure | null;
  recentLines: string[];
}

export const emptyTokens = (): StatusTokens => ({ input: 0, cachedInput: 0, output: 0, callsWithTokens: 0, calls: 0 });

/** The status file of a run directory, or null when it is missing or not a status file of this
 *  schema. */
export function readRunStatus(dir: string): RunStatusRecord | null {
  try {
    const raw = JSON.parse(readFileSync(join(dir, RUN_STATUS_FILE), "utf8")) as Partial<RunStatusRecord>;
    return raw && raw.schema === RUN_STATUS_SCHEMA ? raw as RunStatusRecord : null;
  } catch {
    return null;
  }
}

/** Replace `status.json` in `dir` with `record`. Never throws: a full disk or a removed directory
 *  costs the status file, never the run. */
export function writeRunStatus(dir: string, record: RunStatusRecord): void {
  const path = join(dir, RUN_STATUS_FILE);
  const tmp = `${path}.tmp-${process.pid}`;
  try {
    writeFileSync(tmp, JSON.stringify(record, null, 2) + "\n");
    renameSync(tmp, path);
  } catch {
    try { rmSync(tmp, { force: true }); } catch { /* the status file is best-effort */ }
  }
}
