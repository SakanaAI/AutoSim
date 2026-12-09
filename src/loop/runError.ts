// The error that ended a run, as one structured value.
//
// A run that stops before its budget is spent stops for one reason, and the person who started it
// needs the same four facts wherever they look (the terminal, `metrics.json`, `status.json`,
// `summary.md`): what failed, the message of the component that failed (verbatim), what to do
// about it, and where in the run it happened. `RunError` carries those facts; `formatRunError`
// renders them for stderr.
//
// Two groups of kinds:
//   - infrastructure: the agent could not run (`agentAuthentication`, `agentCli`), the provider
//     refused for a usage limit (`usageLimit`), or the evaluator or the data plane failed
//     (`evaluator`). No candidate causes these, and every later iteration would repeat them.
//   - search stops: iterations in a row ended with failed agent calls (`failedCalls`), or the same
//     target was rejected before evaluation again and again (`stalledSearch`). The candidates'
//     own failures (a crash, NaN, a preflight rejection) are search outcomes until one of these
//     stops fires.

import { AGENT_FAILURE_EXIT_CODE, type AgentFailureError } from "../agents/failure.js";
import { USAGE_LIMIT_EXIT_CODE, type ProviderUsageLimitError } from "../analysis/usageLimit.js";
import { INFRASTRUCTURE_FAILURE_EXIT_CODE } from "./infraFailure.js";
import { STALLED_SEARCH_EXIT_CODE } from "./stallGuard.js";
import type { FailedCall } from "./types.js";

/** What ended the run. */
export type RunErrorKind =
  | "agentAuthentication"
  | "agentCli"
  | "usageLimit"
  | "evaluator"
  | "failedCalls"
  | "stalledSearch"
  | "applicationCode";

/** Where in the run the error happened. `iteration` counts from 1 within the dataset, as the
 *  progress lines and `summary.md` do; absent before the first iteration. */
export interface RunErrorWhere {
  /** The step that failed: an agent call (`selection`, `generation`, `write-up`), the candidate's
   *  `evaluation`, `startup` (before the first iteration), or `content` (the analysis content of an
   *  iteration, after the iteration was recorded). */
  step: string;
  datasetId?: string;
  iteration?: number;
  /** The agent spec of the call, for an agent call. */
  agent?: string;
}

export interface RunError {
  kind: RunErrorKind;
  /** The message of the component that failed, verbatim (the provider's text, the evaluator's
   *  error, the adapter's refusal). Secrets are redacted before it gets here. */
  message: string;
  /** What to do about it, in one or two sentences with the exact command where one exists. */
  fix: string;
  where: RunErrorWhere;
  /** When the error was observed, ISO 8601 UTC. */
  at: string;
  /** True when the run can continue from its knowledge base once the cause is fixed
   *  (`--previous-kb`, or the next `autosim iter`). */
  resumable: boolean;
  /** The exit code of the `autosim` process for this error. */
  exitCode: number;
}

/** A short title per kind, the first words of the terminal report. */
const TITLES: Record<RunErrorKind, string> = {
  agentAuthentication: "the agent could not authenticate with its provider",
  agentCli: "the agent CLI could not run",
  usageLimit: "the agent's provider refused the call for a usage limit",
  evaluator: "the evaluator could not evaluate",
  failedCalls: "agent calls failed in consecutive iterations",
  stalledSearch: "the search repeated the same rejection",
  applicationCode: "the application code failed its check before the run",
};

/** Whether the kind is an infrastructure error (no candidate causes it). */
export function isInfrastructureKind(kind: RunErrorKind): boolean {
  return kind === "agentAuthentication" || kind === "agentCli" || kind === "usageLimit" || kind === "evaluator";
}

/** Whether the stop undid the unfinished iteration, which then runs again on continuation: an
 *  agent that could not run or a usage limit inside the iteration. The failed-calls stop keeps its
 *  iterations, and a stop in the content step comes after the iteration was recorded. */
function undoesIteration(error: RunError): boolean {
  const kind = error.kind;
  return error.where.step !== "content" && (kind === "agentAuthentication" || kind === "agentCli" || kind === "usageLimit");
}

/** The last sentence of a report: the exit code, and what continuation does. */
function exitText(error: RunError): string {
  const code = `the run stopped with exit code ${error.exitCode}`;
  if (error.where.step === "content") {
    const iteration = error.where.iteration !== undefined ? `iteration ${error.where.iteration}` : "the iteration";
    return `${code} after ${iteration} was recorded; the analysis content of that iteration was not written`;
  }
  return code + (error.resumable && undoesIteration(error) ? "; the unfinished iteration is not recorded, and the command of the fix runs it again" : "");
}

/** The place of an error in words: `generation call, dataset rotation, iteration 2`. */
export function whereText(where: RunErrorWhere): string {
  const step = ["selection", "generation", "write-up", "content"].includes(where.step) ? `${where.step} call` : where.step;
  return [
    step,
    ...(where.datasetId ? [`dataset ${where.datasetId}`] : []),
    ...(where.iteration !== undefined ? [`iteration ${where.iteration}`] : []),
  ].join(", ");
}

/** The terminal report of a run error: one line each for what failed and where, the verbatim
 *  message, and the fix, every line prefixed `[error]`. Ends with a newline. */
export function formatRunError(error: RunError): string {
  const message = error.message.trim().split("\n").map((line, i) => (i === 0 ? line : `[error]   ${line}`)).join("\n");
  return [
    `[error] ${TITLES[error.kind]} (${whereText(error.where)})`,
    `[error] message: ${message || "(none)"}`,
    `[error] fix: ${error.fix}`,
    `[error] ${exitText(error)}`,
  ].join("\n") + "\n";
}

/** The stop section of `summary.md`: the same facts as the terminal report. */
export function runErrorMarkdown(error: RunError): string[] {
  const message = error.message.trim() || "(none)";
  return [
    "## Why the run stopped", "",
    `${TITLES[error.kind][0]!.toUpperCase()}${TITLES[error.kind].slice(1)} (${whereText(error.where)}).`, "",
    ...message.split("\n").map((line) => `> ${line}`.trimEnd()), "",
    `Fix: ${error.fix}`, "",
    `${exitText(error)[0]!.toUpperCase()}${exitText(error).slice(1)}.`, "",
  ];
}

/** How a run continues from its KB (`autosim run` with `--previous-kb`, or the next `autosim iter`),
 *  as the end of a fix. */
export function continuationCommand(kbPath: string, stepped: boolean): string {
  return stepped
    ? `continue with: autosim iter --kb ${kbPath}`
    : `continue with the same options plus --previous-kb ${kbPath} and a new --kb`;
}

/** A resumable error with `continueWith` (`continuationCommand`) as the end of its fix, in place of
 *  the words "continue the run". Other errors are returned unchanged. */
export function withContinuation(error: RunError, continueWith: string | undefined): RunError {
  if (!continueWith || !error.resumable) return error;
  const fix = /continue the run$/.test(error.fix)
    ? error.fix.replace(/continue the run$/, continueWith)
    : `${error.fix}, then ${continueWith}`;
  return { ...error, fix };
}

/** A run error with the time set to now. */
export function runError(fields: Omit<RunError, "at">): RunError {
  return { ...fields, at: new Date().toISOString() };
}

/** One problem of the check of the application code (`config/appCheck.ts`). */
interface ApplicationCodeProblem { datasetId: string; file: string; function: string | null; error: string; fix: string }

/** The application code failed its check before the run: each problem with its dataset, file,
 *  function and cause, then its own fix. Nothing of the run was written. */
export function applicationCodeRunError(problems: readonly ApplicationCodeProblem[], continuation: boolean): RunError {
  const datasets = [...new Set(problems.map((p) => p.datasetId))];
  return runError({
    kind: "applicationCode",
    message: problems.flatMap((p) => [
      `${p.datasetId}: ${[p.file, p.function ? `function ${p.function}` : ""].filter(Boolean).join(", ")}: ${p.error}`,
      `  fix: ${p.fix}`,
    ]).join("\n"),
    fix: "correct the files and start the run again with the same command (no iteration ran" +
      `${continuation ? " and the earlier run's KB was not copied" : ""})`,
    where: { step: "startup", ...(datasets.length === 1 ? { datasetId: datasets[0] } : {}) },
    resumable: false,
    exitCode: 1,
  });
}

// ── the errors of each stop ──────────────────────────────────────────────────────────────────────

/** The step name of an agent call kind: the write-up call is `summary` inside the code. */
function callStep(callKind: string): string {
  return callKind === "summary" ? "write-up" : callKind;
}

interface StopPlace { datasetId: string; iteration: number }

/** An error raised after the iteration at its place was recorded (the analysis content step of
 *  `afterIteration`): its step is `content`, and the report says the iteration is recorded. */
export function afterIterationError(error: RunError): RunError {
  return { ...error, where: { ...error.where, step: "content" } };
}

/** An agent failure (authentication, the agent CLI) at an agent call. */
export function agentFailureRunError(e: AgentFailureError, at: StopPlace): RunError {
  return runError({
    kind: e.failure.kind, message: e.failure.message, fix: e.failure.fix,
    where: { step: callStep(e.callKind), ...at, agent: e.agent },
    resumable: true, exitCode: AGENT_FAILURE_EXIT_CODE,
  });
}

/** A usage-limit refusal at an agent call. */
export function usageLimitRunError(e: ProviderUsageLimitError, at: StopPlace): RunError {
  return runError({
    kind: "usageLimit", message: e.refusal.text,
    fix: `wait until the provider's limit resets${e.refusal.at ? ` (refused at ${e.refusal.at})` : ""}, then continue the run`,
    where: { step: callStep(e.callKind), ...at, agent: e.agent },
    resumable: true, exitCode: USAGE_LIMIT_EXIT_CODE,
  });
}

/** The evaluator or the data plane failed: at start-up on the framework's own control programs or
 *  the metric worker's check, or on consecutive candidates for an infrastructure reason. */
export function evaluatorRunError(message: string, where: RunErrorWhere): RunError {
  return runError({
    kind: "evaluator", message,
    fix: "read the message: free disk space for a full disk, repair the Python environment with " +
      "`autosim setup` for a missing package, correct the data paths or the metric code it names; " +
      "`autosim doctor` checks the environment. Then start the run again",
    where, resumable: false, exitCode: INFRASTRUCTURE_FAILURE_EXIT_CODE,
  });
}

/** Iterations in a row ended with failed agent calls. When every failure is the metric worker's,
 *  the error is the evaluator's (the problem's or the goal's metric code). `calls` are the failed
 *  calls of the last iteration. */
export function failedCallsRunError(calls: readonly FailedCall[], at: StopPlace, exitCode: number): RunError {
  const metricOnly = calls.length > 0 && calls.every((c) => c.kind === "metric worker");
  return runError({
    kind: metricOnly ? "evaluator" : "failedCalls",
    message: calls.map((c) => `${c.kind === "summary" ? "write-up" : c.kind}: ${c.cause}`).join("\n"),
    fix: metricOnly
      ? "correct the metric code of the application (metrics/<dataset>.py) so that it runs on the " +
        "candidates' rollouts, then continue the run"
      : "read the causes: for a stall or a time-out, raise AUTOSIM_AGENT_BUDGET_SECONDS or lower reasoning " +
        "effort (for example @high or @medium in --agent); a provider error passes with time; then continue the run",
    where: { step: metricOnly ? "evaluation" : callStep(calls[0]?.kind ?? "generation"), ...at },
    resumable: true, exitCode,
  });
}

/** The same target was rejected before evaluation in consecutive iterations. */
export function stalledSearchRunError(message: string, at: StopPlace): RunError {
  return runError({
    kind: "stalledSearch", message,
    fix: "every later iteration would repeat this rejection: correct its cause, then start the run again " +
      "(--previous-kb keeps the versions found so far)",
    where: { step: "generation", ...at }, resumable: false, exitCode: STALLED_SEARCH_EXIT_CODE,
  });
}
