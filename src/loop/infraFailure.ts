// Infrastructure-class eval failures: telling "the framework could not evaluate anything" apart from
// "this candidate's code threw".
//
// WHY THIS EXISTS. A discovery run can execute its full iteration budget and produce nothing, with
// every iteration recorded as an ordinary failed attempt. The reference case: every iteration runs,
// ZERO candidates ever execute, `bestValRmse = null`, and every dead end carries the same message —
//
//   eval failed: autosim-eval exited 1: [cache] not caching: 2.1 GiB free on
//   /tmp/autosim-split-cache-<run>-<pid> would fall below the 16.0 GiB scratch
//   free-space floor
//
// The machine's local disk is exhausted, so the evaluator refuses its split cache on every attempt.
// Nothing about that is a statement about the agent, yet without this guard the run reports a
// terminal state that reads as an ordinary completed run. The condition is knowable BEFORE
// iteration 0: both framework controls (`__control_persistence__`, `__control_homogenizer__`) fail
// the same way, and they run before any candidate exists, so no iteration or agent budget needs to
// be spent after the answer is available.
//
// THE CLASSIFICATION BOUNDARY, and why it is drawn conservatively.
//
// A false "infrastructure" verdict is much worse than a false "candidate" one: it aborts a healthy
// run and blames the environment for the agent's bug. So this is an ALLOW-LIST of framework-side
// signatures, and the default for anything unmatched is `candidate`. In particular:
//
//   INFRASTRUCTURE (matched here) — conditions of the machine the eval runs on, which no candidate
//   program can cause and none can fix:
//     * the split-cache free-space floor refusing to cache;
//     * the filesystem being full or over quota (ENOSPC / EDQUOT), from either side of the pipe;
//     * the evaluator subprocess never starting at all (spawn failure — a missing or unusable
//       interpreter, a fork failure);
//     * the dataset's access code or the comparison code failing in the evaluator's parent process
//       (`access code failed: ...`, `comparison code failed: ...`). Both are trusted code that runs
//       before the candidate's child starts, so no candidate can cause their failure: a missing or
//       unreadable data file, a data root that moved.
//
//   For the framework's own control programs only (`classifyControlFailure`), also the evaluator's
//   Python environment: a module that does not import. A candidate's own import of a missing
//   package raises the same text, so this signature never applies to a candidate.
//
//   NOT INFRASTRUCTURE (deliberately excluded, though each is tempting):
//     * EVAL TIMEOUTS. A candidate that writes an accidental O(n^4) loop or an unstable substep
//       cadence times out through no fault of the machine. Timeouts are how slow candidate code
//       presents, so treating them as environmental would abort runs for ordinary bad candidates.
//     * OUT OF MEMORY. Same reasoning: a candidate allocating a huge intermediate array is the
//       common cause, and the framework cannot tell that apart from a node under memory pressure
//       from the message alone.
//     * ANY Python exception raised from candidate code, however framework-ish it looks. A
//       traceback reaching this text means the child got far enough to run the program.
//
// Both excluded classes CAN have environmental causes. They are excluded because the message does
// not distinguish them, not because the cause is impossible — and an undecidable signal must not
// drive an abort. If a future signature does distinguish them, it belongs in the allow-list, not in
// a loosened default.

/** What caused an eval to fail, as far as the framework can honestly tell. */
type EvalFailureClass = "infrastructure" | "candidate";

/** The framework-side signatures. Substring matches, case-insensitive; each is a message the
 *  FRAMEWORK emits about its own environment, never text a candidate's program controls. */
const INFRASTRUCTURE_SIGNATURES: ReadonlyArray<{ pattern: string; reason: string }> = [
  // The evaluator's own split-cache free-space floor. The phrase is emitted verbatim by the data
  // plane (`py/autosim_eval/scratch.py`), so it is a precise, framework-owned marker.
  { pattern: "scratch free-space floor", reason: "split-cache free-space floor (node-local disk exhausted)" },
  { pattern: "[cache] not caching", reason: "evaluator refused its split cache (node-local disk)" },
  // Filesystem exhaustion, in either the errno-name or the errno-number form Python prints.
  { pattern: "no space left on device", reason: "filesystem full (ENOSPC)" },
  { pattern: "errno 28", reason: "filesystem full (ENOSPC)" },
  { pattern: "disk quota exceeded", reason: "filesystem quota exhausted (EDQUOT)" },
  { pattern: "errno 122", reason: "filesystem quota exhausted (EDQUOT)" },
  // The child never started: there was no opportunity for candidate code to run at all.
  { pattern: "autosim-eval spawn failed", reason: "evaluator subprocess could not be started" },
  // The trusted access and comparison code failed in the evaluator's parent, before the candidate's
  // child started (`py/autosim_eval/runner.py`).
  { pattern: "access code failed:", reason: "the dataset's access code failed (data access)" },
  { pattern: "access code returned no requested splits", reason: "the dataset's access code returned no data" },
  { pattern: "comparison code failed:", reason: "the comparison code failed" },
];

/** Signatures of the evaluator's Python environment, read only on the framework's control programs. */
const CONTROL_ENVIRONMENT_SIGNATURES: ReadonlyArray<{ pattern: string; reason: string }> = [
  { pattern: "no module named", reason: "a module of the evaluator's Python environment does not import" },
  { pattern: "importerror", reason: "a module of the evaluator's Python environment does not import" },
];

interface EvalFailureVerdict {
  class: EvalFailureClass;
  /** Human-readable cause, present only on an `infrastructure` verdict. */
  reason: string | null;
}

/**
 * Classify an eval failure message. Anything that does not match a known framework-side signature is
 * `candidate` — the conservative default (see the boundary note above).
 *
 * Takes the message rather than the error object because that is what survives to every consumer:
 * the trace's `eval.message`, the dataset's dead-end note and the job log's iteration line are all
 * this string, and none of them re-reads the child's stderr.
 */
export function classifyEvalFailure(message: string | null | undefined): EvalFailureVerdict {
  const text = (message ?? "").toLowerCase();
  if (!text) return { class: "candidate", reason: null };
  for (const { pattern, reason } of INFRASTRUCTURE_SIGNATURES) {
    if (text.includes(pattern)) return { class: "infrastructure", reason };
  }
  return { class: "candidate", reason: null };
}

/** Classify the failure of one of the framework's control programs: the signatures above plus the
 *  evaluator's Python environment, which a control program (it imports only NumPy) cannot cause. */
export function classifyControlFailure(message: string | null | undefined): EvalFailureVerdict {
  const verdict = classifyEvalFailure(message);
  if (verdict.class === "infrastructure") return verdict;
  const text = (message ?? "").toLowerCase();
  for (const { pattern, reason } of CONTROL_ENVIRONMENT_SIGNATURES) {
    if (text.includes(pattern)) return { class: "infrastructure", reason };
  }
  return verdict;
}

/** Convenience predicate. */
export function isInfrastructureFailure(message: string | null | undefined): boolean {
  return classifyEvalFailure(message).class === "infrastructure";
}

/** How many CONSECUTIVE iterations may fail for infrastructure reasons before the run stops.
 *
 *  Not 1: a single transient (a node briefly at its disk floor while another job's scratch drains)
 *  should cost an iteration, not a run. Not large either — the failure mode this guards is a floor
 *  that stays crossed for the whole run, and every iteration after the condition is established buys
 *  nothing while spending an agent budget. Three consecutive is enough to separate a blip from a
 *  standing condition. */
export const INFRA_FAILURE_ABORT_AFTER = 3;

/** The run status a caller emits when the framework, not the agent, is what failed. Distinct from
 *  every ordinary outcome ON PURPOSE: a run with no results must not read as an ordinary one. */
export const INFRASTRUCTURE_FAILURE_STATUS = "infrastructureFailure";

/** The PROCESS exit code that carries that status out to the scheduler.
 *
 *  WHY A CODE AT ALL. The status above is written into `metrics.json`, and nothing else reads it. A
 *  run that aborted on the environment and exited **0** reads as finished to any scheduler or
 *  script that looks only at the exit status.
 *
 *  WHY 23 AND NOT 1. An ordinary crash already exits 1 (the CLI's top-level catch). Sharing that
 *  code would make an environment abort indistinguishable from a framework bug. 23 is
 *  outside the shell's reserved band (126–128, 128+N for signals) and is not otherwise used here.
 *
 *  WHEN IT IS SET. AFTER `metrics.json` and the bundle are finalized and the scratch leases are
 *  released — it is `process.exitCode`, a value for the natural drain, never an early `process.exit`
 *  that would truncate the very artifacts the abort is worth reading for. */
export const INFRASTRUCTURE_FAILURE_EXIT_CODE = 23;
