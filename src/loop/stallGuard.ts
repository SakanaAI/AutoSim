// Stalled-search guard: acting on repeated identical candidate-class rejection.
//
// WHY THIS EXISTS. A run can spend almost every iteration on the identical failing attempt: for
// example, the wrapper's provider spawn fails instantly on every call (a prompt over Linux's
// 131,072-byte per-argument exec limit), and the empty workbench comes back as the same preflight
// rejection of the same simulation id every iteration. The knowledge base records the failure
// correctly — one deduplicated dead-end entry, notes naming the emission failure — but the only
// consumers of those records are LLM prompts, and the one LLM call that could act on the record is
// the call that cannot launch. A search whose only failure-response
// channel is "tell the next LLM call about it" has no defense when the LLM call itself is what
// fails. This guard is the missing non-LLM consumer: it counts OUTCOMES, not notes, so it works
// even when the information channel is the broken part.
//
// WHAT COUNTS. Consecutive iterations whose attempt was rejected without evaluation ever running
// (`tier: none`, `ran: false`) with the SAME target simulation id, REGARDLESS of the failure
// message. A stuck target can alternate rejection texts between turns — for example a
// parent-contract mismatch and an empty emission on one target, which a same-message key resets
// on every flip — and what the streak is measuring is the target never reaching evaluation, not
// the wording of why. Admissions, executed candidates, and a change of target reset the streak —
// those are ordinary search. Infrastructure-class failures are excluded: they have their own guard
// (`INFRA_FAILURE_ABORT_AFTER`), and mixing the two would double-count one condition.
//
// WHY ABORT RATHER THAN DIVERT. For the observed class the cause is deterministic delivery
// failure: every alternative target fails identically, so diverting spends the remaining budget
// proving the same fact N more times. The abort carries a distinct terminal status and exit code so
// a reader of the run sees "the measurement was prevented", never an ordinary completed run with
// nothing admitted.

import type { IterationLog } from "./types.js";

/** How many CONSECUTIVE identical rejections may pass before the run stops.
 *
 *  Not 1 or 2: a candidate-class rejection repeated once can be an ordinary agent slip (the same
 *  malformed emission twice), and the bounded preflight repair already spends a turn inside each
 *  iteration. Five consecutive rejections of the same target with the eval never running has no
 *  observed benign cause, and every further iteration buys nothing while spending a full agent
 *  budget (several minutes per no-op iteration). */
export const STALL_ABORT_AFTER = 5;

/** The run status for a search stopped by this guard. Distinct from `ok` AND from
 *  `infrastructureFailure`: the eval environment may be perfectly healthy while candidate delivery
 *  is deterministically broken, and a reader of the run must be able to tell the two apart. */
export const STALLED_SEARCH_STATUS = "stalledSearch";

/** The PROCESS exit code carrying the status to the scheduler, beside
 *  INFRASTRUCTURE_FAILURE_EXIT_CODE (23) and for the same reason: a job scheduler or script that
 *  reads only the exit status then sees a failure instead of the success an exit 0 reports. 24 is
 *  outside the shell's reserved band (126-128, 128+N) and otherwise unused here. */
export const STALLED_SEARCH_EXIT_CODE = 24;

/** The per-dataset streak counter. Feed it every iteration log in order; `observe` returns the
 *  current streak length (0 when the iteration does not qualify), and the caller compares it to the
 *  run's threshold. State is intentionally per instance: a fresh dataset gets a fresh guard, like
 *  the `consecutiveInfra` counter it sits beside. */
export class StallGuard {
  private key: string | null = null;
  private streak = 0;

  /** The streak as plain data, so a run executed in steps (`autosim iter`) can carry it in the KB. */
  snapshot(): { key: string | null; streak: number } {
    return { key: this.key, streak: this.streak };
  }

  restore(state: { key: string | null; streak: number }): void {
    this.key = state.key;
    this.streak = state.streak;
  }

  observe(log: Pick<IterationLog, "admitted" | "ran" | "tier" | "simulationId" | "evalFailureClass">): number {
    const qualifies = !log.admitted && !log.ran && log.tier === "none" &&
      log.evalFailureClass !== "infrastructure";
    if (!qualifies) {
      this.key = null;
      this.streak = 0;
      return 0;
    }
    const key = log.simulationId;
    if (key === this.key) {
      this.streak += 1;
    } else {
      this.key = key;
      this.streak = 1;
    }
    return this.streak;
  }
}
