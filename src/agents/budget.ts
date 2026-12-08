// AutoSim's time-out of one agent call, derived from the adapter's own budget, and the adapter's
// per-attempt limits for that budget.
//
// The adapter (`adapters/headless.sh`) bounds a call by `AUTOSIM_AGENT_BUDGET_SECONDS` seconds
// (default `ADAPTER_TOTAL_BUDGET_S`) and stops its last attempt itself, then prints its output and
// token line. AutoSim's own time-out of the call must come later, or it kills the adapter before the
// adapter reports. The time-out is therefore the adapter budget plus `CALL_TIMEOUT_MARGIN_S`.
//
// Inside the call the adapter stops one attempt at `HARDMAX` seconds, or after `IDLEMAX` seconds
// without output. A budget above the default raises the attempt cap by the difference and the idle
// limit in proportion (`adapterLimits`), so raising the one variable gives a slow agent more time.

/** The adapter's default total budget of one call, in seconds (`adapters/headless.sh` `TOTAL`). */
export const ADAPTER_TOTAL_BUDGET_S = 900;
/** Seconds without output after which the adapter stops an attempt at the default budget
 *  (`adapters/headless.sh` `IDLEMAX`). */
export const ADAPTER_IDLE_LIMIT_S = 420;
/** The adapter's cap of one attempt at the default budget (`adapters/headless.sh` `HARDMAX`). */
export const ADAPTER_ATTEMPT_CAP_S = 720;
/** Seconds by which AutoSim's time-out of a call exceeds the adapter's total budget. */
export const CALL_TIMEOUT_MARGIN_S = 60;
/** The variable that sets the budget of one call. */
export const BUDGET_VARIABLE = "AUTOSIM_AGENT_BUDGET_SECONDS";

/** The time budget of one agent call in seconds: `AUTOSIM_AGENT_BUDGET_SECONDS` when it is a
 *  positive number, else the adapter's default. */
function callBudgetSeconds(env: NodeJS.ProcessEnv): number {
  const total = Number(env.AUTOSIM_AGENT_BUDGET_SECONDS);
  return Number.isFinite(total) && total > 0 ? total : ADAPTER_TOTAL_BUDGET_S;
}

/** AutoSim's time-out of one agent call in milliseconds: the call's budget plus the margin. */
export function callTimeoutMs(env: NodeJS.ProcessEnv): number {
  return (callBudgetSeconds(env) + CALL_TIMEOUT_MARGIN_S) * 1000;
}

/** The limits the adapter applies for the budget in `env`, as `adapters/headless.sh` computes them:
 *  the call budget (whole seconds, at least 15; the default when unset or not a whole number), the
 *  cap of one attempt, and the idle limit of one attempt. */
export function adapterLimits(env: NodeJS.ProcessEnv): { budgetSeconds: number; attemptCapSeconds: number; idleSeconds: number } {
  const raw = env.AUTOSIM_AGENT_BUDGET_SECONDS ?? "";
  let total = /^\d+$/.test(raw) ? Number(raw) : ADAPTER_TOTAL_BUDGET_S;
  if (total < 15) total = 15;
  let cap = ADAPTER_ATTEMPT_CAP_S;
  let idle = ADAPTER_IDLE_LIMIT_S;
  if (total > ADAPTER_TOTAL_BUDGET_S) {
    cap += total - ADAPTER_TOTAL_BUDGET_S;
    idle = Math.floor((idle * total) / ADAPTER_TOTAL_BUDGET_S);
  }
  if (idle >= total) idle = Math.max(10, total - 1);
  return { budgetSeconds: total, attemptCapSeconds: Math.min(cap, total), idleSeconds: idle };
}

/** The sentence a timed-out or stalled call ends with: the variable to raise, the value used, and
 *  the option to lower reasoning effort. */
export function budgetAdvice(env: NodeJS.ProcessEnv): string {
  const set = env.AUTOSIM_AGENT_BUDGET_SECONDS;
  const { budgetSeconds } = adapterLimits(env);
  return `raise ${BUDGET_VARIABLE} (${set !== undefined && set !== "" ? `set to ${set}` : `default ${budgetSeconds}`} s) ` +
    "to give each agent call more time, or lower the agent's reasoning effort (for example @high or @medium)";
}

/** The adapter's record of one attempt, as far as the stop reason reads it (`<stem>.meta.json`). */
interface AttemptStop {
  wrapper?: { stalled: boolean; timedOut: boolean; durationSeconds: number; timeoutSeconds: number };
}

/** Why the adapter stopped the last attempt of a call, when it stopped it (stall or attempt cap), or
 *  null. The text names the budget variable to raise and the value the call used; `what` names the
 *  output the call was waiting for. */
export function wrapperStopReason(rounds: readonly { attempts: readonly AttemptStop[] }[],
  env: NodeJS.ProcessEnv = process.env, what = "a complete reply"): string | null {
  const last = [...rounds].reverse().flatMap((r) => [...r.attempts].reverse())[0];
  const w = last?.wrapper;
  if (!w || (!w.stalled && !w.timedOut)) return null;
  return (w.stalled
    ? `the agent wrapper stopped the attempt after ${w.durationSeconds} s: no output for the stall limit ` +
      `(${adapterLimits(env).idleSeconds} s), before ${what} was written`
    : `the agent wrapper stopped the attempt at its cap of ${w.timeoutSeconds} s, before ${what} was written`) +
    `; ${budgetAdvice(env)}`;
}
