// AutoSim's time-out of one agent call, derived from the adapter's own budget.
//
// The adapter (`adapters/headless.sh`) bounds a call by `AUTOSIM_AGENT_BUDGET_SECONDS` seconds
// (default `ADAPTER_TOTAL_BUDGET_S`) and stops its last attempt itself, then prints its output and
// token line. AutoSim's own time-out of the call must come later, or it kills the adapter before the
// adapter reports. The time-out is therefore the adapter budget plus `CALL_TIMEOUT_MARGIN_S`.

/** The adapter's default total budget of one call, in seconds (`adapters/headless.sh` `TOTAL`). */
export const ADAPTER_TOTAL_BUDGET_S = 660;
/** Seconds without output after which the adapter stops an attempt (`adapters/headless.sh` `IDLEMAX`). */
export const ADAPTER_IDLE_LIMIT_S = 240;
/** Seconds by which AutoSim's time-out of a call exceeds the adapter's total budget. */
export const CALL_TIMEOUT_MARGIN_S = 60;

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
