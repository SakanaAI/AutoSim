// Explicit held-out test reporting across KB persistence, metrics.json, summary.md, terminal
// summaries, and `simulation best`/`show`. Every held-out pass records one of four outcomes:
//   - `scored_fitted`:    finite testRmse with fit() executed at admission depth
//   - `scored_unfitted`:  finite testRmse without fitting (`fitFallback: true` when candidate
//                         defines fit() yet fitting was skipped or failed to execute; `false` when
//                         candidate defines no fit())
//   - `failed`:           held-out evaluation threw or returned no finite testRmse, with reason
//   - `not_run`:          held-out evaluation was skipped or unavailable (e.g. dataset has no test
//                         split, no admitted version, or run ended before held-out evaluation)
//
// Persistence uses split `test` in `simulations.metricValues` and `test*` flat numeric flags in
// `simulations.metrics`, so agent KB views (`agentKbView.ts`) and the agent shim (`agentSafeSim`)
// strip all held-out status records automatically.

import type { KB } from "../kb/store.js";
import { metricValueKey, type MetricValue, type Simulation } from "../protocol/records.js";

export type HeldOutTestStatus = "scored_fitted" | "scored_unfitted" | "failed" | "not_run";

export interface HeldOutTestReport {
  status: HeldOutTestStatus;
  testRmse: number | null;
  fitFallback: boolean;
  reason: string | null;
}

export const HELD_OUT_TEST_MV_KEY = metricValueKey("heldOutTest", "test", "held-out");

const VALID_STATUSES = new Set<HeldOutTestStatus>([
  "scored_fitted",
  "scored_unfitted",
  "failed",
  "not_run",
]);

function isFiniteNumber(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

/** Persist the held-out test outcome onto a simulation row (test-scoped so agents never see it). */
export function recordHeldOutTest(kb: KB, simulationId: string, report: HeldOutTestReport): void {
  const mv: MetricValue = {
    value: isFiniteNumber(report.testRmse) ? report.testRmse : null,
    valid: report.status === "scored_fitted" || (report.status === "scored_unfitted" && !report.fitFallback),
    ratioVsTruth: null,
    note: JSON.stringify({
      status: report.status,
      fitFallback: report.fitFallback,
      reason: report.reason,
    }),
  };
  kb.upsertMetricValues(simulationId, { [HELD_OUT_TEST_MV_KEY]: mv });
  const flags: Record<string, number> = {};
  if (report.status === "scored_fitted") {
    flags.testFitted = 1;
    flags.testFailed = 0;
    flags.testNotRun = 0;
  } else if (report.status === "scored_unfitted") {
    flags.testFitted = 0;
    flags.testFailed = 0;
    flags.testNotRun = 0;
    if (report.fitFallback) flags.testFitFallback = 1;
  } else if (report.status === "failed") {
    flags.testFailed = 1;
    flags.testNotRun = 0;
  } else {
    flags.testNotRun = 1;
    flags.testFailed = 0;
  }
  // A failed re-evaluation must not leave an earlier score on the row.
  const stale = report.testRmse == null
    ? Object.keys(kb.getSimulation(simulationId)?.metrics ?? {}).filter(k =>
      /^(testRmse|testFrmse|testTerminal|testDyn|testSpectral|testVar|terminalHorizon|terminalFailed)/.test(k))
    : [];
  kb.updateSimulationMetrics(simulationId, flags, stale);
}

/** Read an explicitly recorded held-out test outcome from a simulation, or null when absent. */
export function readRecordedHeldOutTest(sim: Simulation | null): HeldOutTestReport | null {
  if (!sim) return null;
  const mv = sim.metricValues?.[HELD_OUT_TEST_MV_KEY];
  if (mv && typeof mv.note === "string" && mv.note.trim().startsWith("{")) {
    try {
      const parsed = JSON.parse(mv.note) as { status?: unknown; fitFallback?: unknown; reason?: unknown };
      if (typeof parsed.status === "string" && VALID_STATUSES.has(parsed.status as HeldOutTestStatus)) {
        const status = parsed.status as HeldOutTestStatus;
        const rmse = isFiniteNumber(sim.metrics.testRmse)
          ? sim.metrics.testRmse
          : (isFiniteNumber(mv.value) ? mv.value : null);
        return {
          status,
          testRmse: status === "scored_fitted" || status === "scored_unfitted" ? rmse : null,
          fitFallback: Boolean(parsed.fitFallback),
          reason: typeof parsed.reason === "string" && parsed.reason.trim() ? parsed.reason.trim() : null,
        };
      }
    } catch {
      /* fall through to flag checks */
    }
  }
  const m = sim.metrics;
  if (m.testFailed === 1) return { status: "failed", testRmse: null, fitFallback: false, reason: null };
  if (m.testNotRun === 1) return { status: "not_run", testRmse: null, fitFallback: false, reason: null };
  if (isFiniteNumber(m.testRmse)) {
    if (m.testFitFallback === 1 || m.terminalFitSkipped === 1) {
      return { status: "scored_unfitted", testRmse: m.testRmse, fitFallback: true, reason: "fit skipped" };
    }
    if (m.testFitted === 1) {
      return { status: "scored_fitted", testRmse: m.testRmse, fitFallback: false, reason: null };
    }
    if (m.testFitted === 0) {
      return { status: "scored_unfitted", testRmse: m.testRmse, fitFallback: false, reason: "candidate defines no fit()" };
    }
  }
  return null;
}

/** Read the held-out test report for a dataset's reported simulation, always returning one of the
 *  four canonical statuses. */
export function readHeldOutTest(
  sim: Simulation | null,
  opts: { noAdmittedReason?: string; notRunReason?: string } = {},
): HeldOutTestReport {
  if (!sim) {
    return {
      status: "not_run",
      testRmse: null,
      fitFallback: false,
      reason: opts.noAdmittedReason ?? "no admitted version",
    };
  }
  const recorded = readRecordedHeldOutTest(sim);
  if (recorded) return recorded;
  if (isFiniteNumber(sim.metrics.testRmse)) {
    return {
      status: "scored_unfitted",
      testRmse: sim.metrics.testRmse,
      fitFallback: false,
      reason: "fit status not recorded",
    };
  }
  return {
    status: "not_run",
    testRmse: null,
    fitFallback: false,
    reason: opts.notRunReason ?? "held-out test not run",
  };
}

/** Render a held-out test outcome in plain technical English for terminal and Markdown views. */
export function formatHeldOutTest(
  report: HeldOutTestReport,
  fmtNum: (v: number | null) => string,
): string {
  switch (report.status) {
    case "scored_fitted":
      return `${fmtNum(report.testRmse)} (fitted)`;
    case "scored_unfitted":
      if (report.fitFallback) {
        return `${fmtNum(report.testRmse)} (unfitted fallback${report.reason ? `: ${report.reason}` : ""})`;
      }
      return `${fmtNum(report.testRmse)} (unfitted; ${report.reason || "candidate defines no fit()"})`;
    case "failed":
      return `failed (${report.reason || "evaluator error"})`;
    case "not_run":
      return `not run (${report.reason || "held-out test not run"})`;
  }
}
