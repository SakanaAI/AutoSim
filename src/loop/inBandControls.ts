// In-band trivial controls. Every run evaluates TWO parameter-free baselines once per dataset,
// through the IDENTICAL eval path a candidate takes (same access code, comparison harness, seed,
// splits, horizon, scored channels), and surfaces their scores as REFERENCE metrics in the prompt and
// the trace. They are never a gate or a selection input — expose metrics, never impose a scalar.
//
// Why in-band and why every run: a spatially uniform predictor can beat the search's best candidate
// on `valRmse` at every horizon, and only controls run beside the candidates show it. Two evals per
// dataset are enough. Report `valRmse / homogenizerRmse` beside `valRmse`, never instead of it.
//
//   persistence  — hold the last observed frame for the whole horizon (the standard floor).
//   homogenizer  — emit that frame's per-channel spatial mean, constant in space AND time. It uses no
//                  target information, so it is a legitimate candidate-side rollout, and it is the
//                  strongest "predict nothing but the average" control.

import type { EvalClient } from "../eval/client.js";
import type { Dataset } from "../protocol/records.js";
import { classifyControlFailure } from "./infraFailure.js";

/** The two control rollouts, as ordinary `rollout`-contract Python, run automatically on every
 *  dataset. Both accept the optional static-fields 5th argument so a
 *  static-fields run does not reject them on arity. */
const PERSISTENCE_CODE = `import numpy as np
def rollout(initial_window, scalars, dt, n_steps, static_fields=None):
    last = np.asarray(initial_window)[-1]
    return np.repeat(last[None, ...], int(n_steps), axis=0)
`;

const HOMOGENIZER_CODE = `import numpy as np
def rollout(initial_window, scalars, dt, n_steps, static_fields=None):
    last = np.asarray(initial_window)[-1]
    axes = tuple(range(last.ndim - 1))  # average over every spatial axis, per channel
    mean = last.mean(axis=axes, keepdims=True)
    frame = np.broadcast_to(mean, last.shape)
    return np.repeat(frame[None, ...], int(n_steps), axis=0)
`;

/** One control's reading, as much of it as is comparable across a run. Null members mean the control
 *  did not score (it should always run, but a null must never masquerade as a real 0). */
interface ControlReading {
  trainRmse?: number | null;
  trainRmsePerChannel?: Record<string, number> | null;
  valRmse: number | null;
  /** The same validation RMSE per scored channel, keyed by field name, so a candidate's channel can
   *  be read against the control's. Null when the control did not score. */
  valRmsePerChannel: Record<string, number> | null;
  terminalRmse: number | null;
  valVariancePenalty: number | null;
  valDynamicsPenalty: number | null;
  valStructuralAmplification: number | null;
  terminalStateCorrelation: number | null;
  /** The control's own PER-STEP error curve. Retained because a candidate's curve is only readable
   *  against the control STEP BY STEP: the homogenizer's curve is near-flat but not exactly flat, and
   *  comparing an early step against a horizon-pooled control level would misplace the step at which
   *  the candidate stops beating it. Null when the control did not score. */
  valPerStepRmse: number[] | null;
  /** The control's application metrics on validation (a dataset's metric hook), when the dataset
   *  declares one. Reported beside candidates as a reference column; never a gate input. */
  forecastSkill?: Record<string, number | null> | null;
  /** The eval failure message, when this control did not score. Null on a control that scored.
   *
   *  Retained because THE REASON A CONTROL FAILED IS THE MOST INFORMATIVE SIGNAL THE RUN HAS AT
   *  STARTUP. These two rollouts are framework-authored, parameter-free and run before any
   *  candidate exists, so if THEY cannot be evaluated, nothing about the failure can be attributed
   *  to agent behaviour, and the run need not spend iterations proving a fact both controls
   *  established before iteration 0. */
  error: string | null;
  /** Whether that failure was infrastructure-class (see `infraFailure.ts`). False on a control that
   *  scored, and false on a failure whose cause could not be established as framework-side. */
  infrastructure: boolean;
  /** The metric worker's own failure on this control (`EvalResponse.metricWorkerFailure`), if any. */
  metricWorkerFailure?: string | null;
}

export interface InBandControls {
  persistence: ControlReading;
  homogenizer: ControlReading;
}

function reading(ev: {
  trainRmse?: number | null; trainRmsePerChannel?: Record<string, number> | null;
  valRmse: number | null; valRmsePerChannel?: Record<string, number> | null; terminalRmse: number | null;
  valVariancePenalty: number | null; valDynamicsPenalty: number | null;
  valStructuralAmplification: number | null; terminalStateCorrelation: number | null;
  valPerStepRmse?: number[] | null;
  valForecastSkill?: Record<string, number | null> | null;
  metricWorkerFailure?: { error: string } | null;
}): ControlReading {
  return {
    trainRmse: ev.trainRmse ?? null,
    trainRmsePerChannel: ev.trainRmsePerChannel ?? null,
    valRmse: ev.valRmse,
    valRmsePerChannel: ev.valRmsePerChannel ?? null,
    terminalRmse: ev.terminalRmse,
    valVariancePenalty: ev.valVariancePenalty,
    valDynamicsPenalty: ev.valDynamicsPenalty,
    valStructuralAmplification: ev.valStructuralAmplification,
    terminalStateCorrelation: ev.terminalStateCorrelation,
    valPerStepRmse: ev.valPerStepRmse ?? null,
    ...(ev.valForecastSkill != null ? { forecastSkill: ev.valForecastSkill } : {}),
    ...(ev.metricWorkerFailure ? { metricWorkerFailure: ev.metricWorkerFailure.error } : {}),
    error: null,
    infrastructure: false,
  };
}

/** Evaluate persistence + homogenizer once for a dataset, at the SAME selection horizon and treatment
 *  a candidate would see this iteration. Cheap (two rollouts, no fit, no feedback), and only the VAL
 *  split is scored — the controls are a reference point, not a held-out generalization measure. Any
 *  eval failure yields a null reading rather than throwing: a missing reference must never fail a run. */
export async function evaluateInBandControls(
  evalClient: EvalClient,
  dataset: Dataset,
  comparisonCode: string,
  opts: {
    selectionHorizon?: number; nScoredFields?: number; staticFields?: boolean;
  },
): Promise<InBandControls> {
  const one = async (id: string, runCode: string): Promise<ControlReading> => {
    try {
      const ev = await evalClient.evaluate({
        simulationId: id,
        datasetId: dataset.id,
        runCode,
        language: "python",
        usedCapabilities: [],
        accessCode: dataset.accessCode,
        comparisonCode,
        fieldNames: dataset.fieldNames,
        staticFieldNames: dataset.staticFieldNames,
        exposeStaticFields: opts.staticFields === true,
        splits: ["val", "train"],
        fit: false,
        feedback: false,
        objective: "rmse",
        nScoredFields: opts.nScoredFields,
        ...(opts.selectionHorizon !== undefined ? { rolloutHorizon: opts.selectionHorizon } : {}),
      });
      // A control the evaluator reports as not run for an infrastructure reason (the access code
      // could not read the data): the same signal as a failed eval call.
      const refused = !ev.ran && ev.message ? classifyControlFailure(ev.message) : null;
      if (refused?.class === "infrastructure") {
        process.stderr.write(`[controls] ${id} did not run for ${dataset.id} (INFRASTRUCTURE: ${refused.reason}): ${ev.message}\n`);
        return { ...reading(ev), error: ev.message, infrastructure: true };
      }
      return reading(ev);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const verdict = classifyControlFailure(message);
      // Still non-fatal HERE — a missing reference metric must never fail a run, and that policy is
      // unchanged. What changed is that the reason now travels out of this function instead of dying
      // in the log, so the caller can decide whether the run has any chance of producing anything.
      process.stderr.write(
        `[controls] ${id} eval failed for ${dataset.id} (non-fatal, control omitted` +
        `${verdict.class === "infrastructure" ? `; INFRASTRUCTURE: ${verdict.reason}` : ""}): ` +
        `${message}\n`,
      );
      return { trainRmse: null, trainRmsePerChannel: null, valRmse: null, valRmsePerChannel: null, terminalRmse: null, valVariancePenalty: null,
               valDynamicsPenalty: null, valStructuralAmplification: null,
               terminalStateCorrelation: null, valPerStepRmse: null,
               error: message, infrastructure: verdict.class === "infrastructure" };
    }
  };
  const [persistence, homogenizer] = await Promise.all([
    one("__control_persistence__", PERSISTENCE_CODE),
    one("__control_homogenizer__", HOMOGENIZER_CODE),
  ]);
  return { persistence, homogenizer };
}

/**
 * A STARTUP HEALTH SIGNAL: could the framework evaluate its own controls?
 *
 * True only when BOTH controls failed for infrastructure reasons. Both, not either — the two
 * rollouts go through the same eval path, so a genuine environment failure takes both, whereas one
 * failing alone points at something specific to that rollout and is not evidence about the machine.
 *
 * This is the strongest pre-iteration statement available about a run's viability. These programs
 * are framework-authored, parameter-free and evaluated before any candidate exists, so their failure
 * cannot be attributed to agent behaviour — which is what makes acting on it safe.
 *
 * Returns null when there is nothing to report (controls scored, controls were disabled, or the
 * failures were not classifiable as framework-side).
 */
export function controlsInfrastructureFailure(controls: InBandControls | undefined): string | null {
  if (!controls) return null; // `inBandControls: false` — no signal was collected, so none is claimed
  const { persistence, homogenizer } = controls;
  if (!persistence.infrastructure || !homogenizer.infrastructure) return null;
  return "both framework controls failed to evaluate for infrastructure reasons — "
    + `__control_persistence__: ${persistence.error} | __control_homogenizer__: ${homogenizer.error}`;
}

/** The metric worker failed on a framework control: the problem's and the goal's metrics cannot be
 *  computed in this environment, so no candidate's can either. A start-up stop, like
 *  `controlsInfrastructureFailure`, but one failing control is enough: the worker runs the same way
 *  for every program. */
export function controlsMetricWorkerFailure(controls: InBandControls | undefined): string | null {
  if (!controls) return null;
  for (const [id, c] of [["__control_persistence__", controls.persistence], ["__control_homogenizer__", controls.homogenizer]] as const) {
    if (c.metricWorkerFailure) return `the metric worker failed on the framework control ${id}: ${c.metricWorkerFailure}`;
  }
  return null;
}
