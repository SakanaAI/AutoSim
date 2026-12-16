// The loop's handling of a dataset declared under the `predict` protocol (`protocol/problemProtocol.ts`).
//
// A `predict` problem has examples of input and target arrays, no trajectory. The features of the loop
// that read or render trajectories have nothing to work on for it, so they are switched off for that
// dataset only, and the run records which ones (`PREDICT_SWITCHED_OFF`, written per dataset into
// run.json). Rollout datasets of the same run keep every option as given.
//
// The startup health check of a `predict` dataset is the framework control `train_mean` (the training
// mean of every output, predicted for every example), evaluated through the same evaluator a candidate
// takes. It replaces the persistence and homogenizer rollouts, which need an initial window.

import type { EvalClient } from "../eval/client.js";
import type { EvalRequest, EvalResponse } from "../protocol/evalProtocol.js";
import type { Dataset } from "../protocol/records.js";
import { predictProtocol } from "../protocol/problemProtocol.js";
import type { IterationParams } from "./discovery.js";
import { classifyEvalFailure } from "./infraFailure.js";

/** Features switched off for a `predict` dataset, with the reason recorded in run.json. */
export const PREDICT_SWITCHED_OFF: readonly { feature: string; reason: string }[] = [
  { feature: "in-band persistence and homogenizer controls", reason: "replaced by the train-mean control" },
  { feature: "rollout horizon, horizon curve, and vision residual cards", reason: "there is no trajectory or horizon to roll" },
  { feature: "static fields (--static-fields)", reason: "examples carry their own named inputs" },
  { feature: "agent skill tree in the prompt (--agent-skill)", reason: "its chapters describe the rollout contract; the prompt states the predict contract in full" },
  { feature: "dynamics gate", reason: "a predict evaluation has no dynamics penalty" },
];

/** Whether a dataset record declares the `predict` protocol. */
export function isPredictDataset(dataset: Pick<Dataset, "protocol"> | null | undefined): boolean {
  return predictProtocol(dataset?.protocol) !== null;
}

/** IterationParams overrides for one dataset: empty for a rollout dataset, the rollout-only
 *  switches for a `predict` dataset. Spread last into the iteration parameters. */
export function protocolIterationOverrides(
  dataset: Pick<Dataset, "protocol"> | null | undefined,
): Partial<IterationParams> {
  if (!isPredictDataset(dataset)) return {};
  return {
    // The observation workbench stays as the run sets it: a predict problem has its own tools
    // (`py/autosim_eval/predict_observe.py`: profile, binned, residual on training examples).
    visionState: undefined,
    horizonState: undefined,
    inertState: undefined,
    selectionHorizon: undefined,
    nScoredFields: undefined,
    // `--keep-rollouts` stays as the run sets it: the evaluator stages a predict archive (predictions
    // against targets).
    referenceControls: undefined,
  };
}

/** The train-mean control of a `predict` dataset: its validation RMSE, or the infrastructure failure
 *  that stops the run before iteration 0 (the control needs no agent, so a failure is the
 *  environment's or the problem definition's). */
export interface PredictControl {
  valRmse: number | null;
  failure?: string;
}

export async function evaluatePredictControl(
  evalClient: EvalClient, dataset: Dataset, comparisonCode: string,
): Promise<PredictControl> {
  try {
    const ev = await evalClient.evaluate({
      simulationId: "__control_train_mean__",
      datasetId: dataset.id,
      runCode: "",
      language: "python",
      usedCapabilities: [],
      accessCode: dataset.accessCode,
      comparisonCode,
      fieldNames: dataset.fieldNames,
      staticFieldNames: [],
      exposeStaticFields: false,
      splits: ["train", "val"],
      fit: false,
      feedback: false,
      objective: "rmse",
      protocol: dataset.protocol,
      control: "train_mean",
    });
    if (!ev.ran || ev.valRmse === null) {
      return { valRmse: null, failure: `predict train-mean control did not score: ${ev.message}`.trim() };
    }
    // The metric worker failed on the control: no program's problem or goal metrics can be computed.
    if (ev.metricWorkerFailure) {
      return { valRmse: ev.valRmse, failure: `the metric worker failed on the predict train-mean control: ${ev.metricWorkerFailure.error}` };
    }
    return { valRmse: ev.valRmse };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { valRmse: null, failure: `predict train-mean control threw (${classifyEvalFailure(message)}): ${message}` };
  }
}

/** The refit reading of an admitted program on a `predict` dataset that declares `refitSplits`. */
export interface PredictRefitReading {
  /** Per refit split: fitted parameters, findings, RMSE and metrics (`EvalResponse.refits`). */
  refits: NonNullable<EvalResponse["refits"]>;
  /** The metric hook's `refit_metrics(refits, profile)` values. */
  refitMetrics: Record<string, number | null>;
  /** Flat numeric KB metrics: `refit::<split>::<metric>` and the `refitMetrics` names. */
  metrics: Record<string, number>;
  message: string;
}

/** Fit an admitted program once on each refit split of its `predict` dataset (one fresh evaluator
 *  child per split) and score each fit on validation. Null when the dataset declares no refit splits
 *  or fitting is off; a failed request is a reading with a message and no metrics. */
export async function evaluatePredictRefits(
  evalClient: EvalClient,
  dataset: Dataset,
  candidate: {
    simulationId: string; runCode: string; language: string;
    usedCapabilities: EvalRequest["usedCapabilities"];
    comparisonCode: string; fit: boolean;
    objective: EvalRequest["objective"];
  },
): Promise<PredictRefitReading | null> {
  const predict = predictProtocol(dataset.protocol);
  if (!predict?.refitSplits?.length || !candidate.fit) return null;
  try {
    const ev = await evalClient.evaluate({
      simulationId: candidate.simulationId, datasetId: dataset.id, runCode: candidate.runCode,
      language: candidate.language, usedCapabilities: candidate.usedCapabilities,
      accessCode: dataset.accessCode, comparisonCode: candidate.comparisonCode,
      fieldNames: dataset.fieldNames, staticFieldNames: [], exposeStaticFields: false,
      splits: ["val"], fit: true, feedback: false, objective: candidate.objective,
      protocol: dataset.protocol, refit: true,
    });
    const refits = ev.refits ?? {};
    const refitMetrics = ev.refitMetrics ?? {};
    const metrics: Record<string, number> = {};
    const put = (key: string, v: unknown) => { if (typeof v === "number" && Number.isFinite(v)) metrics[key] = v; };
    for (const [split, r] of Object.entries(refits)) {
      put(`refit::${split}::valRmse`, r.valRmse);
      put(`refit::${split}::trainRmse`, r.trainRmse);
      put(`refit::${split}::valNormalizedRmse`, r.valNormalizedRmse);
      for (const [name, v] of Object.entries(r.metrics ?? {})) put(`refit::${split}::${name}`, v);
      // Cross-period scoring: the fit's scores on each declared held-out split.
      for (const [held, h] of Object.entries(r.heldOut ?? {})) {
        put(`refit::${split}::on::${held}::rmse`, h.rmse);
        put(`refit::${split}::on::${held}::normalizedRmse`, h.normalizedRmse);
        for (const [name, v] of Object.entries(h.metrics ?? {})) put(`refit::${split}::on::${held}::${name}`, v);
      }
      // Scalar fitted parameters (a number, or an entry with a numeric `value`), for the refit table
      // of the prompts; the full `parameters()` record stays in the trace.
      const params = r.parameters;
      if (params && typeof params === "object" && !Array.isArray(params)) {
        for (const [name, v] of Object.entries(params as Record<string, unknown>)) {
          const value = typeof v === "number" ? v
            : v && typeof v === "object" && typeof (v as { value?: unknown }).value === "number"
              ? (v as { value: number }).value : undefined;
          if (/^[A-Za-z_][A-Za-z0-9_.]*$/.test(name)) put(`refit::${split}::param::${name}`, value);
        }
      }
    }
    for (const [name, v] of Object.entries(refitMetrics)) put(name, v);
    return { refits, refitMetrics, metrics, message: ev.message };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { refits: {}, refitMetrics: {}, metrics: {}, message: `predict refit failed: ${message}` };
  }
}
