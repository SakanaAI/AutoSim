import { createHash } from "node:crypto";

import {
  EvidenceProposal,
  assessExpectedChanges,
  type PredictionAssessment,
} from "../protocol/proposalProtocol.js";
import type { ObservationResponse } from "../protocol/observationProtocol.js";
import type { Observation } from "../protocol/records.js";

export const CYLINDER_CALIBRATION_DATASET_ID = "wake_sim";
export const CYLINDER_CALIBRATION_PARENT_ID = "wake_sim-s001";
export const CYLINDER_H16_OBSERVATION_ID = "wake_sim-o-h16-response-calibration-v1";

/** A tiny deterministic PNG standing in for the bounded train-only dataset card in the controller test. */
export const CYLINDER_TRAIN_VISUAL_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  "base64",
);

const visualSha256 = createHash("sha256").update(CYLINDER_TRAIN_VISUAL_PNG).digest("hex");

/** Agent-visible train-only card. It contains no held-out values or prescriptive intervention. */
export const CYLINDER_TRAIN_OBSERVATION: ObservationResponse = {
  protocol: "autosim.observation/v1",
  status: "complete",
  datasetId: CYLINDER_CALIBRATION_DATASET_ID,
  toolName: "profile",
  toolVersion: "cylinder-train-card-fixture/1",
  scope: "train",
  parameters: {
    sampleCount: 1,
    inputFrameCount: 4,
    scoredFields: ["u", "v", "p"],
  },
  measurements: {
    fieldRoles: { u: "streamwise_velocity", v: "cross_stream_velocity", p: "pressure" },
    pressureGauge: "per-frame additive offset is non-identifiable",
    visual: {
      artifact: "dataset_observation.png",
      mediaType: "image/png",
      toolVersion: "cylinder-train-visual-fixture/1",
      sha256: visualSha256,
      bytes: CYLINDER_TRAIN_VISUAL_PNG.length,
      width: 1,
      height: 1,
      fields: ["u", "v", "p"],
      fieldIndices: [0, 1, 2],
      frameIndices: [0, 3],
      sampleIndex: 0,
      inputFrameCount: 4,
      outputFrameCount: 0,
      selection: "fixed training sample 0 and input frames 0,3",
      normalization: [
        {
          field: "u",
          kind: "per-field robust p02-p98",
          min: -0.25,
          max: 0.25,
          differenceMin: -0.05,
          differenceMax: 0.05,
        },
        {
          field: "v",
          kind: "per-field robust p02-p98",
          min: -0.2,
          max: 0.2,
          differenceMin: -0.04,
          differenceMax: 0.04,
        },
        {
          field: "p",
          kind: "per-field robust p02-p98",
          min: -1,
          max: 1,
          differenceMin: -0.2,
          differenceMax: 0.2,
        },
      ],
      differencePanel: "last input minus first input; training data only",
    },
  },
  summary:
    "Training card exposes u/v/p roles and a gauge-invariant pressure contract; it contains no hidden targets.",
  applicability: {
    status: "valid",
    reason: "deterministic bounded training fixture",
  },
  artifactRefs: ["dataset_observation.png"],
  provenance: {
    split: "train",
    sampleIds: [0],
    targetValuesExposed: false,
    fixture: "software_contract_only",
  },
};

/**
 * Sanitized parent feedback calibrated from the admitted H16 response-space boundary.
 * Its applicability is deliberately conditional: H16 is shorter than the terminal tonal window and
 * this record does not identify a solver-native mechanism.
 */
export const CYLINDER_H16_OBSERVATION: Observation = {
  id: CYLINDER_H16_OBSERVATION_ID,
  datasetId: CYLINDER_CALIBRATION_DATASET_ID,
  simulationId: CYLINDER_CALIBRATION_PARENT_ID,
  toolName: "cylinder_response_calibration",
  toolVersion: "cylinder-response-calibration/1",
  scope: "val_sanitized",
  parameters: {
    evaluatorSeed: 0,
    rolloutHorizon: 16,
    scoredInitialConditions: 16,
    totalInitialConditions: 16,
    evidenceClass: "response_space_h16",
  },
  measurements: {
    valRmse: 0.049371,
    allFieldRmseVsPersistence: 0.93684,
    centeredPressureRelativeError: 0.3026,
    adjacentFluidPressureGradientError: 0.3848,
    downstreamFluctuationEnergyRatio: 0.54143,
    objectLeakage: 0,
    terminalFrequencyEligible: false,
  },
  summary:
    "H16 is finite with 16/16 coverage and zero leakage, but downstream fluctuation energy is under-dispersed. " +
    "The window is not terminal-frequency eligible and does not localize a native mechanism.",
  applicability: {
    status: "conditional",
    reason: "software calibration only until terminal physical and solver-native localization gates close",
  },
  artifactRefs: [],
  provenance: {
    split: "val_sanitized",
    sourceJob: "job-1",
    targetArraysExposed: false,
    terminalClaimEligible: false,
    physicalLocalizationClaimEligible: false,
  },
  status: "complete",
  createdAt: "2026-07-23T00:00:00.000Z",
};

export const CYLINDER_PARENT_METRICS = {
  valRmse: 0.049371,
} as const;

export const CYLINDER_SUPPORTED_CHILD_METRICS = {
  valRmse: 0.044,
} as const;

export const CYLINDER_CONTRADICTED_CHILD_METRICS = {
  valRmse: 0.052,
} as const;

export function buildCylinderCalibrationProposal(
  observationId = CYLINDER_H16_OBSERVATION_ID,
): EvidenceProposal {
  return EvidenceProposal.parse({
    parentSimulationIds: [CYLINDER_CALIBRATION_PARENT_ID],
    observationIds: [observationId],
    hypothesis:
      "The measured H16 under-dispersion may improve after one bounded fluctuation-preserving wake update.",
    change:
      "Add one bounded wake-fluctuation correction while preserving the calibrated pressure-gauge handling.",
    expectedChanges: {
      valRmse: "decrease",
    },
  });
}

export function assessCylinderCalibrationDelta(
  childMetrics: Record<string, number>,
): Record<string, PredictionAssessment> {
  return assessExpectedChanges(
    buildCylinderCalibrationProposal().expectedChanges,
    CYLINDER_PARENT_METRICS,
    childMetrics,
  );
}
