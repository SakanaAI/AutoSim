import {
  chmodSync,
  mkdtempSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { AgentAnalysis } from "../analysis/agent.js";
import type { EvalClient } from "../eval/client.js";
import { KB } from "../kb/store.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import { ObservationResponse } from "../protocol/observationProtocol.js";
import { Observation } from "../protocol/records.js";
import { validateProposalEvidence } from "../protocol/proposalProtocol.js";
import { runIteration } from "../loop/discovery.js";
import {
  CYLINDER_CALIBRATION_DATASET_ID,
  CYLINDER_CALIBRATION_PARENT_ID,
  CYLINDER_CONTRADICTED_CHILD_METRICS,
  CYLINDER_H16_OBSERVATION,
  CYLINDER_H16_OBSERVATION_ID,
  CYLINDER_SUPPORTED_CHILD_METRICS,
  CYLINDER_TRAIN_OBSERVATION,
  CYLINDER_TRAIN_VISUAL_PNG,
  assessCylinderCalibrationDelta,
  buildCylinderCalibrationProposal,
} from "./cylinderClosedLoopCalibration.js";

describe.skipIf(process.platform === "win32")("calibrated cylinder closed-loop fixture", () => {
  it("keeps the deterministic train and H16 records inside their software-only evidence boundary", () => {
    expect(ObservationResponse.parse(CYLINDER_TRAIN_OBSERVATION)).toEqual(CYLINDER_TRAIN_OBSERVATION);
    expect(Observation.parse(CYLINDER_H16_OBSERVATION)).toEqual(CYLINDER_H16_OBSERVATION);
    expect(CYLINDER_H16_OBSERVATION).toMatchObject({
      scope: "val_sanitized",
      measurements: {
        valRmse: 0.049371,
        allFieldRmseVsPersistence: 0.93684,
        downstreamFluctuationEnergyRatio: 0.54143,
        terminalFrequencyEligible: false,
      },
      applicability: { status: "conditional" },
      provenance: {
        targetArraysExposed: false,
        terminalClaimEligible: false,
        physicalLocalizationClaimEligible: false,
      },
    });
    expect(JSON.stringify(CYLINDER_TRAIN_OBSERVATION)).not.toMatch(/test|ood/i);
  });

  it("binds the proposal to the exact exposed observation and produces signed deltas", () => {
    const proposal = buildCylinderCalibrationProposal();
    expect(validateProposalEvidence(proposal, {
      exposedObservationIds: [CYLINDER_H16_OBSERVATION_ID],
      selectedParentIds: [CYLINDER_CALIBRATION_PARENT_ID],
    })).toEqual(proposal);
    expect(() => validateProposalEvidence(proposal, {
      exposedObservationIds: ["wake_sim-o-other"],
      selectedParentIds: [CYLINDER_CALIBRATION_PARENT_ID],
    })).toThrow(/not exposed to this attempt/);

    expect(assessCylinderCalibrationDelta(CYLINDER_SUPPORTED_CHILD_METRICS)).toMatchObject({
      valRmse: { parent: 0.049371, child: 0.044, status: "supported" },
    });
    expect(assessCylinderCalibrationDelta(CYLINDER_CONTRADICTED_CHILD_METRICS)).toMatchObject({
      valRmse: { parent: 0.049371, child: 0.052, status: "contradicted" },
    });
  });

  it("repairs one missing proposal before evaluation and persists the measured parent delta", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "cylinder-closed-loop-calibration-"));
    const agentName = "cylinder-calibration-agent";
    const agentPath = join(tempDir, agentName);
    const proposal = JSON.stringify(buildCylinderCalibrationProposal());
    writeFileSync(agentPath, `#!/bin/sh
cat > prompt.txt
grep -q '${CYLINDER_H16_OBSERVATION_ID}' prompt.txt || exit 12
cat > simulation.py <<'PY'
# PARENT: ${CYLINDER_CALIBRATION_PARENT_ID}
# OPERATOR: tune
def rollout(initial_window, scalars, dt, n_steps):
    return initial_window[-1:]
PY
if [ "\${AUTOSIM_INTERNAL_PREFLIGHT_REPAIR:-}" != "1" ]; then
  exit 0
fi
cat > proposal.json <<'JSON'
${proposal}
JSON
`);
    chmodSync(agentPath, 0o755);

    const kb = new KB(":memory:");
    try {
      kb.addDataset({
        id: CYLINDER_CALIBRATION_DATASET_ID,
        description: "calibrated cylinder software fixture",
      });
      kb.addSimulation({
        id: CYLINDER_CALIBRATION_PARENT_ID,
        datasetId: CYLINDER_CALIBRATION_DATASET_ID,
        tags: ["calibration-parent"],
        runCode: "def rollout(initial_window, scalars, dt, n_steps):\n    return initial_window[-1:]",
        metrics: { valRmse: 0.049371 },
      });
      kb.addObservation(CYLINDER_H16_OBSERVATION);

      const method = new AgentAnalysis({
        env: { PATH: `${tempDir}:${process.env.PATH ?? ""}` },
        sandbox: false,
        observationTools: true,
        loadObservationProfile: async (_datasetId, visualOutPath) => {
          writeFileSync(visualOutPath!, CYLINDER_TRAIN_VISUAL_PNG);
          return CYLINDER_TRAIN_OBSERVATION;
        },
      });
      let evaluations = 0;
      const evalClient: EvalClient = {
        async evaluate() {
          evaluations++;
          return EvalResponse.parse({
            ran: true,
            shapeOk: true,
            finite: true,
            valRmse: CYLINDER_SUPPORTED_CHILD_METRICS.valRmse,
            rolloutHorizon: 16,
            valNScoredIc: 16,
            valNTotalIc: 16,
            message: "deterministic response-space fixture",
          });
        },
      };

      const result = await runIteration(
        { kb, evalClient, method },
        {
          datasetId: CYLINDER_CALIBRATION_DATASET_ID,
          iteration: 0,
          agent: agentName,
          modelLang: "python",
          workbenchMode: true,
        },
      );

      expect(result).toMatchObject({
        admitted: true,
        preflightRepairs: 1,
      });
      expect(evaluations).toBe(1);
      const child = kb.getSimulation("wake_sim-s002");
      expect(child?.metrics.valRmse).toBe(CYLINDER_SUPPORTED_CHILD_METRICS.valRmse);

      const analysis = kb.listAnalyses({ datasetId: CYLINDER_CALIBRATION_DATASET_ID })[0];
      expect(analysis).toMatchObject({
        producedSimulationId: "wake_sim-s002",
        observationIds: [CYLINDER_H16_OBSERVATION_ID],
        predictionResults: {
          valRmse: { parent: 0.049371, child: 0.044, status: "supported" },
        },
      });
      const delta = kb.listObservations({
        datasetId: CYLINDER_CALIBRATION_DATASET_ID,
        status: "complete",
      }).find((observation) => observation.toolName === "parent_delta");
      expect(delta).toMatchObject({
        simulationId: "wake_sim-s002",
        scope: "val_sanitized",
        measurements: {
          predictions: {
            valRmse: { parent: 0.049371, child: 0.044, status: "supported" },
          },
          coverage: {
            rolloutHorizon: 16,
            scoredInitialConditions: 16,
            totalInitialConditions: 16,
            finite: true,
            shapeOk: true,
          },
        },
        applicability: {
          status: "valid",
          reason: "all declared metrics measured",
        },
      });
    } finally {
      kb.close();
      rmSync(tempDir, { recursive: true, force: true });
    }
  });
});
