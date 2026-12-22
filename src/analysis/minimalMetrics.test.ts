import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import { KB } from "../kb/store.js";
import { sanitizeObservationProfileForMinimal } from "./agent.js";
import { createAgentKbView } from "./agentKbView.js";
import { buildAgentPromptDetailed } from "./prompt.js";
import { buildSelectionPrompt } from "./selectionPrompt.js";
import { buildSummaryPrompt } from "./summaryPrompt.js";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe("minimalMetrics feedback", () => {
  it("strips specialized fluid/dynamics metrics from agent KB view while preserving primary KB", () => {
    const dir = makeTempDir("autosim-min-kb-");
    const kbPath = join(dir, "kb.sqlite");
    const kb = new KB(kbPath);
    try {
      kb.addDataset({
        id: "cylinder_real",
        description: "flow past cylinder",
        accessCode: "def load_samples(s): pass",
      });
      kb.addSimulation({
        id: "cylinder_real-v1",
        datasetId: "cylinder_real",
        tags: ["navier-stokes"],
        runCode: "def rollout(x, n): return x\n",
        mcTier: "mc1_finite",
        metrics: {
          valRmse: 0.35,
          trainRmse: 0.31,
          testRmse: 0.38,
          oodRmse: 0.44,
          scoredHorizon: 64,
          admissionHorizon: 64,
          admissionValRmse: 0.35,
          valDynamicsPenalty: 0.12,
          valSpectralPenalty: 0.88,
          tempVarRatioMin: 0.45,
          phaseTrackMinIcObs: 0.62,
          valEnergyFraction: 0.77,
          "valForecastSkill::ke": 0.91,
        },
        notes: "vortex shedding base model",
      });
    } finally {
      kb.close();
    }

    const viewDir = makeTempDir("autosim-min-view-");
    const view = createAgentKbView(kbPath, viewDir, { minimalMetrics: true });
    const filteredKb = new KB(view.path);
    try {
      const sim = filteredKb.getSimulation("cylinder_real-v1");
      expect(sim).not.toBeNull();
      expect(sim!.metrics).toEqual({
        valRmse: 0.35,
        trainRmse: 0.31,
        scoredHorizon: 64,
        admissionHorizon: 64,
        admissionValRmse: 0.35,
      });
    } finally {
      filteredKb.close();
    }

    const primaryKb = new KB(kbPath);
    try {
      const sim = primaryKb.getSimulation("cylinder_real-v1");
      expect(sim!.metrics.valDynamicsPenalty).toBe(0.12);
      expect(sim!.metrics.testRmse).toBe(0.38);
    } finally {
      primaryKb.close();
    }
  });

  it("sanitizes observation profiles down to structural metadata", () => {
    const fullProfile = {
      ok: true,
      toolName: "profile",
      toolVersion: "1",
      summary: "Full profile with spectral energy and gradient stats.",
      measurements: {
        dimensions: { spatialShape: [64, 64], fieldCount: 3 },
        dt: 0.1,
        fields: [
          {
            index: 0,
            name: "u",
            role: "velocity",
            range: [-1, 1],
            scale: 0.4,
            spectralCentroid: 3.1,
            energyFraction: 0.8,
          },
        ],
        spectrum: [1, 2],
        dynamics: { x: 1 },
      },
      applicability: { status: "valid" as const, reason: "ok" },
      provenance: {},
    };
    const sanitized = sanitizeObservationProfileForMinimal(fullProfile);
    expect(sanitized.summary).toContain("Minimal profile");
    expect(sanitized.measurements).toEqual({
      dimensions: { spatialShape: [64, 64], fieldCount: 3 },
      dt: 0.1,
      fields: [
        {
          index: 0,
          name: "u",
          role: "velocity",
          range: [-1, 1],
          scale: 0.4,
        },
      ],
    });
  });

  it("withholds specialized metrics and failure diagnostics from selection, modification, and summary prompts", () => {
    const sel = buildSelectionPrompt({
      agent: "codex:gpt-6.3-astra",
      attemptId: "att-1",
      datasetId: "cylinder_real",
      description: "flow past cylinder",
      journal: null,
      iteration: 2,
      discovered: [],
      deadEnds: [],
      metricBests: [],
      language: "python",
      metricsFeedback: "minimal",
      analysisMedia: "video",
      tree: [{
        id: "cylinder_real-v1",
        parents: [],
        tags: ["ns"],
        failureMode: "amplitude_collapse",
        recommendedOperator: "calibrate",
        isCheat: false,
        valRmse: 0.35,
        dyn: 0.12,
        spectral: 0.88,
        summary: "vortex wake decays too quickly after t=20",
      }],
      analyses: [{
        id: "a-1",
        findings: "wake diffuses downstream",
        diagnostics: "temporal variance ratio dropped to 0.3",
        failureMode: "amplitude_collapse",
      }],
    });
    expect(sel).toContain("valRMSE 0.35");
    expect(sel).toContain("summary: vortex wake decays too quickly after t=20");
    expect(sel).not.toContain("dyn=0.12");
    expect(sel).not.toContain("spectral=0.88");
    expect(sel).not.toContain("amplitude_collapse");
    expect(sel).not.toContain("temporal variance ratio dropped to 0.3");

    const baseCtx = {
      datasetId: "cylinder_real",
      description: null,
      agent: "codex:gpt-6.3-astra",
      relatedSimulations: [],
      crossDatasetSimulations: [],
      deadEnds: [],
      iteration: 1,
      language: "python",
    };

    const mod = buildAgentPromptDetailed(
      {
        ...baseCtx,
        stepMode: "build",
        bestSimulation: {
          id: "cylinder_real-v1",
          datasetId: "cylinder_real",
          runCode: "def rollout(x, n): return x\n",
          metrics: {
            valRmse: 0.35,
            trainRmse: 0.31,
            valDynamicsPenalty: 0.12,
            valSpectralPenalty: 0.88,
            terminalVariancePenalty: 0.5,
          },
          tags: [],
          notes: "Observed weak vortex shedding in media clip.",
          createdAt: "2026-12-15T00:00:00Z",
        },
        parentDiagnostics: "spectrum collapsed at k>4",
        horizonProfile: { horizon: 256, rmseByStep: [{ step: 16, rmse: 0.4 }] } as never,
      } as never,
      {
        minimalMetrics: true,
        includeParentNotes: true,
      },
    ).text;
    expect(mod).toContain("val(selection)=0.35");
    expect(mod).toContain("Observed weak vortex shedding in media clip.");
    expect(mod).not.toContain("spectrum collapsed");
    expect(mod).not.toContain("valDynamicsPenalty");
    expect(mod).not.toContain("HORIZON PROFILE");
    expect(mod).not.toContain("AMPLITUDE & TARGET DIFFICULTY");

    const v0 = buildAgentPromptDetailed(
      {
        ...baseCtx,
        iteration: 0,
        bestSimulation: null,
        stepMode: "v0",
        horizonProfile: { horizon: 256, rmseByStep: [{ step: 16, rmse: 0.4 }] } as never,
      } as never,
      {
        minimalMetrics: true,
      },
    ).text;
    expect(v0).not.toContain("HORIZON PROFILE");

    const sum = buildSummaryPrompt({
      datasetId: "cylinder_real",
      admitted: false,
      tier: "B",
      runCode: "def rollout(x, n): return x\n",
      language: "python",
      parentId: "cylinder_real-v1",
      intent: "sharpen advection",
      diagnostics: "phase tracking failed at step 32",
      metrics: [
        { label: "val RMSE", value: 0.41 },
        { label: "phase tracking (worst initial condition)", value: 0.2 },
      ],
      metricsFeedback: "minimal",
    });
    expect(sum).toContain("val RMSE");
    expect(sum).not.toContain("phase tracking failed");
    expect(sum).not.toContain("phase tracking (worst initial condition)");
  });
});
