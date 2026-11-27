// The language registry: one profile per simulation language the data plane runs. `RunSpec` refuses
// any other id at parse time (`protocol/simulationLang.test.ts`).

import { describe, expect, it } from "vitest";
import { buildAgentPromptDetailed } from "../prompt.js";
import { languageProfile } from "./profile.js";
import type { AnalysisContext } from "../method.js";
import { DEFAULT_SIMULATION_LANG, SUPPORTED_SIMULATION_LANGS } from "../../protocol/simulationLang.js";

const ctx = (over: Partial<AnalysisContext> = {}): AnalysisContext => ({
  datasetId: "d",
  description: "a dataset",
  agent: "a",
  bestSimulation: null,
  relatedSimulations: [],
  crossDatasetSimulations: [],
  deadEnds: [],
  iteration: 0,
  ...over,
});

describe("language profile registry", () => {
  it("declares one profile per supported id, each with its own fence tag and signatures", () => {
    for (const id of SUPPORTED_SIMULATION_LANGS) {
      const p = languageProfile(id);
      expect(p.id).toBe(id);
      expect(p.fenceTag.length).toBeGreaterThan(0);
      expect(p.rolloutSignature("a, b")).toContain("rollout(a, b)");
      expect(p.fitWorkedExample().length).toBeGreaterThan(50);
    }
    expect(languageProfile("julia").fenceTag).toBe("julia");
    expect(languageProfile("julia").rolloutSignature("w")).toBe("function rollout(w)");
    expect(languageProfile("python").rolloutSignature("w")).toBe("def rollout(w):");
    expect(languageProfile("julia").solutionFile).toBe("simulation.jl");
  });

  it("resolves an unset language to the run default (python) and an unrecognised one to python", () => {
    expect(languageProfile(undefined).id).toBe(DEFAULT_SIMULATION_LANG);
    expect(DEFAULT_SIMULATION_LANG).toBe("python");
    expect(buildAgentPromptDetailed(ctx()).text).toContain("def rollout(");
    expect(buildAgentPromptDetailed(ctx()).text).not.toContain("function rollout(");
    expect(languageProfile("nonesuch").id).toBe("python");
  });

  it("keeps every SUPPORTED profile renderable", () => {
    for (const id of SUPPORTED_SIMULATION_LANGS) {
      expect(buildAgentPromptDetailed(ctx({ language: id })).text).toContain("rollout contract");
    }
  });
});
