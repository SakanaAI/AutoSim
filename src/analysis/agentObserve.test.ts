// Inside the agent's bubblewrap namespace the dataset roots are empty, so an agent's own
// `autosim observe` call cannot read the data. A prompt then lists no observe command (the
// framework's own profile stays in it), and the skill tree's observation chapter says so. Without
// the sandbox the prompts are as before, byte for byte.

import { describe, expect, it } from "vitest";

import { agentObserveReadsData, bwrapAvailable } from "./agentSandbox.js";
import type { AnalysisContext } from "./method.js";
import { buildAgentPromptDetailed } from "./prompt.js";
import { renderAgentSkill, type SkillRunFacts } from "./skill.js";

const ctx = (over: Partial<AnalysisContext> = {}): AnalysisContext => ({
  datasetId: "d", description: null, agent: "a", bestSimulation: null, relatedSimulations: [],
  crossDatasetSimulations: [], deadEnds: [], iteration: 0, language: "python", ...over,
});
const PROFILE = { protocol: "autosim.observation/v1", status: "complete", datasetId: "d", toolName: "profile", toolVersion: "v", scope: "train", parameters: {}, measurements: {}, summary: "s", applicability: { status: "valid", reason: "" }, artifactRefs: [], provenance: {} } as never;
const opts = { kbTools: true, observationTools: true, observationProfile: PROFILE, automaticObservationIds: ["d-o-1"] };

const facts = (over: Partial<SkillRunFacts> = {}): SkillRunFacts => ({
  language: "python", staticFields: false,
  observe: true, mc: "execution", pythonLibs: ["numpy"], ...over,
});
const chapter = (f: SkillRunFacts, name: string) => renderAgentSkill(f).files.find((x) => x.name.endsWith(name))?.content ?? "";

describe("agent-side observe commands", () => {
  it("can read the data without the agent sandbox, and not inside it", () => {
    expect(agentObserveReadsData(false)).toBe(true);
    expect(agentObserveReadsData(undefined, { AUTOSIM_AGENT_SANDBOX: "none" })).toBe(true);
    expect(agentObserveReadsData(true)).toBe(!bwrapAvailable());
  });

  it("the generation prompt lists no observe command when the sandbox hides the data", () => {
    const on = buildAgentPromptDetailed(ctx(), opts).text;
    const off = buildAgentPromptDetailed(ctx(), { ...opts, agentObserve: false }).text;
    expect(off).not.toMatch(/`autosim observe profile`/);
    expect(off).toContain("there is no `autosim observe` command to rerun it");
    expect(off).toContain("Its result is below:");
    expect(buildAgentPromptDetailed(ctx(), { ...opts, agentObserve: true }).text).toBe(on);
  });

  it("the skill tree's observation chapter names no observe command when the sandbox hides the data", () => {
    const today = chapter(facts(), "observation.md");
    const hidden = chapter(facts({ agentObserve: false }), "observation.md");
    expect(today).toContain("`autosim observe operator`");
    expect(hidden).not.toMatch(/autosim observe /);
    expect(hidden).toContain("`autosim observation ls");
    expect(hidden).toContain("## The `proposal.json` contract");
    expect(hidden).toContain("`parentSimulationIds`");
    expect(hidden).toContain("`observationIds`");
    expect(hidden).toContain("`expectedChanges`");
    expect(chapter(facts({ agentObserve: false }), "contract.md")).not.toContain("with `autosim observe operator`");
    expect(chapter(facts({ agentObserve: true }), "observation.md")).toBe(today);
  });
});
