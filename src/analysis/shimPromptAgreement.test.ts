// What a generation prompt lists, the agent's `autosim` shim accepts: for both problem protocols and
// with the agent's own observe calls able or unable to read the data (no sandbox / sandbox).

import { spawnSync } from "node:child_process";
import { describe, expect, it } from "vitest";

import type { AnalysisContext } from "./method.js";
import { buildAgentPromptDetailed } from "./prompt.js";
import { SHIM_REFUSAL, shimGuard } from "./shimGuard.js";
import { renderAgentSkill, type SkillRunFacts } from "./skill.js";

const ctx = (over: Partial<AnalysisContext> = {}): AnalysisContext => ({
  datasetId: "d", description: null, agent: "a", bestSimulation: null, relatedSimulations: [],
  crossDatasetSimulations: [], deadEnds: [], iteration: 0, language: "python", ...over,
});
const PROFILE = { protocol: "autosim.observation/v1", status: "complete", datasetId: "d", toolName: "profile", toolVersion: "v", scope: "train", parameters: {}, measurements: {}, summary: "s", applicability: { status: "valid", reason: "" }, artifactRefs: [], provenance: {} } as never;
const PREDICT = { kind: "predict", entry: "predict", inputs: ["x"], outputs: ["y"] } as never;
const facts: SkillRunFacts = {
  language: "python", staticFields: false,
  observe: true, mc: "execution", pythonLibs: ["numpy"],
};

/** The `autosim <verb> <sub>` commands a text lists in backticks. */
const listed = (text: string): string[] =>
  [...new Set([...text.matchAll(/`autosim ([a-z]+) ([a-z]+)/g)].map((m) => `${m[1]} ${m[2]}`))];

/** Whether the shim's guard lets `autosim <verb> <sub>` through. */
const accepted = (cmd: string, mode: "read_only" | "read_write" = "read_write"): boolean => {
  const [verb, sub] = cmd.split(" ");
  const r = spawnSync("sh", ["-c", `${shimGuard(mode)}echo ALLOWED`, "guard", verb!, sub!, "ls"], { encoding: "utf8" });
  return r.status === 0 && r.stdout.includes("ALLOWED") && !r.stderr.includes(SHIM_REFUSAL);
};

describe.skipIf(process.platform === "win32")("prompt and shim agree", () => {
  for (const protocol of ["rollout", "predict"] as const) {
    for (const readsData of [true, false]) {
      it(`${protocol}, observe calls ${readsData ? "read the data" : "hidden by the sandbox"}: every listed command is accepted`, () => {
        const c = ctx(protocol === "predict" ? { predict: PREDICT } : {});
        const prompt = buildAgentPromptDetailed(c, {
          kbTools: true, observationTools: true, observationProfile: PROFILE, automaticObservationIds: ["d-o-1"],
          ...(readsData ? {} : { agentObserve: false }),
        }).text;
        const cmds = listed(prompt);
        expect(cmds.length).toBeGreaterThan(0);
        const refused = cmds.filter((cmd) => !accepted(cmd));
        expect(refused).toEqual([]);
        if (protocol === "predict" && readsData) {
          expect(cmds).toEqual(expect.arrayContaining(["observe binned", "observe residual"]));
        }
        if (!readsData) expect(cmds.some((cmd) => cmd.startsWith("observe "))).toBe(false);
      });
    }
  }

  it("every command the skill chapters list is accepted", () => {
    const text = renderAgentSkill(facts).files.map((f) => f.content).join("\n");
    const refused = listed(text).filter((cmd) => !accepted(cmd));
    expect(refused).toEqual([]);
  });

  it("the shim still refuses what no prompt lists", () => {
    expect(accepted("kb seed")).toBe(false);
    expect(accepted("kb journal")).toBe(false);
    expect(accepted("simulation note", "read_only")).toBe(false);
  });
});
