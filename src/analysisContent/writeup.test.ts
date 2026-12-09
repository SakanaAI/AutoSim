// Write-up content sections: the mapping and discoveries sections of the write-up prompt, the
// split of the reply, and the write-up call's parsing with and without those sections.
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { buildSummaryPrompt, buildSummaryPromptDetailed, type SummaryPromptContext } from "../analysis/summaryPrompt.js";
import { AgentSummary, StubSummary } from "../analysis/iterationCalls.js";
import { checkMapping, extractJsonObject, numberedSource, type Mapping } from "./format.js";
import { PLAIN_SUMMARY_HEADING, buildMappingPrompt, writeupMappingLines, type WriteupMappingTask } from "./prompts.js";
import {
  WRITEUP_DISCOVERIES_HEADING, WRITEUP_MAPPING_HEADING, factsWithAttempt, splitContentSections, splitDiscoveriesSection,
  splitMappingSection, splitPlainSummarySection, WriteupMappings, type CurrentAttempt,
} from "./writeup.js";
import type { RunFacts } from "./facts.js";
import { KB } from "../kb/store.js";

const SOURCE = "import numpy as np\n\n\ndef rollout(initial_window, scalars, dt, n_steps):\n    w = np.asarray(initial_window)\n    return np.stack([w[-1]] * n_steps)\n";

const PARENT_MAPPING: Mapping = {
  schema: "autosim.math-code-mapping/v1", versionId: "d-v1", language: "python", sourceSha256: "0", overview: "Persistence.",
  entries: [{ term: "persistence", category: "numerical scheme", equation: "u_{n+1} = u_n", description: "Repeats the last frame.", lines: [[4, 6]] }],
};

const TASK: WriteupMappingTask = {
  versionLabel: "V2", language: "python",
  dataset: { description: "A field rotated by a fixed angle per step.", fieldNames: ["u", "v"] },
  parent: { label: "d-v1", mapping: PARENT_MAPPING },
  change: "",
  fit: { parameters: { k: { value: 0.25, unit: "1" } }, text: "k fitted" },
};

const context = (extra: Partial<SummaryPromptContext> = {}): SummaryPromptContext => ({
  datasetId: "d", simulationId: "d-v2", admitted: true, tier: "execution", runCode: SOURCE, language: "python",
  parentId: "d-v1", metrics: [{ label: "val RMSE", value: 0.5 }], ...extra,
});

const MAPPING_JSON = JSON.stringify({
  overview: "Repeats the last frame.",
  entries: [{ term: "persistence", category: "numerical scheme", equation: "u_{n+1} = u_n", description: "Repeats the last frame.", lines: [[4, 6]] }],
  parameters: [],
});

describe("the mapping section of a write-up reply", () => {
  it("takes a fenced section off the reply and leaves the write-up as without it", () => {
    const writeup = "### SUMMARY\nA persistence model.\n\n### EXPLANATION MODEL\n$u_{n+1} = u_n$.";
    const reply = `${writeup}\n\n${WRITEUP_MAPPING_HEADING}\n\n\`\`\`json\n${MAPPING_JSON}\n\`\`\`\n`;
    const split = splitMappingSection(reply);
    expect(split.rest).toBe(writeup);
    expect(extractJsonObject(split.mapping!)).toEqual(JSON.parse(MAPPING_JSON));
  });

  it("keeps the closing lines after the section, and reads heading variants", () => {
    const reply = `Summary text.\n\n## Math-to-code mapping:\n\`\`\`json\n${MAPPING_JSON}\n\`\`\`\nBEHAVIOR: holds the last frame\n`;
    const split = splitMappingSection(reply);
    expect(split.rest).toBe("Summary text.\n\nBEHAVIOR: holds the last frame");
    expect(split.mapping).toContain("\"persistence\"");
  });

  it("ends an unfenced section at the next heading", () => {
    const reply = `### SUMMARY\nShort.\n\n${WRITEUP_MAPPING_HEADING}\n${MAPPING_JSON}\n\n### EXPLANATION LIMITS\nNone tested.`;
    const split = splitMappingSection(reply);
    expect(split.mapping).toBe(MAPPING_JSON);
    expect(split.rest).toBe("### SUMMARY\nShort.\n\n### EXPLANATION LIMITS\nNone tested.");
  });

  it("returns the reply unchanged when it has no section", () => {
    expect(splitMappingSection("### SUMMARY\nShort.\n")).toEqual({ rest: "### SUMMARY\nShort.\n", mapping: null });
  });
});

describe("the write-up prompt with a mapping task", () => {
  it("is unchanged without the task, and on a rejected attempt", () => {
    const plain = buildSummaryPrompt(context());
    expect(buildSummaryPrompt(context({ mapping: undefined }))).toBe(plain);
    const rejected = context({ admitted: false, simulationId: undefined });
    expect(buildSummaryPrompt({ ...rejected, mapping: TASK })).toBe(buildSummaryPrompt(rejected));
  });

  it("numbers the source inline and asks for the mapping with the separate call's format and rules", () => {
    const text = buildSummaryPrompt(context({ mapping: TASK }));
    expect(text).toContain(numberedSource(SOURCE));
    expect(text).not.toContain("```python\nimport numpy");
    expect(text).toContain("## Math-to-code mapping of this version");
    expect(text).toContain("## The problem\n\nA field rotated by a fixed angle per step.");
    expect(text).toContain("## The mapping of the parent `d-v1`");
    expect(text).toContain("\"equation\": \"u_{n+1} = u_n\"");
    expect(text).toContain(WRITEUP_MAPPING_HEADING);
    expect(text).toContain("of the numbered listing in `## The candidate`, between 1 and 6.");
    expect(text).toContain("- `term` is a short name in plain words");
    // Without the explanation task the write-up has no fit record, so the mapping section shows it.
    expect(text).toContain("## The run's fit record of this version");
    // The rules are the separate call's rules.
    const separate = buildMappingPrompt({
      facts: { runKey: "r", datasets: [], versions: [], rejected: [], objectiveKey: "valRmse" },
      version: {
        id: "d-v2", label: "V2", datasetId: "d", language: "python", source: SOURCE, parentId: null, parentLabel: null,
        createdAt: "", status: "active", iteration: 1, attemptId: null, metrics: {}, objective: null, summary: "", change: "",
        hypothesis: "", fit: { parameters: {}, text: "" },
      },
      parent: null, parentMapping: null,
    });
    const rule = (t: string) => t.split("\n").filter((l) => l.startsWith("- ") && !l.includes("`lines`") && !l.includes("copy `value`"));
    expect(rule(text).filter((l) => rule(separate).includes(l))).toEqual(rule(separate));
  });

  it("states a root and a parent without a mapping", () => {
    const root = writeupMappingLines({ ...TASK, parent: null }, { lines: 6 }).join("\n");
    expect(root).toContain("This version has no parent: it is the first version of its line.");
    const unmapped = writeupMappingLines({ ...TASK, parent: { label: "d-v1", mapping: null } }, { lines: 6 }).join("\n");
    expect(unmapped).toContain("No mapping of the parent exists yet");
  });
});

describe.skipIf(process.platform === "win32")("the write-up call with the mapping section", () => {
  let bin = "";
  beforeAll(() => { bin = mkdtempSync(join(tmpdir(), "autosim-writeup-map-")); });
  afterAll(() => { rmSync(bin, { recursive: true, force: true }); });

  /** A wrapper that writes `reply.md` and counts its rounds in `rounds.log`. */
  const agent = (name: string, reply: string): string => {
    writeFileSync(join(bin, `${name}.reply`), reply);
    writeFileSync(join(bin, name), `#!${process.execPath}
const fs = require("fs");
fs.readFileSync(0, "utf8");
fs.appendFileSync(${JSON.stringify(join(bin, `${name}.rounds`))}, "x\\n");
fs.writeFileSync("reply.md", fs.readFileSync(${JSON.stringify(join(bin, `${name}.reply`))}, "utf8"));
console.log('{"input_tokens": 100, "output_tokens": 20}');
`);
    chmodSync(join(bin, name), 0o755);
    return name;
  };
  const opts = () => ({ sandbox: false, env: { PATH: `${bin}:${process.env.PATH ?? ""}` } });
  const input = (name: string) => ({ ...context({ mapping: TASK }), agent: name, attemptId: "a1" });

  it("returns the mapping section apart, stores the write-up as without it, and keeps the section in the reply record", async () => {
    const out = await new AgentSummary(opts()).summarize(input(agent("map-ok",
      `A persistence model: $u_{n+1} = u_n$.\n\n${WRITEUP_MAPPING_HEADING}\n\n\`\`\`json\n${MAPPING_JSON}\n\`\`\`\n`)));
    expect(out.summary).toBe("A persistence model: $u_{n+1} = u_n$.");
    expect(checkMapping(extractJsonObject(out.mapping!), { versionId: "d-v2", language: "python", source: SOURCE }).problems).toEqual([]);
    expect(out.call.reply).toContain(WRITEUP_MAPPING_HEADING);
    expect(out.call.attempts).toBe(1);
  });

  it("does not spend the repair round on a missing section", async () => {
    const out = await new AgentSummary(opts()).summarize(input(agent("map-none", "A persistence model.\n")));
    expect(out.summary).toBe("A persistence model.");
    expect(out.mapping).toBeNull();
    expect(out.call.attempts).toBe(1);
  });

  it("has no mapping field when the call was not asked for one", async () => {
    const out = await new AgentSummary(opts()).summarize({ ...context(), agent: agent("map-off", "A persistence model.\n"), attemptId: "a1" });
    expect(out).not.toHaveProperty("mapping");
  });

  it("the stub write-up gives the stub mapping", async () => {
    const out = await new StubSummary().summarize(input("stub"));
    expect(out.summary).toBe("stub summary for d-v2");
    const result = checkMapping(extractJsonObject(out.mapping!), { versionId: "d-v2", language: "python", source: SOURCE });
    expect(result.problems).toEqual([]);
    expect(result.mapping!.overview).toBe("The program V2 advances the state with one update per step.");
  });
});

describe("the discoveries section of the write-up call", () => {
  const FACTS: RunFacts = {
    runKey: "r", objectiveKey: "valRmse",
    datasets: [{ id: "d", description: "A field rotated by a fixed angle per step.", fieldNames: ["u"], deadEnds: [] }],
    versions: [{
      id: "d-v1", label: "V1", datasetId: "d", language: "python", source: SOURCE, parentId: null, parentLabel: null,
      createdAt: "", status: "active", iteration: 0, attemptId: "a0", metrics: { valRmse: 0.5 }, objective: 0.5,
      summary: "Persistence.", change: "", hypothesis: "", fit: { parameters: {}, text: "" },
    }],
    rejected: [],
  };
  const attempt = (over: Partial<CurrentAttempt> = {}): CurrentAttempt => ({
    simulationId: "d-v2", attemptId: "a1", datasetId: "d", iteration: 1, admitted: true, tier: "execution", message: "",
    parentId: "d-v1", language: "python", source: SOURCE, metrics: { valRmse: 0.25, testRmse: 0.1 }, change: "Damp the frame.",
    hypothesis: "", fitParameters: { k: 0.5 }, fitText: "", ...over,
  });

  it("splits the section off with the mapping, and keeps the closing lines", () => {
    const reply = `Summary.\n\n${WRITEUP_MAPPING_HEADING}\n\`\`\`json\n${MAPPING_JSON}\n\`\`\`\n\n${WRITEUP_DISCOVERIES_HEADING}\nThe best version is **V2**.\n\n- a list item\n\nBEHAVIOR: holds the last frame\n`;
    const split = splitContentSections(reply);
    expect(split.rest).toBe("Summary.\n\nBEHAVIOR: holds the last frame");
    expect(split.mapping).toContain("\"persistence\"");
    expect(split.discoveries).toBe("The best version is **V2**.\n\n- a list item");
    expect(splitDiscoveriesSection("Summary.\n")).toEqual({ rest: "Summary.\n", discoveries: null });
    expect(split.plainSummary).toBeNull();
    expect(splitDiscoveriesSection(`S.\n\n${WRITEUP_DISCOVERIES_HEADING}\nText.\nDIRECTION: followed - it does\nBEHAVIOR: holds`))
      .toEqual({ rest: "S.\n\nDIRECTION: followed - it does\nBEHAVIOR: holds", discoveries: "Text." });
  });

  it("splits the plain summary off after the discoveries, with or without a closing line", () => {
    const plain = "The search looks for a program that follows the recorded pattern.";
    const reply = `Summary.\n\n${WRITEUP_DISCOVERIES_HEADING}\nThe best version is **V2**.\n\n${PLAIN_SUMMARY_HEADING}\n${plain}\n\nBEHAVIOR: holds the last frame\n`;
    const split = splitContentSections(reply);
    expect(split.rest).toBe("Summary.\n\nBEHAVIOR: holds the last frame");
    expect(split.discoveries).toBe("The best version is **V2**.");
    expect(split.plainSummary).toBe(plain);
    // A heading written without the hashes, and a section that ends the reply.
    expect(splitPlainSummarySection(`Text.\n\nPLAIN SUMMARY OF THE SEARCH:\n${plain}\n`)).toEqual({ rest: "Text.", plainSummary: plain });
    expect(splitPlainSummarySection("Text.\n")).toEqual({ rest: "Text.\n", plainSummary: null });
  });

  it("adds the current attempt to the facts: an admitted one as a version without test metrics, a rejected one as an attempt", () => {
    const admitted = factsWithAttempt(FACTS, attempt());
    expect(admitted.versions.map((v) => v.label)).toEqual(["V1", "V2"]);
    expect(admitted.versions[1]).toMatchObject({ parentLabel: "V1", objective: 0.25, metrics: { valRmse: 0.25 }, change: "Damp the frame." });
    expect(admitted.versions[1]!.fit.parameters).toEqual({ k: { value: 0.5 } });
    const rejected = factsWithAttempt(FACTS, attempt({ admitted: false, tier: "none", message: "non-finite" }));
    expect(rejected.versions).toHaveLength(1);
    expect(rejected.rejected).toEqual([expect.objectContaining({ label: "V2", parentIds: ["d-v1"], tier: "none", message: "non-finite" })]);
  });

  it("asks for the section on both outcomes, shows the problem once beside the mapping, and is absent without the task", () => {
    const task = { facts: factsWithAttempt(FACTS, attempt()), bestIds: ["d-v2"], mappings: new Map(), limits: ["No test score."] };
    const both = buildSummaryPrompt(context({ mapping: TASK, discoveries: task }));
    expect(both).toContain(WRITEUP_DISCOVERIES_HEADING);
    expect(both).toContain(`follow it with \`${WRITEUP_MAPPING_HEADING}\`, \`${WRITEUP_DISCOVERIES_HEADING}\` and \`${PLAIN_SUMMARY_HEADING}\` below`);
    // The plain summary is asked for last, in the same reply, with no number and no version name.
    expect(both.lastIndexOf(PLAIN_SUMMARY_HEADING)).toBeGreaterThan(both.indexOf("Best version by the run's selection"));
    expect(both).toContain("no numbers, no variable or parameter names, no version names");
    expect(both).toContain("Compare a version only with its parent.");
    expect(both.split("A field rotated by a fixed angle per step.").length - 1).toBe(1);
    expect(both).toContain("Best version by the run's selection: `V2`.");
    const rejected = buildSummaryPrompt(context({ admitted: false, simulationId: undefined, discoveries: task }));
    expect(rejected).toContain(`followed by \`${WRITEUP_DISCOVERIES_HEADING}\` and \`${PLAIN_SUMMARY_HEADING}\` below`);
    expect(rejected).toContain("### The problem");
    expect(buildSummaryPrompt(context())).not.toContain("DISCOVERIES");
  });

  it("keeps the write-up when the content sections are missing, without a repair round", async () => {
    const bin = mkdtempSync(join(tmpdir(), "autosim-writeup-disc-"));
    try {
      writeFileSync(join(bin, "nodisc"), `#!${process.execPath}\nrequire("fs").readFileSync(0, "utf8");\nrequire("fs").writeFileSync("reply.md", "A persistence model.\\n");\n`);
      chmodSync(join(bin, "nodisc"), 0o755);
      const task = { facts: factsWithAttempt(FACTS, attempt()), bestIds: ["d-v2"], mappings: new Map(), limits: [] };
      const out = await new AgentSummary({ sandbox: false, env: { PATH: `${bin}:${process.env.PATH ?? ""}` } })
        .summarize({ ...context({ mapping: TASK, discoveries: task }), agent: "nodisc", attemptId: "a1" });
      expect(out.summary).toBe("A persistence model.");
      expect(out.mapping).toBeNull();
      expect(out.discoveries).toBeNull();
      expect(out.plainSummary).toBeNull();
      expect(out.call.attempts).toBe(1);
    } finally { rmSync(bin, { recursive: true, force: true }); }
  });
});

describe("merged write-up mode: the best version named to the discoveries task", () => {
  // The discoveries text names the version the run reports (`kb.bestSimulation`). The attempt being
  // written up is not stored yet, so it is ranked against the stored best by the same rule: a version
  // whose validation rollout stayed finite ranks before one that went non-finite.
  let dir = "";
  beforeAll(() => { dir = mkdtempSync(join(tmpdir(), "writeup-best-")); });
  afterAll(() => { if (dir) rmSync(dir, { recursive: true, force: true }); });

  const bestFor = (stored: Record<string, number>, attempt: { valRmse: number; finite?: boolean }): string[] => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d", description: "A field.", fieldNames: ["u"] });
    kb.addSimulation({ id: "d-v1", datasetId: "d", runCode: SOURCE, metrics: stored });
    const store = new WriteupMappings(kb, dir, true, {
      runKey: "r", discoveriesWhen: "every", readState: () => ({}), limits: () => [], everyAdmitted: 3,
    });
    const attemptRecord: CurrentAttempt = {
      simulationId: "d-v2", attemptId: "a2", datasetId: "d", iteration: 1, admitted: true, tier: "execution",
      message: "", parentId: "d-v1", language: "python", source: SOURCE, metrics: { valRmse: attempt.valRmse },
      ...(attempt.finite === undefined ? {} : { finite: attempt.finite }), change: "", hypothesis: "", fitParameters: null, fitText: "",
    };
    const task = store.discoveriesTask!(attemptRecord, { final: true });
    kb.close();
    return task?.bestIds ?? [];
  };

  it("keeps the finite stored best over a lower non-finite attempt", () => {
    expect(bestFor({ valRmse: 9.5, valNScoredIc: 8, valNTotalIc: 8 }, { valRmse: 7.2, finite: false })).toEqual(["d-v1"]);
  });

  it("names a finite attempt over a lower non-finite stored best", () => {
    expect(bestFor({ valRmse: 7.2, valNScoredIc: 0, valNTotalIc: 8 }, { valRmse: 9.5, finite: true })).toEqual(["d-v2"]);
  });

  it("ranks by the objective when both are finite, or when the attempt carries no flag", () => {
    expect(bestFor({ valRmse: 9.5, valNScoredIc: 8, valNTotalIc: 8 }, { valRmse: 7.2, finite: true })).toEqual(["d-v2"]);
    expect(bestFor({ valRmse: 9.5 }, { valRmse: 7.2 })).toEqual(["d-v2"]);
    expect(bestFor({ valRmse: 7.2 }, { valRmse: 9.5 })).toEqual(["d-v1"]);
  });
});
