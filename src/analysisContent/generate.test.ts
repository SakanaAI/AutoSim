// The analysis-content generation against a wrapper-shaped fake agent: a process that reads the
// prompt on stdin, writes `reply.md`, and prints a token line, as the adapters in `adapters/` do. The wave run in `fixtures/wave-run/` is a minimal run directory (trace,
// candidates, the agent replies, and the expected `analysis-content/`); the notebook package opens
// the same directory and checks the same expected files with its own readers.
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { KB } from "../kb/store.js";
import { AgentContentCaller, StubContentCaller } from "./caller.js";
import { checkStoredMapping, type Mapping, type Tracking } from "./format.js";
import { DISCOVERIES_EVERY_ADMITTED, analysisContentUsage, generateAnalysisContent, recordedNumber, trackedParameters } from "./generate.js";
import type { VersionFacts } from "./facts.js";
import type { WriteupMappingOutcome } from "./writeup.js";

const FIXTURE = new URL("./fixtures/wave-run/", import.meta.url).pathname;
const source = (id: string): string => readFileSync(join(FIXTURE, "candidates", `${id}.py`), "utf8");

let dir: string;
let bin: string;

/** A bundle with the wave KB and its trace: s001 (fixed factor), s002 (fitted factor, child of
 *  s001), and one rejected attempt from s001. `testRmse` is in the KB metrics so that the tests can
 *  check it never reaches a prompt. */
function makeRun(datasetId = "wave"): string {
  const bundle = join(dir, "run");
  rmSync(bundle, { recursive: true, force: true });
  cpSync(FIXTURE, join(dir, "fixture"), { recursive: true });
  const kb = new KB(join(dataDir(bundle), "kb.sqlite"));
  kb.addDataset({ id: datasetId, description: "A decaying scalar field on a grid.", fieldNames: ["x"] });
  kb.addSimulation({ id: `${datasetId}-s001`, datasetId, runCode: source("wave-s001"), language: "python",
    metrics: { valRmse: 0.9, trainRmse: 0.95, testRmse: 0.123456 }, notes: "Fixed decay.", createdAt: "2026-11-15T01:00:00Z" });
  kb.addSimulation({ id: `${datasetId}-s002`, datasetId, runCode: source("wave-s002"), language: "python",
    metrics: { valRmse: 0.4, trainRmse: 0.45 }, notes: "Fitted decay.", createdAt: "2026-11-15T02:00:00Z" });
  kb.addLineage({ childId: `${datasetId}-s002`, parentId: `${datasetId}-s001` });
  kb.close();
  // The fixture's trace, with the dataset id of this run.
  const trace = readFileSync(join(FIXTURE, "trace.jsonl"), "utf8").replaceAll("wave", datasetId);
  writeFileSync(join(bundle, "trace.jsonl"), trace);
  return bundle;
}
const dataDir = (bundle: string): string => {
  mkdirSync(bundle, { recursive: true });
  return bundle;
};

/** A fake wrapper: answers a mapping prompt with `replies/<label>.json` (or `<label>.bad.json` on
 *  the first round when it exists), a discoveries prompt with `replies/discoveries.md`. */
function fakeAgent(name: string, replies: string, extra = ""): string {
  const path = join(bin, name);
  writeFileSync(path, `#!${process.execPath}
const fs = require("fs");
const prompt = fs.readFileSync(0, "utf8");
const repair = prompt.includes("## Correction");
const m = /^# Math-to-code mapping of program version \`([^\`]+)\`/m.exec(prompt);
const dir = ${JSON.stringify(replies)};
let out = "";
if (m) {
  const bad = dir + "/" + m[1] + ".bad.json";
  out = fs.readFileSync(!repair && fs.existsSync(bad) ? bad : dir + "/" + m[1] + ".json", "utf8");
} else if (prompt.startsWith("# What the run has found")) {
  out = fs.readFileSync(dir + "/discoveries.md", "utf8");
}
fs.appendFileSync(dir + "/../calls.log", (m ? m[1] : "discoveries") + (repair ? " repair" : "") + "\\n");
fs.appendFileSync(dir + "/../prompts.log", prompt + "\\n=====\\n");
${extra}
fs.writeFileSync("reply.md", out);
console.log('{"input_tokens": 1000, "output_tokens": 200}');
`);
  chmodSync(path, 0o755);
  return name;
}

const caller = (agent: string) => new AgentContentCaller({
  agent, sandbox: false, env: { PATH: `${bin}:${process.env.PATH ?? ""}` },
});

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "autosim-content-"));
  bin = mkdtempSync(join(tmpdir(), "autosim-content-bin-"));
});
afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
  rmSync(bin, { recursive: true, force: true });
});

const fixed = () => new Date("2026-11-15T03:00:00Z");

describe.skipIf(process.platform === "win32")("analysis content against a wrapper-shaped agent", () => {
  it("writes the mappings, the tracking and the discoveries of the wave run as the fixture holds them", async () => {
    const bundle = makeRun();
    const replies = join(dir, "fixture", "replies");
    const kb = new KB(join(bundle, "kb.sqlite"));
    const report = await generateAnalysisContent({ kb, bundleDir: bundle, runKey: "wave-run", caller: caller(fakeAgent("fake-ok", replies)), now: fixed });
    kb.close();
    expect(report.mapped).toEqual(["wave-s001", "wave-s002"]);
    expect(report.failed).toEqual([]);
    expect(report.discoveries).toBe("written");
    // s002's first reply had a range after the last line and an unknown category: one repair round.
    expect(readFileSync(join(dir, "fixture", "calls.log"), "utf8").trim().split("\n"))
      .toEqual(["s001", "s002", "s002 repair", "discoveries"]);
    const content = join(bundle, "analysis-content");
    // `UPDATE_ANALYSIS_FIXTURE=1` rewrites the expected files from this run (review the diff).
    if (process.env.UPDATE_ANALYSIS_FIXTURE === "1") {
      for (const name of ["mappings", "parameters.json", "discoveries.md", "provenance.json"]) {
        cpSync(join(content, name), join(FIXTURE, "analysis-content", name), { recursive: true });
      }
    }
    for (const id of ["wave-s001", "wave-s002"]) {
      const written = JSON.parse(readFileSync(join(content, "mappings", `${id}.json`), "utf8")) as Mapping;
      const expected = JSON.parse(readFileSync(join(FIXTURE, "analysis-content", "mappings", `${id}.json`), "utf8")) as Mapping;
      expect(written).toEqual(expected);
      expect(checkStoredMapping(written, source(id))).toEqual([]);
    }
    const tracking = JSON.parse(readFileSync(join(content, "parameters.json"), "utf8")) as Tracking;
    expect(tracking).toEqual(JSON.parse(readFileSync(join(FIXTURE, "analysis-content", "parameters.json"), "utf8")));
    // The fitted value is the run's record (0.85), not the agent's reading of the source (0.9).
    expect(tracking.versions[1]!.parameters.gain).toMatchObject({ value: 0.85, fitted: true, valueKind: "recorded" });
    expect(readFileSync(join(content, "discoveries.md"), "utf8")).toBe(readFileSync(join(FIXTURE, "analysis-content", "discoveries.md"), "utf8"));
    const provenance = JSON.parse(readFileSync(join(content, "provenance.json"), "utf8"));
    expect(provenance).toMatchObject({
      schema: "autosim.analysis-content-provenance/v1", generatedBy: "agent", model: "fake-ok", run: "wave-run",
      mappedVersions: ["wave-s001", "wave-s002"], trackedVersions: ["wave-s001", "wave-s002"],
      discoveries: { file: "discoveries.md", generatedBy: "agent", model: "fake-ok" },
    });
    // The child's call is given the parent's mapping; no prompt carries a test-split value.
    const prompts = readFileSync(join(dir, "fixture", "prompts.log"), "utf8");
    expect(prompts).toContain("## The mapping of the parent `s001`");
    expect(prompts).not.toContain("0.123");
    expect(prompts).not.toContain("testRmse");
    // Tokens and time per call are recorded apart from the search's calls.
    expect(analysisContentUsage(bundle)).toMatchObject({ calls: 3, mappingCalls: 2, discoveriesCalls: 1, failedCalls: 0, inputTokens: 3000, outputTokens: 600 });
  });

  it("makes no call when nothing changed, and maps a new version with its parent's mapping", async () => {
    const bundle = makeRun();
    const replies = join(dir, "fixture", "replies");
    const kb = new KB(join(bundle, "kb.sqlite"));
    const agent = caller(fakeAgent("fake-ok", replies));
    await generateAnalysisContent({ kb, bundleDir: bundle, runKey: "wave-run", caller: agent, versions: ["wave-s001"], discoveries: false, now: fixed });
    const again = await generateAnalysisContent({ kb, bundleDir: bundle, runKey: "wave-run", caller: agent, now: fixed });
    expect(again.kept).toEqual(["wave-s001"]);
    expect(again.mapped).toEqual(["wave-s002"]);
    const third = await generateAnalysisContent({ kb, bundleDir: bundle, runKey: "wave-run", caller: agent, now: fixed });
    kb.close();
    expect(third).toMatchObject({ mapped: [], calls: 0, discoveries: "unchanged" });
    expect(third.kept).toEqual(["wave-s001", "wave-s002"]);
  });

  it("records an invalid reply, writes nothing for it, and does not retry it until asked", async () => {
    const bundle = makeRun();
    const replies = join(dir, "fixture", "replies");
    writeFileSync(join(replies, "s002.json"), "not json");
    const kb = new KB(join(bundle, "kb.sqlite"));
    const agent = caller(fakeAgent("fake-bad", replies));
    const first = await generateAnalysisContent({ kb, bundleDir: bundle, runKey: "wave-run", caller: agent, now: fixed });
    expect(first.mapped).toEqual(["wave-s001"]);
    expect(first.failed.map((f) => f.versionId)).toEqual(["wave-s002"]);
    expect(existsSync(join(bundle, "analysis-content", "mappings", "wave-s002.json"))).toBe(false);
    const lines = readFileSync(join(bundle, "analysis-content", "calls.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l));
    expect(lines.find((l) => l.versionId === "wave-s002")).toMatchObject({ ok: false, attempts: 2 });
    const second = await generateAnalysisContent({ kb, bundleDir: bundle, runKey: "wave-run", caller: agent, discoveries: false, now: fixed });
    expect(second).toMatchObject({ calls: 0, skipped: ["wave-s002"] });
    const retried = await generateAnalysisContent({ kb, bundleDir: bundle, runKey: "wave-run", caller: agent, retryFailed: true, discoveries: false, now: fixed });
    kb.close();
    expect(retried.calls).toBe(1);
  });

  it("returns normally when the agent command fails", async () => {
    const bundle = makeRun();
    const kb = new KB(join(bundle, "kb.sqlite"));
    const report = await generateAnalysisContent({ kb, bundleDir: bundle, runKey: "wave-run", caller: caller("no-such-agent-command"), now: fixed });
    kb.close();
    expect(report.mapped).toEqual([]);
    expect(report.failed).toHaveLength(2);
    expect(report.discoveries).toBe("failed");
  });
});

describe.skipIf(process.platform === "win32")("mappings from the write-up reply", () => {
  const handed = (id: string, text: string | null, extra: Partial<WriteupMappingOutcome> = {}): [string, WriteupMappingOutcome] =>
    [id, { simulationId: id, attemptId: `attempt-${id}`, iteration: 1, text, prompt: `# Write the summary for \`${id}\`\n`, attempts: 1, ...extra }];
  const fenced = (file: string): string => "```json\n" + readFileSync(file, "utf8").trim() + "\n```";

  it("stores a usable section in the files of the separate call, without a call", async () => {
    const bundle = makeRun();
    const replies = join(dir, "fixture", "replies");
    const kb = new KB(join(bundle, "kb.sqlite"));
    const fromWriteup = new Map([handed("wave-s001", fenced(join(replies, "s001.json"))), handed("wave-s002", fenced(join(replies, "s002.json")))]);
    const report = await generateAnalysisContent({ kb, bundleDir: bundle, runKey: "wave-run", caller: caller(fakeAgent("fake-ok", replies)), fromWriteup, now: fixed });
    kb.close();
    expect(report).toMatchObject({ mapped: ["wave-s001", "wave-s002"], fromWriteup: ["wave-s001", "wave-s002"], failed: [], calls: 1, discoveries: "written" });
    // Only the discoveries call ran.
    expect(readFileSync(join(dir, "fixture", "calls.log"), "utf8").trim().split("\n")).toEqual(["discoveries"]);
    const content = join(bundle, "analysis-content");
    // The same mapping and tracking files as the separate calls write for the same replies.
    for (const id of ["wave-s001", "wave-s002"]) {
      expect(JSON.parse(readFileSync(join(content, "mappings", `${id}.json`), "utf8")))
        .toEqual(JSON.parse(readFileSync(join(FIXTURE, "analysis-content", "mappings", `${id}.json`), "utf8")));
    }
    expect(JSON.parse(readFileSync(join(content, "parameters.json"), "utf8")))
      .toEqual(JSON.parse(readFileSync(join(FIXTURE, "analysis-content", "parameters.json"), "utf8")));
    // The call record marks the origin; the tokens are the write-up's, so none are counted here.
    const lines = readFileSync(join(content, "calls.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l));
    expect(lines.filter((l) => l.origin === "writeup")).toEqual([
      expect.objectContaining({ kind: "mapping", versionId: "wave-s001", ok: true, origin: "writeup", attemptId: "attempt-wave-s001", inputTokens: null, replySource: "writeup" }),
      expect.objectContaining({ kind: "mapping", versionId: "wave-s002", ok: true, origin: "writeup" }),
    ]);
    expect(readFileSync(join(content, "calls", "0001-mapping-wave-s001.prompt.md"), "utf8")).toContain("# Write the summary for");
    expect(analysisContentUsage(bundle)).toMatchObject({ calls: 1, mappingCalls: 0, discoveriesCalls: 1, fromWriteup: { mapped: 2, failed: 0 } });
    const provenance = JSON.parse(readFileSync(join(content, "provenance.json"), "utf8"));
    expect(provenance.versions["wave-s001"]).toMatchObject({ generatedBy: "agent", model: "fake-ok", origin: "writeup" });
    expect(provenance.methodWriteup).toContain("origin writeup");
  });

  it("runs the separate call when the section is missing or fails a check", async () => {
    const bundle = makeRun();
    const replies = join(dir, "fixture", "replies");
    const kb = new KB(join(bundle, "kb.sqlite"));
    const fromWriteup = new Map([
      handed("wave-s001", "```json\n{\"overview\": \"x\", \"entries\": [{\"term\": \"t\", \"category\": \"magic\", \"equation\": \"u\", \"description\": \"d\", \"lines\": [[1, 999]]}]}\n```"),
      handed("wave-s002", null, { failure: "the write-up reply had no mapping section" }),
    ]);
    const report = await generateAnalysisContent({ kb, bundleDir: bundle, runKey: "wave-run", caller: caller(fakeAgent("fake-ok", replies)), fromWriteup, now: fixed });
    kb.close();
    expect(report).toMatchObject({ mapped: ["wave-s001", "wave-s002"], failed: [] });
    expect(report).not.toHaveProperty("fromWriteup");
    expect(readFileSync(join(dir, "fixture", "calls.log"), "utf8").trim().split("\n")).toEqual(["s001", "s002", "s002 repair", "discoveries"]);
    const lines = readFileSync(join(bundle, "analysis-content", "calls.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l));
    const fromReply = lines.filter((l) => l.origin === "writeup");
    expect(fromReply.map((l) => [l.versionId, l.ok])).toEqual([["wave-s001", false], ["wave-s002", false]]);
    expect(fromReply[0].problems.join("; ")).toMatch(/category "magic"/);
    expect(fromReply[1].failure).toBe("the write-up reply had no mapping section");
    for (const id of ["wave-s001", "wave-s002"]) {
      expect(JSON.parse(readFileSync(join(bundle, "analysis-content", "mappings", `${id}.json`), "utf8")))
        .toEqual(JSON.parse(readFileSync(join(FIXTURE, "analysis-content", "mappings", `${id}.json`), "utf8")));
    }
    // A failed section is not a failed version: nothing is skipped later.
    expect(analysisContentUsage(bundle)).toMatchObject({ calls: 4 - 1, mappingCalls: 2, failedCalls: 0, fromWriteup: { mapped: 0, failed: 2 } });
  });
});

describe("the discoveries rewrite schedule", () => {
  const add = (kb: KB, n: number, valRmse: number): void => {
    const id = `wave-s00${n}`;
    kb.addSimulation({ id, datasetId: "wave", runCode: source("wave-s001"), language: "python", metrics: { valRmse, trainRmse: valRmse },
      notes: "", createdAt: `2026-11-15T0${n}:00:00Z` });
    kb.addLineage({ childId: id, parentId: "wave-s002" });
  };

  it("best-change: when the best version changes, after every third new version, and at the end of a dataset", async () => {
    expect(DISCOVERIES_EVERY_ADMITTED).toBe(3);
    const bundle = makeRun();
    const kb = new KB(join(bundle, "kb.sqlite"));
    const caller = new StubContentCaller();
    const pass = async (iteration: number, final = false) => (await generateAnalysisContent({
      kb, bundleDir: bundle, runKey: "wave-run", caller, iteration, discoveriesWhen: "best-change", ...(final ? { final } : {}), now: fixed,
    })).discoveries;
    const outcomes: string[] = [];
    outcomes.push(await pass(0));               // first text
    add(kb, 3, 0.6); outcomes.push(await pass(1)); // one new version, best unchanged
    add(kb, 4, 0.7); outcomes.push(await pass(2)); // two
    add(kb, 5, 0.8); outcomes.push(await pass(3)); // three new versions
    add(kb, 6, 0.3); outcomes.push(await pass(4)); // a new best version
    add(kb, 7, 0.5); outcomes.push(await pass(5)); // one new version
    outcomes.push(await pass(5, true));         // end of the dataset
    outcomes.push(await pass(5, true));         // nothing changed since
    kb.close();
    expect(outcomes).toEqual(["written", "deferred", "deferred", "written", "written", "deferred", "written", "unchanged"]);
    const text = readFileSync(join(bundle, "analysis-content", "discoveries.md"), "utf8");
    expect(text).toContain("**s006**");
    expect(text.trimEnd().endsWith("_Written after iteration 5 of the run._")).toBe(true);
    const provenance = JSON.parse(readFileSync(join(bundle, "analysis-content", "provenance.json"), "utf8"));
    expect(provenance.discoveries).toMatchObject({ when: "best-change", iteration: 5 });
    const prompts = readdirSync(join(bundle, "analysis-content", "calls")).filter((f) => f.endsWith("-discoveries.prompt.md")).sort();
    expect(prompts).toHaveLength(4);
    expect(readFileSync(join(bundle, "analysis-content", "calls", prompts.at(-1)!), "utf8"))
      .toContain("It is rewritten when the best version changes, after every third new version and at the end of each problem");
  });

  it("every (default): after each pass whose facts changed, without the iteration line", async () => {
    const bundle = makeRun();
    const kb = new KB(join(bundle, "kb.sqlite"));
    const caller = new StubContentCaller();
    const pass = async (iteration: number) => (await generateAnalysisContent({ kb, bundleDir: bundle, runKey: "wave-run", caller, iteration, now: fixed })).discoveries;
    const outcomes = [await pass(0)];
    add(kb, 3, 0.6); outcomes.push(await pass(1));
    outcomes.push(await pass(1));
    kb.close();
    expect(outcomes).toEqual(["written", "written", "unchanged"]);
    expect(readFileSync(join(bundle, "analysis-content", "discoveries.md"), "utf8")).not.toContain("_Written after iteration");
    const provenance = JSON.parse(readFileSync(join(bundle, "analysis-content", "provenance.json"), "utf8"));
    expect(provenance.discoveries).not.toHaveProperty("when");
    expect(provenance).not.toHaveProperty("methodWriteup");
  });
});

describe("stub content", () => {
  it("writes valid files without a model", async () => {
    const bundle = makeRun();
    const kb = new KB(join(bundle, "kb.sqlite"));
    const report = await generateAnalysisContent({ kb, bundleDir: bundle, runKey: "wave-run", caller: new StubContentCaller(), now: fixed });
    kb.close();
    expect(report).toMatchObject({ mapped: ["wave-s001", "wave-s002"], failed: [], discoveries: "written" });
    expect(readdirSync(join(bundle, "analysis-content", "mappings")).sort()).toEqual(["wave-s001.json", "wave-s002.json"]);
  });
});

describe("tracked parameters", () => {
  const version = (fit: VersionFacts["fit"]): VersionFacts => ({
    id: "d-s003", label: "s003", datasetId: "d", language: "julia", source: "", parentId: null, parentLabel: null,
    createdAt: "", status: "active", iteration: null, attemptId: null, metrics: {}, objective: null,
    summary: "", change: "", hypothesis: "", fit,
  });

  it("takes fitted values from the fit record and marks unrecorded ones as starting values", () => {
    const out = trackedParameters([
      { name: "k", value: 0.81, unit: "1/s", fitted: true },
      { name: "D", value: 2e-5, unit: "m^2/s", fitted: false },
      { name: "c", value: 3, fitted: true },
    ], version({ parameters: {}, text: "fitted k = 0.810234 after 12 steps" }));
    expect(out.k).toEqual({ value: 0.81, unit: "1/s", fitted: true, valueKind: "initial" });
    expect(out.D).toEqual({ value: 2e-5, unit: "m^2/s", fitted: false });
    expect(out.c).toMatchObject({ valueKind: "initial", unit: "unknown" });
    const exact = trackedParameters([{ name: "k", value: 0.810234, fitted: true }], version({ parameters: {}, text: "fitted k = 0.810234" }));
    expect(exact.k).toMatchObject({ value: 0.810234, valueKind: "recorded" });
    expect(recordedNumber(1.04894, "scales 1.04894 and 1.08762")).toBe(1.04894);
  });

  it("adds recorded parameters the reply did not name", () => {
    const out = trackedParameters([], version({ parameters: { alpha: { value: 0.2, unit: "1" } }, text: "" }));
    expect(out.alpha).toEqual({ value: 0.2, unit: "1", fitted: true, valueKind: "recorded" });
  });
});
