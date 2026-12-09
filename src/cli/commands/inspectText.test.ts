// `simulation best`, `simulation show` and `analysis ls` print text for a person, JSON with `--json`,
// and JSON inside an agent call (the shim's `AUTOSIM_INTERNAL_AGENT_SHIM=1`) whatever the flags.
import { afterEach, describe, expect, it, vi } from "vitest";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

import { KB } from "../../kb/store.js";
import { recordHeldOutTest } from "../../loop/heldOutTest.js";
import { analysisLs, simulationBest, simulationShow } from "./inspect.js";
import { bundleFacts, formatNumber } from "./inspectText.js";

const dirs: string[] = [];
afterEach(() => {
  vi.restoreAllMocks();
  delete process.env.AUTOSIM_INTERNAL_AGENT_SHIM;
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});

const ATTEMPT = "0f6c2a8e-1d2b-4c3a-9e8f-7a6b5c4d3e2f";

/** A run directory: a KB with two versions and two analyses, a trace, and the admitted attempt's
 *  write-up. `bundle: false` leaves the KB alone in its directory. */
function runDir(o: { bundle?: boolean } = {}): string {
  const dir = mkdtempSync(join(tmpdir(), "autosim-inspect-text-"));
  dirs.push(dir);
  const kb = new KB(join(dir, "kb.sqlite"));
  kb.addDataset({ id: "d", description: "a test problem" });
  kb.addSimulation({
    id: "d-s001", datasetId: "d", runCode: "def rollout():\n    return 2\n",
    metrics: { valRmse: 0.2 }, notes: "first version",
  });
  kb.addSimulation({
    id: "d-s002", datasetId: "d", runCode: "def rollout():\n    return 1\n", mcTier: "execution",
    metrics: { valRmse: 0.0123456, trainRmse: 0.01, testRmse: 0.025 },
    notes: "Advection with a constant speed; the error grows with the horizon.",
  });
  kb.addLineage({ childId: "d-s002", parentId: "d-s001" });
  kb.addAnalysis({
    id: "d-a001", datasetId: "d", findings: "claude:opus@xhigh proposed a simulation",
    hypothesis: "The field moves at a constant speed to the right.", producedSimulationId: "d-s002",
    failureMode: "frozen",
  });
  kb.addAnalysis({
    id: "d-a002", datasetId: "d", findings: "claude:opus@xhigh proposed a simulation",
    diagnostics: "rollout diverged at step 4", producedSimulationId: null,
  });
  kb.close();
  if (o.bundle !== false) {
    const trace = [
      { attemptId: "a-rejected", datasetId: "d", simulationId: "d-s002", eval: { controlPersistenceValRmse: 0.06 }, decision: { admitted: false } },
      { attemptId: ATTEMPT, datasetId: "d", simulationId: "d-s002", eval: { controlPersistenceValRmse: 0.058 }, decision: { admitted: true } },
      { attemptId: "other", datasetId: "e", simulationId: "e-s001", eval: { controlPersistenceValRmse: 9 }, decision: { admitted: true } },
    ];
    writeFileSync(join(dir, "trace.jsonl"), trace.map((e) => JSON.stringify(e)).join("\n") + "\nnot json\n");
    mkdirSync(join(dir, "attempts", ATTEMPT), { recursive: true });
    writeFileSync(join(dir, "attempts", ATTEMPT, "candidate.py"), "def rollout():\n    return 1\n");
    writeFileSync(join(dir, "attempts", ATTEMPT, "reply_summary.md"), "write-up\n");
  }
  return dir;
}

function stdoutOf(fn: () => void): string {
  let text = "";
  vi.spyOn(process.stdout, "write").mockImplementation((chunk: unknown) => {
    text += String(chunk);
    return true;
  });
  try {
    fn();
  } finally {
    vi.restoreAllMocks();
  }
  return text;
}

describe("simulation best and show: text for a person", () => {
  it("best prints the main fields, the persistence value, the bundle paths, the write-up and the program", () => {
    const dir = runDir();
    const text = stdoutOf(() => simulationBest(join(dir, "kb.sqlite"), { dataset: "d" }));
    const lines = text.split("\n");
    expect(lines[0]).toBe("simulation  d-s002");
    expect(text).toContain("dataset     d\n");
    expect(text).toContain("val RMSE    0.01235 (persistence 0.058)\n");
    expect(text).toContain("test RMSE   0.025\n");
    expect(text).toContain(`program     ${join(dir, "attempts", ATTEMPT, "candidate.py")}\n`);
    expect(text).toContain(`write-up    ${join(dir, "attempts", ATTEMPT, "reply_summary.md")}\n`);
    expect(text).toContain("Advection with a constant speed; the error grows with the horizon.");
    // The program as code, not as a JSON string with escapes.
    expect(text).toContain("--- program (python) ---\ndef rollout():\n    return 1\n---\n");
    expect(text).not.toContain("\\n");
    expect(() => JSON.parse(text)).toThrow();
  });

  it("show adds the lineage; a KB without a bundle leaves out the paths and the persistence value", () => {
    const dir = runDir({ bundle: false });
    const text = stdoutOf(() => simulationShow(join(dir, "kb.sqlite"), "d-s002"));
    expect(text).toContain("parents     d-s001\n");
    expect(text).toContain("children    none\n");
    expect(text).toContain("val RMSE    0.01235\n");
    expect(text).not.toContain("persistence");
    expect(text).not.toContain("program  ");
    expect(text).not.toContain("write-up");
  });

  it("show prints the fitted values and, for several channels, the val RMSE per channel beside persistence", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-inspect-fit-"));
    dirs.push(dir);
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "d" });
    kb.addSimulation({ id: "d-s001", datasetId: "d", runCode: "x", mcTier: "execution",
      metrics: { valRmse: 9.5, "valRmsePerChannel::density": 19.09, "valRmsePerChannel::pressure": 0.0319 } });
    kb.close();
    writeFileSync(join(dir, "trace.jsonl"), JSON.stringify({
      attemptId: ATTEMPT, datasetId: "d", simulationId: "d-s001", decision: { admitted: true },
      eval: { controlPersistenceValRmse: 9.6, controlPersistenceValRmsePerChannel: { density: 19.2, pressure: 0.04 },
        fitReturn: "alpha=1, beta=1", fitParameters: null },
    }) + "\n");
    const text = stdoutOf(() => simulationShow(join(dir, "kb.sqlite"), "d-s001"));
    expect(text).toContain("val RMSE     9.5 (persistence 9.6)\n");
    expect(text).toContain("per channel  density 19.09 (persistence 19.2), pressure 0.0319 (persistence 0.04)\n");
    expect(text).toContain("fitted       fit() return: alpha=1, beta=1\n");
  });

  it("best names a dataset without a simulation in one line", () => {
    const dir = runDir();
    expect(stdoutOf(() => simulationBest(join(dir, "kb.sqlite"), { dataset: "none" }))).toBe("no simulation for dataset none\n");
  });

  it("prints explicit held-out test status for fitted, unfitted fallback, failed, and not_run records", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-inspect-heldout-"));
    dirs.push(dir);
    const kbPath = join(dir, "kb.sqlite");
    const kb = new KB(kbPath);
    kb.addDataset({ id: "d" });
    kb.addSimulation({ id: "d-s001", datasetId: "d", runCode: "x", metrics: { valRmse: 0.1, testRmse: 0.2 } });
    recordHeldOutTest(kb, "d-s001", { status: "scored_fitted", testRmse: 0.2, fitFallback: false, reason: null });
    kb.addSimulation({ id: "d-s002", datasetId: "d", runCode: "x", metrics: { valRmse: 0.1, testRmse: 0.3 } });
    recordHeldOutTest(kb, "d-s002", { status: "scored_unfitted", testRmse: 0.3, fitFallback: true, reason: "admissionHorizon missing" });
    kb.addSimulation({ id: "d-s003", datasetId: "d", runCode: "x", metrics: { valRmse: 0.1 } });
    recordHeldOutTest(kb, "d-s003", { status: "failed", testRmse: null, fitFallback: false, reason: "OOM" });
    kb.addSimulation({ id: "d-s004", datasetId: "d", runCode: "x", metrics: { valRmse: 0.1 } });
    recordHeldOutTest(kb, "d-s004", { status: "not_run", testRmse: null, fitFallback: false, reason: "dataset has no test split" });
    kb.close();

    expect(stdoutOf(() => simulationShow(kbPath, "d-s001"))).toContain("test RMSE   0.2 (fitted)\n");
    expect(stdoutOf(() => simulationShow(kbPath, "d-s002"))).toContain("test RMSE   0.3 (unfitted fallback: admissionHorizon missing)\n");
    expect(stdoutOf(() => simulationShow(kbPath, "d-s003"))).toContain("test RMSE   failed (OOM)\n");
    expect(stdoutOf(() => simulationShow(kbPath, "d-s004"))).toContain("test RMSE   not run (dataset has no test split)\n");
  });
});

describe("--json and the agent call print the record", () => {
  it("--json prints the KB row with lineage", () => {
    const dir = runDir();
    const kbPath = join(dir, "kb.sqlite");
    const shown = JSON.parse(stdoutOf(() => simulationShow(kbPath, "d-s002", { json: true })));
    expect(shown.id).toBe("d-s002");
    expect(shown.parents).toEqual(["d-s001"]);
    expect(shown.children).toEqual([]);
    expect(shown.metrics.testRmse).toBe(0.025);
    const best = JSON.parse(stdoutOf(() => simulationBest(kbPath, { dataset: "d", json: true })));
    expect(best.id).toBe("d-s002");
    expect(best.runCode).toBe("def rollout():\n    return 1\n");
    expect(JSON.parse(stdoutOf(() => simulationBest(kbPath, { dataset: "none", json: true })))).toBeNull();
    const analyses = JSON.parse(stdoutOf(() => analysisLs(kbPath, { json: true })));
    expect(analyses.map((a: { id: string }) => a.id).sort()).toEqual(["d-a001", "d-a002"]);
  });

  it("inside an agent call the three commands print JSON without --json, held-out values removed", () => {
    const dir = runDir();
    const kbPath = join(dir, "kb.sqlite");
    process.env.AUTOSIM_INTERNAL_AGENT_SHIM = "1";
    const shown = JSON.parse(stdoutOf(() => simulationShow(kbPath, "d-s002")));
    expect(shown.metrics.valRmse).toBe(0.0123456);
    expect(shown.metrics.testRmse).toBeUndefined();
    expect(JSON.parse(stdoutOf(() => simulationBest(kbPath, { dataset: "d" }))).id).toBe("d-s002");
    expect(Array.isArray(JSON.parse(stdoutOf(() => analysisLs(kbPath, {}))))).toBe(true);
  });
});

describe("analysis ls: one line per analysis", () => {
  it("leads with the hypothesis, else the diagnostics; the author line is left out", () => {
    const dir = runDir();
    const text = stdoutOf(() => analysisLs(join(dir, "kb.sqlite"), {}));
    const lines = text.split("\n").filter((l) => l.startsWith("d-a"));
    expect(lines).toHaveLength(2);
    expect(lines.find((l) => l.startsWith("d-a001"))).toMatch(/^d-a001 +d-s002 +frozen +The field moves at a constant speed to the right\.$/);
    expect(lines.find((l) => l.startsWith("d-a002"))).toMatch(/^d-a002 +rejected +unknown +rollout diverged at step 4$/);
    expect(text).not.toContain("proposed a simulation");
  });

  it("an empty KB says so", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-inspect-text-"));
    dirs.push(dir);
    new KB(join(dir, "kb.sqlite")).close();
    expect(stdoutOf(() => analysisLs(join(dir, "kb.sqlite"), {}))).toBe("no analyses\n");
  });
});

describe("helpers", () => {
  it("bundleFacts keeps the admitted attempt of each version and the last persistence value of the dataset", () => {
    const dir = runDir();
    const facts = bundleFacts(join(dir, "kb.sqlite"), "d");
    expect(facts.persistenceValRmse).toBe(0.058);
    expect([...facts.attemptOf]).toEqual([["d-s002", ATTEMPT]]);
    expect(bundleFacts(join(dir, "missing", "kb.sqlite"), "d").attemptOf.size).toBe(0);
  });

  it("formatNumber uses four significant digits and the exponent form for small and large values", () => {
    expect(formatNumber(0.0123456)).toBe("0.01235");
    expect(formatNumber(3.3e-8)).toBe("3.300e-8");
    expect(formatNumber(12345)).toBe("1.235e+4");
    expect(formatNumber(0)).toBe("0");
    expect(formatNumber(undefined)).toBe("n/a");
  });
});

describe.skipIf(!existsSync(resolve(process.cwd(), "dist/cli/index.js")))("the --json option in the help", () => {
  const CLI = resolve(process.cwd(), "dist/cli/index.js");
  const help = (env: NodeJS.ProcessEnv) =>
    spawnSync(process.execPath, [CLI, "simulation", "show", "--help"], { env: { ...process.env, ...env }, encoding: "utf8" }).stdout;

  it("is listed for a person and left out of the help an agent sees", () => {
    const { AUTOSIM_INTERNAL_AGENT_SHIM: _marker, ...rest } = process.env;
    expect(spawnSync(process.execPath, [CLI, "simulation", "show", "--help"], { env: rest, encoding: "utf8" }).stdout).toContain("--json");
    expect(help({ AUTOSIM_INTERNAL_AGENT_SHIM: "1" })).not.toContain("--json");
  });
});
