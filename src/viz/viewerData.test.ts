// The viewer data of a real run: the starter application `examples/damped-wave`, staged, searched for
// three iterations by the scripted persistence agent (no model call) with the real evaluator; the
// modification call of the second iteration writes a program whose fit() raises, so the run also
// records a rejected attempt. Then the data plane reads the run directory into the viewer's files.
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { exampleCopy } from "../cli/commands/example.js";
import { KB } from "../kb/store.js";
import { packageRoot } from "../util/pythonPlane.js";
import { exportViewerData, VIEWER_DATA_SCHEMA } from "./viewerData.js";

const python = process.env.AUTOSIM_EVAL_PYTHON;

// Runs the CI persistence stub and, on the second modification call, adds a fit() that
// raises. The agent environment carries no test variable, so the agent path sits in a file beside it.
const AGENT = String.raw`#!/usr/bin/env node
const fs = require("fs"), path = require("path"), { execFileSync } = require("child_process");
const prompt = fs.readFileSync(0, "utf8");
const first = prompt.trim().split("\n")[0] || "";
const persistence = fs.readFileSync(path.join(__dirname, ".persistence"), "utf8").trim();
const generation = !/^# (Review the work so far|Math-to-code mapping|What the run has found|Write the summary for|Record what was tried)/.test(first);
const counter = path.join(__dirname, ".generations");
const n = generation ? (fs.existsSync(counter) ? Number(fs.readFileSync(counter, "utf8")) : 0) + 1 : 0;
if (generation) fs.writeFileSync(counter, String(n));
process.stdout.write(execFileSync(process.execPath, [persistence], { input: prompt }));
if (n === 2) {
  fs.appendFileSync("simulation.py", "\n\ndef fit(train):\n    raise ValueError(\"the test agent's fit fails on purpose\")\n");
  if (fs.existsSync("proposal.json")) {
    const p = JSON.parse(fs.readFileSync("proposal.json", "utf8"));
    p.change = "Fit a decay rate before repeating the last frame.";
    fs.writeFileSync("proposal.json", JSON.stringify(p));
  }
}
`;

const readJson = (path: string) => JSON.parse(readFileSync(path, "utf8")) as Record<string, any>;

describe.skipIf(!python || process.platform === "win32")("viewer data of a run of the damped-wave starter", () => {
  let root = "";
  let runDir = "";
  let out = "";
  let bundle: Record<string, any> = {};

  beforeAll(async () => {
    root = mkdtempSync(join(tmpdir(), "autosim-viewer-data-"));
    const app = exampleCopy(join(root, "damped-wave"), "damped-wave", { stage: true });
    const agentDir = join(root, "agent");
    mkdirSync(agentDir);
    writeFileSync(join(agentDir, "agent.cjs"), AGENT);
    chmodSync(join(agentDir, "agent.cjs"), 0o755);
    writeFileSync(join(agentDir, ".persistence"), join(packageRoot(), ".github", "scripts", "persistence-agent.cjs"));
    runDir = join(root, "runs", "wave");
    const run = spawnSync(process.execPath, [
      join(packageRoot(), "dist", "cli", "main.js"), "run", "--app", join(app, "autosim"), "--datasets", "damped_wave",
      "--agent", join(agentDir, "agent.cjs"), "--iterations", "3", "--kb", join(runDir, "kb.sqlite"), "--quiet",
    ], { cwd: app, encoding: "utf8", env: { ...process.env, AUTOSIM_AGENT_SANDBOX: "none", AUTOSIM_APP_DIR: "" } });
    if (run.status !== 0) throw new Error(`autosim run exited ${run.status}:\n${run.stderr.slice(-3000)}`);
    out = join(root, "viewer");
    const result = await exportViewerData({ runDir, outDir: out });
    expect(result.warnings).toEqual([]);
    bundle = readJson(join(out, "wave", "run.json"));
  }, 300_000);
  afterAll(() => { if (root) rmSync(root, { recursive: true, force: true }); });

  it("lists the run in runs.json and writes its files under the run's key", () => {
    const index = readJson(join(out, "runs.json"));
    expect(index.schema).toBe(VIEWER_DATA_SCHEMA);
    expect(index.runs).toEqual([{
      key: "wave", title: "Damped travelling wave (starter)", label: "Damped travelling wave (starter)",
      description: expect.stringMatching(/^Synthetic data for the application template\./), datasetId: "damped_wave",
      versions: 2, rollout: "field2d",
    }]);
    expect(bundle.schema).toBe(VIEWER_DATA_SCHEMA);
    expect(readdirSync(join(out, "wave", "rollout")).sort()).toEqual(["damped_wave-v1.json", "damped_wave-v2.json"]);
    // The export writes no absolute path; runStatus is the run's status.json as it is, log lines included.
    const { runStatus, ...fields } = bundle;
    expect(runStatus).toMatchObject({ status: "complete" });
    expect(JSON.stringify(fields)).not.toContain(root);
    expect(readFileSync(join(out, "runs.json"), "utf8")).not.toContain(root);
  });

  it("reads versions, lineage, iterations, modifications and code files from the KB, the trace and attempts/", () => {
    const versions = bundle.versions as Record<string, any>[];
    expect(versions.map((v) => [v.id, v.short, v.iteration, v.parents])).toEqual([
      ["damped_wave-v1", "V1", 0, []],
      ["damped_wave-v2", "V2", 2, ["damped_wave-v1"]],
    ]);
    expect(versions[1]!.modification).toBe("Repeat the last input frame for every step.");
    expect(versions[1]!.mapping.entries[0].term).toBe("persistence update");
    for (const v of versions) {
      expect(v.codeFile.base).toBe("run");
      expect(readFileSync(join(runDir, v.codeFile.path), "utf8")).toContain("def rollout(");
    }
    // Version ids in the copied texts are named as people read them; identifiers keep the stored form.
    expect(versions[1]!.code).toMatch(/^# PARENT: V\d+\n/);
    expect(versions[1]!.code).not.toContain("damped_wave-v");
    expect(bundle.bestId).toBe("damped_wave-v1");
  });

  it("records the rejected attempt with its parent, reason and proposed change", () => {
    expect(bundle.rejected).toEqual([expect.objectContaining({
      id: "rejected-1", iteration: 1, parent: "damped_wave-v1",
      reason: "fit() error: ValueError: the test agent's fit fails on purpose",
      modification: "Fit a decay rate before repeating the last frame.",
    })]);
    expect(bundle.info).toMatchObject({ iterations: 3, admitted: 2, rejected: 1, agent: "agent.cjs", language: "python" });
  });

  it("takes the metrics from the seed, the default metric from run.json and the texts from analysis-content/", () => {
    const metrics = bundle.metrics as Record<string, any>[];
    expect(bundle.defaultMetric).toBe("valRmse");
    expect(metrics.find((m) => m.key === "valDampedWaveCorrMean")).toMatchObject({
      direction: "higher", custom: true, unit: "1", description: expect.stringMatching(/^Pattern correlation/),
    });
    expect(metrics.find((m) => m.key === "valRmse")).toMatchObject({ direction: "lower", custom: false });
    expect(bundle.datasetDescription).toMatch(/^# damped_wave: damped travelling wave/);
    expect(bundle.summary).toMatch(/^The search looks for a short program/);
    expect(bundle.discoveries).toMatch(/^The best version so far is V1/);
    expect(bundle.discoveries).not.toContain("_Written after");
    expect(bundle.discoveriesAfterIteration).toBe(3);
    expect(bundle.runStatus).toMatchObject({ status: "complete", iteration: 3, totalIterations: 3 });
    expect(bundle.split).toBe("8 training, 4 validation and 4 held-out test samples; 4 input frames, forecast of 8 steps");
  });

  it("shows the 2D field from the stored rollouts, with the scorer's per-step RMSE", () => {
    const r = bundle.rollout as Record<string, any>;
    expect(r).toMatchObject({ kind: "field2d", fields: ["displacement"], versionsWithRollout: ["damped_wave-v1", "damped_wave-v2"] });
    expect(r.samples).toHaveLength(3);
    expect(r.samples[0]).toMatchObject({ steps: 8, height: 4, width: 16 });
    expect(r.samples[0].truth[0]).toMatch(/^data:image\/png;base64,/);
    expect(r.perStep["damped_wave-v1"].valRmse).toHaveLength(8);
    const frames = readJson(join(out, "wave", "rollout", "damped_wave-v1.json"));
    expect(frames.samples).toHaveLength(3);
  });

  it("is what `autosim viz export <run-dir> --out <dir>` writes", () => {
    const cliOut = join(root, "viewer-cli");
    const cli = spawnSync(process.execPath, [join(packageRoot(), "dist", "cli", "main.js"), "viz", "export", runDir, "--out", cliOut],
      { encoding: "utf8", env: process.env });
    expect(cli.status).toBe(0);
    expect(cli.stdout).toBe(`wrote ${join(cliOut, "runs.json")}\n  wave: Damped travelling wave (starter) (2 versions, rollout field2d)\n`);
    expect(readJson(join(cliOut, "wave", "run.json"))).toEqual(bundle);
    const missing = spawnSync(process.execPath, [join(packageRoot(), "dist", "cli", "main.js"), "viz", "export", runDir],
      { encoding: "utf8", env: process.env });
    expect(missing.status).not.toBe(0);
    expect(missing.stderr).toMatch(/--out <dir>/);
  });

  it("writes into a fresh directory again, and refuses a directory without a KB", async () => {
    const again = join(root, "viewer-again");
    const result = await exportViewerData({ runDir: [runDir], outDir: again });
    expect(result.runs.map((r) => r.key)).toEqual(["wave"]);
    expect(readJson(join(again, "wave", "run.json")).versions).toEqual(bundle.versions);
    await expect(exportViewerData({ runDir: root, outDir: again })).rejects.toThrow(/no kb\.sqlite/);
  });
});

describe.skipIf(!python)("viewer data from a KB that a run still writes", () => {
  it("reads committed WAL content from a copy and leaves the run directory unchanged", async () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-viewer-wal-"));
    try {
      const kb = new KB(join(dir, "kb.sqlite"));
      kb.addDataset({ id: "wal_ds", fieldNames: ["u"] });
      kb.addSimulation({ id: "wal_ds-v1", datasetId: "wal_ds", runCode: "def rollout():\n    pass\n", metrics: { valRmse: 0.5 } });
      expect(existsSync(join(dir, "kb.sqlite-wal"))).toBe(true);
      const before = readdirSync(dir).sort();
      const result = await exportViewerData({ runDir: dir, outDir: `${dir}-out` });
      expect(readdirSync(dir).sort()).toEqual(before);
      kb.close();
      expect(result.runs).toEqual([expect.objectContaining({ datasetId: "wal_ds", versions: 1, rollout: "none" })]);
      const data = readJson(join(result.outDir, result.runs[0]!.key, "run.json"));
      expect(data.versions[0]).toMatchObject({ id: "wal_ds-v1", short: "V1", codeFile: { base: "data", path: "code/wal_ds-v1.py" } });
      rmSync(result.outDir, { recursive: true, force: true });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
