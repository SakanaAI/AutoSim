// End-to-end test of default analysis-content generation vs `--no-analysis-content` and
// `autosim analyze` backfill on a hermetic 6-iteration search on the synthetic `rotation` dataset.
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { runCommand, type RunCmdOpts } from "../cli/commands/run.js";
import { analyzeCommand } from "../cli/commands/analyze.js";
import { rotationSeed } from "../fixtures/workbenchRun.js";
import { KB } from "../kb/store.js";
import { checkStoredMapping } from "./format.js";
import { analysisContentUsage } from "./usage.js";

const AGENT = String.raw`#!/usr/bin/env node
const fs = require("fs"), path = require("path");
const prompt = fs.readFileSync(0, "utf8");
const log = fs.readFileSync(path.join(__dirname, ".maplog"), "utf8").trim();
const first = (prompt.trim().split("\n")[0] || "");
// Version ids (<dataset>-v<n>) in numeric order.
const versionIds = () => [...new Set(prompt.match(/\b[a-z0-9_]+-v\d+\b/g) || [])].sort((a, b) => Number(/\d+$/.exec(a)[0]) - Number(/\d+$/.exec(b)[0]));
const PLAIN = "\n### PLAIN SUMMARY OF THE SEARCH\nThe search looks for a short program that turns a recorded pattern into its next state. " + "The test agent writes this sentence to fill the paragraph.\n";
// The run summary: one sentence naming the best version, then one list line.
const summary = (best) => "The best version is " + best + ", a damped copy of the last frame.\n\n- " + best + ": **damped frame copy** written by the test agent.\n";
const note = (k) => fs.appendFileSync(path.join(log, "calls.txt"), k + "\n");
const maxLine = () => { const m = /between 1 and (\d+)\./.exec(prompt); return m ? Number(m[1]) : 1; };
const mapping = () => JSON.stringify({ overview: "Repeats a damped copy of the last frame.", entries: [{ term: "frame update",
  category: "numerical scheme", equation: "u_{n+1} = R(u_n)", description: "Each step computes the next frame from the last one.",
  lines: [[1, maxLine()]] }], parameters: [] });
if (first.startsWith("# Review the work so far")) {
  note("selection");
  const ids = versionIds();
  process.stdout.write("### DESCRIPTION\nA field rotated by a fixed angle per step.\n\n### SELECTION\nBuild on the newest version.\n\n### PARENT\n" + (ids[ids.length - 1] || "none") + "\n");
} else if (first.startsWith("# Write the summary for") || first.startsWith("# Record what was tried")) {
  note("writeup");
  let reply = "The program repeats the last frame with a damping factor.\n";
  const omit = /^# Write the summary for \x60[^\x60]*-v3\x60/.test(first);
  if (prompt.includes("### MATH-TO-CODE MAPPING") && !omit) reply += "\n### MATH-TO-CODE MAPPING\n\x60\x60\x60json\n" + mapping() + "\n\x60\x60\x60\n";
  if (prompt.includes("### DISCOVERIES OF THE RUN")) {
    note("writeup-discoveries");
    const m = /Best versions? by the run's selection: \x60([^\x60]+)\x60/.exec(prompt);
    reply += "\n### DISCOVERIES OF THE RUN\n" + summary(m ? m[1] : "none");
  }
  if (prompt.includes("### PLAIN SUMMARY OF THE SEARCH")) reply += PLAIN;
  fs.writeFileSync("reply.md", reply);
} else if (first.startsWith("# Math-to-code mapping")) {
  note("mapping");
  fs.writeFileSync("reply.md", mapping());
} else if (first.startsWith("# What the run has found")) {
  note("discoveries");
  const m = /Best versions? by the run's selection: \x60([^\x60]+)\x60/.exec(prompt);
  fs.writeFileSync("reply.md", summary(m ? m[1] : "none") + PLAIN);
} else {
  note("generation");
  const n = fs.readdirSync(log).filter((f) => f.startsWith("gen-")).length + 1;
  fs.writeFileSync(path.join(log, "gen-" + n), "");
  const ids = versionIds();
  if (prompt.includes("proposal.json")) {
    fs.writeFileSync("proposal.json", JSON.stringify({
      parentSimulationIds: ids.length ? [ids[ids.length - 1]] : [],
      observationIds: ["none"],
      hypothesis: "Damping reduces forecast drift.",
      change: "Adjust damping factor.",
      expectedChanges: { valRmse: "decrease" },
    }));
  }
  const terms = ["last", "last * 0.99", "0.5 * (last + prev)", "last * 0.98", "0.25 * last + 0.75 * prev", "last * 0.97"];
  const term = terms[Math.min(n, terms.length) - 1];
  fs.writeFileSync("simulation.py", "import numpy as np\n\ndef rollout(initial_window, scalars, dt, n_steps, static_fields=None):\n    w = np.asarray(initial_window, dtype=np.float64)\n    last = w[-1]\n    prev = w[-2] if w.shape[0] > 1 else w[-1]\n    frame = " + term + "\n    return np.stack([frame for _ in range(int(n_steps))], axis=0)\n");
}
`;

interface RunRecord { bundle: string; calls: string[]; bin: string }

async function runRotation(root: string, seed: string, name: string, options: Partial<RunCmdOpts>, iterations: number): Promise<RunRecord> {
  const bin = join(root, `bin-${name}`);
  const log = join(root, `log-${name}`);
  const run = join(root, `run-${name}`);
  for (const d of [bin, log, run]) mkdirSync(d);
  writeFileSync(join(bin, "mapagent"), AGENT);
  chmodSync(join(bin, "mapagent"), 0o755);
  writeFileSync(join(bin, ".maplog"), log);
  const savedPath = process.env.PATH;
  const savedSandbox = process.env.AUTOSIM_AGENT_SANDBOX;
  const savedExit = process.exitCode;
  process.env.PATH = `${bin}:${savedPath ?? ""}`;
  process.env.AUTOSIM_AGENT_SANDBOX = "none";
  try {
    await runCommand({
      kb: join(run, "kb.sqlite"), datasets: "rotation", agent: "mapagent", analysis: "agent",
      eval: "stub", iterations, seed, modelLang: "python", quiet: true, ...options,
    });
  } finally {
    process.env.PATH = savedPath;
    if (savedSandbox === undefined) delete process.env.AUTOSIM_AGENT_SANDBOX;
    else process.env.AUTOSIM_AGENT_SANDBOX = savedSandbox;
    process.exitCode = savedExit;
  }
  return { bundle: run, bin, calls: readFileSync(join(log, "calls.txt"), "utf8").trim().split("\n") };
}

describe.skipIf(process.platform === "win32")("default analysis-content generation on a hermetic rotation search", () => {
  let root = "";
  let defaultRun: RunRecord;
  let offRun: RunRecord;
  beforeAll(async () => {
    root = mkdtempSync(join(tmpdir(), "autosim-content-e2e-"));
    const seed = rotationSeed(root);
    defaultRun = await runRotation(root, seed, "default", {}, 6);
    offRun = await runRotation(root, seed, "off", { analysisContent: false }, 6);
  }, 300_000);
  afterAll(() => { if (root) rmSync(root, { recursive: true, force: true }); });

  const sims = (bundle: string) => {
    const kb = new KB(join(bundle, "kb.sqlite"));
    try { return kb.listSimulations({}).map((s) => ({ id: s.id, runCode: s.runCode, metrics: s.metrics, notes: s.notes })); } finally { kb.close(); }
  };
  const lines = (bundle: string) => readFileSync(join(bundle, "analysis-content", "calls.jsonl"), "utf8").trim().split("\n")
    .map((l) => JSON.parse(l) as Record<string, unknown>);
  const count = (calls: string[], kind: string) => calls.filter((c) => c === kind).length;

  it("records analysisContent in run.json and keeps the same search outcomes", () => {
    expect(JSON.parse(readFileSync(join(defaultRun.bundle, "run.json"), "utf8")).spec).toMatchObject({ analysisContent: true });
    expect(JSON.parse(readFileSync(join(offRun.bundle, "run.json"), "utf8")).spec).toMatchObject({ analysisContent: false });
    expect(sims(defaultRun.bundle)).toEqual(sims(offRun.bundle));
    expect(sims(defaultRun.bundle).length).toBeGreaterThanOrEqual(4);
    expect(existsSync(join(offRun.bundle, "analysis-content"))).toBe(false);
  });

  it("makes zero extra content calls during the search and keeps valid write-ups even when one mapping is omitted", () => {
    expect(count(defaultRun.calls, "mapping")).toBe(0);
    expect(count(defaultRun.calls, "discoveries")).toBe(0);
    expect(count(defaultRun.calls, "writeup")).toBe(count(offRun.calls, "writeup"));
    const admitted = sims(defaultRun.bundle).length;
    const recorded = lines(defaultRun.bundle);
    expect(recorded.every((l) => l.origin === "writeup")).toBe(true);
    expect(recorded.filter((l) => l.kind === "mapping" && !l.ok).map((l) => l.versionId)).toEqual(["rotation-v3"]);
    expect(sims(defaultRun.bundle).find((s) => s.id === "rotation-v3")?.notes).toContain("repeats the last frame");
    expect(readdirSync(join(defaultRun.bundle, "analysis-content", "mappings"))).toHaveLength(admitted - 1);
    for (const s of sims(defaultRun.bundle)) {
      if (s.id === "rotation-v3") continue;
      const m = JSON.parse(readFileSync(join(defaultRun.bundle, "analysis-content", "mappings", `${s.id}.json`), "utf8"));
      expect(checkStoredMapping(m, s.runCode)).toEqual([]);
    }
    expect(analysisContentUsage(defaultRun.bundle)).toMatchObject({
      calls: 0, fromWriteup: { mapped: admitted - 1, failed: 1, discoveriesFailed: 0 },
    });
  });

  it("updates discoveries on best-change schedule and at the last iteration, and backfills missing mappings via `analyze`", async () => {
    const written = count(defaultRun.calls, "writeup-discoveries");
    expect(written).toBeGreaterThanOrEqual(2);
    expect(written).toBeLessThanOrEqual(6);
    const text = readFileSync(join(defaultRun.bundle, "analysis-content", "discoveries.md"), "utf8");
    expect(text).toMatch(/^The best version is V\d+, a damped copy of the last frame\.\n\n- V\d+: \*\*damped frame copy\*\*/);
    // Counted from 1: the sixth iteration of the run (`iteration: 5` in the trace).
    expect(text.trimEnd().endsWith("_Written after iteration 6 of the run._")).toBe(true);
    // The plain summary comes from the same write-up replies and is stored apart from the discoveries.
    expect(text).not.toContain("PLAIN SUMMARY");
    expect(readFileSync(join(defaultRun.bundle, "analysis-content", "plain-summary.md"), "utf8")).toMatch(/^The search looks for /);
    expect(lines(defaultRun.bundle).filter((l) => l.kind === "discoveries").every((l) => (l.plainSummary as { ok: boolean }).ok)).toBe(true);

    // Backfill the one failed version (`rotation-v3`) using `autosim analyze --retry-failed`.
    const savedPath = process.env.PATH;
    const savedSandbox = process.env.AUTOSIM_AGENT_SANDBOX;
    process.env.PATH = `${defaultRun.bin}:${savedPath ?? ""}`;
    process.env.AUTOSIM_AGENT_SANDBOX = "none";
    try {
      await analyzeCommand({ kb: defaultRun.bundle, retryFailed: true, quiet: true });
    } finally {
      process.env.PATH = savedPath;
      if (savedSandbox === undefined) delete process.env.AUTOSIM_AGENT_SANDBOX;
      else process.env.AUTOSIM_AGENT_SANDBOX = savedSandbox;
    }
    expect(existsSync(join(defaultRun.bundle, "analysis-content", "mappings", "rotation-v3.json"))).toBe(true);
  }, 120_000);
});
