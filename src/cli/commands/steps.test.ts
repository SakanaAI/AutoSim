import { afterEach, describe, it, expect, vi } from "vitest";
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { tmpdir } from "node:os";
import { dirname, isAbsolute, join } from "node:path";

import {
  RUN_COMPLETE_EXIT_CODE, STEP_META, initCommand, iterCommand, readStepState, runCommand, type RunCmdOpts,
} from "./run.js";
import { KB } from "../../kb/store.js";

// A run executed in steps (`autosim init`, then `autosim iter` once per iteration) must perform the
// same search as `autosim run` on the same options: the steps share the loop (`runDiscovery` with a
// cursor and an iteration limit) and keep everything a later step needs in the knowledge base.

const OPTS = (kb: string, extra: Partial<RunCmdOpts> = {}): RunCmdOpts => ({
  kb, datasets: "d1,d2", agent: "a", iterations: 2,
  eval: "stub", analysis: "stub", quiet: true, ...extra,
});

/** The fields of a trace event that may differ between two runs of the same search. */
const VOLATILE = new Set(["attemptId", "ts", "timingMs", "callUsage"]);
const traceOf = (dir: string) => readFileSync(join(dir, "trace.jsonl"), "utf8").trim().split("\n")
  .map((line) => Object.fromEntries(Object.entries(JSON.parse(line) as Record<string, unknown>)
    .filter(([k]) => !VOLATILE.has(k))));
const simsOf = (kbPath: string) => {
  const kb = new KB(kbPath);
  try {
    return kb.listSimulations({}).map((s) => ({ id: s.id, datasetId: s.datasetId, runCode: s.runCode, metrics: s.metrics }));
  } finally { kb.close(); }
};

describe("autosim init + iter (a run executed in steps)", () => {
  const savedExitCode = process.exitCode;
  const roots: string[] = [];
  const tmp = () => { const r = mkdtempSync(join(tmpdir(), "autosim-steps-")); roots.push(r); return r; };
  afterEach(() => {
    process.exitCode = savedExitCode;
    vi.restoreAllMocks();
    for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true });
  });
  const quietStdout = () => vi.spyOn(process.stdout, "write").mockImplementation(() => true);

  it("init stores the spec, options and cursor in the KB and runs no iteration", async () => {
    const root = tmp();
    quietStdout();
    await initCommand(OPTS(join(root, "kb.sqlite")));
    expect(process.exitCode ?? 0).toBe(0);
    const kb = new KB(join(root, "kb.sqlite"));
    try {
      const state = readStepState(kb);
      expect(state.spec.datasets.map((d) => d.id)).toEqual(["d1", "d2"]);
      expect(state.options).toMatchObject({ eval: "stub", analysis: "stub" });
      expect(state.options).not.toHaveProperty("kb");
      expect(state.cursor).toMatchObject({ datasetIndex: 0, datasetIteration: 0, globalIteration: 0, done: false });
      expect(state.logs).toEqual([]);
      expect(kb.listSimulations({})).toHaveLength(0);
      // The first dataset is prepared (its metric battery is written) before any iteration.
      expect(kb.getDataset("d1")).toBeTruthy();
    } finally { kb.close(); }
    expect(existsSync(join(root, "run.json"))).toBe(true);
    expect(readFileSync(join(root, "trace.jsonl"), "utf8")).toBe("");
  });

  it("init + N x iter equals run: same trace, same simulations, same counts", async () => {
    const stepped = tmp();
    const whole = tmp();
    quietStdout();
    await initCommand(OPTS(join(stepped, "kb.sqlite")));
    // 2 datasets x 2 iterations.
    for (let k = 0; k < 4; k++) {
      process.exitCode = 0;
      await iterCommand({ kb: join(stepped, "kb.sqlite"), quiet: true });
      expect(process.exitCode).toBe(0);
    }
    await runCommand(OPTS(join(whole, "kb.sqlite")));

    expect(traceOf(stepped)).toEqual(traceOf(whole));
    expect(simsOf(join(stepped, "kb.sqlite"))).toEqual(simsOf(join(whole, "kb.sqlite")));
    const m = (dir: string) => JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8")) as Record<string, unknown>;
    for (const key of ["iterations", "admitted", "rejected", "status", "perDataset"]) {
      expect(m(stepped)[key], key).toEqual(m(whole)[key]);
    }
    const kb = new KB(join(stepped, "kb.sqlite"));
    try {
      const state = readStepState(kb);
      expect(state.cursor).toMatchObject({ datasetIndex: 2, datasetIteration: 0, globalIteration: 4, done: true });
      expect(state.logs.map((l) => l.iteration)).toEqual([0, 1, 2, 3]);
    } finally { kb.close(); }
  });

  it("iter on a complete run writes nothing and exits RUN_COMPLETE_EXIT_CODE; repeated calls stay there", async () => {
    const root = tmp();
    quietStdout();
    await initCommand(OPTS(join(root, "kb.sqlite"), { datasets: "d1", iterations: 1 }));
    await iterCommand({ kb: join(root, "kb.sqlite"), quiet: true });
    const traceBefore = readFileSync(join(root, "trace.jsonl"), "utf8");
    for (let k = 0; k < 2; k++) {
      process.exitCode = 0;
      await iterCommand({ kb: join(root, "kb.sqlite"), quiet: true });
      expect(process.exitCode).toBe(RUN_COMPLETE_EXIT_CODE);
    }
    expect(readFileSync(join(root, "trace.jsonl"), "utf8")).toBe(traceBefore);
  });

  it("iter refuses a KB that init did not prepare, and init refuses a used bundle", async () => {
    const root = tmp();
    quietStdout();
    await runCommand(OPTS(join(root, "kb.sqlite"), { datasets: "d1", iterations: 1 }));
    await expect(iterCommand({ kb: join(root, "kb.sqlite"), quiet: true })).rejects.toThrow(/autosim init/);
    await expect(initCommand(OPTS(join(root, "kb.sqlite")))).rejects.toThrow();
    await expect(iterCommand({ kb: join(root, "missing", "kb.sqlite"), quiet: true })).rejects.toThrow(/autosim init/);
  });

  // A run is scored with one set of metric definitions: init records the application's metric files
  // (path and sha256), and a step refuses to run when one of them changed.
  it("a problem that switches the dynamics penalty off turns the dynamics gate off", async () => {
    const root = tmp();
    const seedPath = join(root, "seed.json");
    const seed = (dynamics: boolean) => ({
      datasets: [{ id: "d1", description: "first" }, { id: "d2", description: "second" }],
      applications: [{ name: "app", dir: "/app", metricDefinitions: {
        d2: { kind: "wave", metrics: [], penalties: { dynamics, variance: true } },
      } }],
    });
    writeFileSync(seedPath, JSON.stringify(seed(false)));
    mkdirSync(join(root, "run"));
    const kbPath = join(root, "run", "kb.sqlite");
    quietStdout();
    vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    await initCommand(OPTS(kbPath, { seed: seedPath }));
    const kb = new KB(kbPath);
    try {
      expect(readStepState(kb).spec).toMatchObject({ dynamicsGate: false, dynamicsGateOffBy: ["d2"] });
    } finally { kb.close(); }
    const runJson = JSON.parse(readFileSync(join(root, "run", "run.json"), "utf8")) as { spec: Record<string, unknown> };
    expect(runJson.spec).toMatchObject({ dynamicsGate: false, dynamicsGateOffBy: ["d2"] });

    // With the penalty on (or no metrics file), the spec keeps the default gate and has no new field.
    writeFileSync(seedPath, JSON.stringify(seed(true)));
    mkdirSync(join(root, "default"));
    await initCommand(OPTS(join(root, "default", "kb.sqlite"), { seed: seedPath }));
    const plain = JSON.parse(readFileSync(join(root, "default", "run.json"), "utf8")) as { spec: Record<string, unknown> };
    expect(plain.spec.dynamicsGate).toBe(true);
    expect(plain.spec).not.toHaveProperty("dynamicsGateOffBy");
  });

  it("records the application metric files at init and refuses a step after one changed", async () => {
    const root = tmp();
    const savedApp = process.env.AUTOSIM_APP_DIR;
    try {
      const template = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "examples", "damped-wave", "autosim");
      const app = join(root, "app", "autosim");
      cpSync(template, app, { recursive: true });
      mkdirSync(join(root, "run"));
      const kbPath = join(root, "run", "kb.sqlite");
      quietStdout();
      delete process.env.AUTOSIM_APP_DIR;
      await initCommand(OPTS(kbPath, { datasets: "damped_wave", iterations: 2, app: [app] }));
      const kb = new KB(kbPath);
      let recorded: Array<{ path: string; sha256: string }>;
      try {
        recorded = readStepState(kb).options.metricFiles ?? [];
      } finally { kb.close(); }
      // Paths are recorded resolved (on macOS the temporary directory resolves under /private).
      expect(recorded.map((f) => f.path.split("/").slice(-3).join("/"))).toEqual(["autosim/metrics/damped_wave.json", "autosim/metrics/damped_wave.py"]);
      expect(recorded.every((f) => /^[0-9a-f]{64}$/.test(f.sha256))).toBe(true);

      delete process.env.AUTOSIM_APP_DIR;
      process.exitCode = 0;
      await iterCommand({ kb: kbPath, quiet: true });
      expect(process.exitCode).toBe(0);

      writeFileSync(join(app, "metrics", "damped_wave.json"), readFileSync(join(app, "metrics", "damped_wave.json"), "utf8") + "\n");
      delete process.env.AUTOSIM_APP_DIR;
      await expect(iterCommand({ kb: kbPath, quiet: true })).rejects.toThrow(/metric files changed since `autosim init`.*damped_wave\.json/);
    } finally {
      if (savedApp === undefined) delete process.env.AUTOSIM_APP_DIR;
      else process.env.AUTOSIM_APP_DIR = savedApp;
    }
  });

  it("stores --app as an absolute path, so iter runs from another working directory", async () => {
    const root = tmp();
    const savedApp = process.env.AUTOSIM_APP_DIR;
    const savedCwd = process.cwd();
    try {
      const template = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "examples", "damped-wave", "autosim");
      cpSync(template, join(root, "app", "autosim"), { recursive: true });
      mkdirSync(join(root, "run"));
      const kbPath = join(root, "run", "kb.sqlite");
      quietStdout();
      delete process.env.AUTOSIM_APP_DIR;
      process.chdir(root);
      await initCommand(OPTS(kbPath, { datasets: "damped_wave", iterations: 1, app: ["app/autosim"] }));
      process.chdir(savedCwd);
      const kb = new KB(kbPath);
      let app: string[] | undefined;
      try { app = readStepState(kb).options.app; } finally { kb.close(); }
      expect(app).toHaveLength(1);
      expect(isAbsolute(app![0]!)).toBe(true);
      delete process.env.AUTOSIM_APP_DIR;
      process.exitCode = 0;
      await iterCommand({ kb: kbPath, quiet: true });
      expect(process.exitCode).toBe(0);
    } finally {
      process.chdir(savedCwd);
      if (savedApp === undefined) delete process.env.AUTOSIM_APP_DIR;
      else process.env.AUTOSIM_APP_DIR = savedApp;
    }
  });

  // `run` probes the agent environment once; a run in steps probes it at init and reuses it, so every
  // iteration is told about the same packages and a Julia probe (minutes) is not repeated per step.
  it.skipIf(process.platform === "win32")("probes the agent environment at init only", async () => {
    const root = tmp();
    const savedPython = process.env.AUTOSIM_EVAL_PYTHON;
    try {
      const calls = join(root, "python-calls.log");
      const py = join(root, "counting-python");
      writeFileSync(py, `#!/bin/sh\necho "call $*" >> '${calls}'\ncat >/dev/null\nexit 1\n`);
      chmodSync(py, 0o755);
      process.env.AUTOSIM_EVAL_PYTHON = py;
      quietStdout();
      mkdirSync(join(root, "run"));
      const kbPath = join(root, "run", "kb.sqlite");
      // An agent that answers nothing: the iteration fails at the agent call.
      const agent = join(root, "silent-agent");
      writeFileSync(agent, "#!/bin/sh\ncat >/dev/null\nexit 1\n");
      chmodSync(agent, 0o755);
      await initCommand(OPTS(kbPath, { datasets: "d1", iterations: 1, analysis: "agent", agent: agent, modelLang: "python" }));
      const probeCalls = existsSync(calls) ? readFileSync(calls, "utf8").split("\n").filter(Boolean).length : 0;
      expect(probeCalls).toBeGreaterThan(0);
      const kb = new KB(kbPath);
      try {
        expect(readStepState(kb).environment).toMatchObject({ pythonLibs: [] });
      } finally { kb.close(); }
      rmSync(calls, { force: true });
      process.exitCode = 0;
      // The agent answers nothing, so the iteration fails at the agent call; the environment probe
      // (`autosim_eval libraries`, `julia-libraries`, `gpu`) must not run again before it. The
      // iteration's own evaluator calls (the training-data observation) may.
      await iterCommand({ kb: kbPath, quiet: true }).catch(() => undefined);
      const iterCalls = existsSync(calls) ? readFileSync(calls, "utf8") : "";
      expect(iterCalls).not.toMatch(/autosim_eval (libraries|julia-libraries|gpu)\b/);
    } finally {
      if (savedPython === undefined) delete process.env.AUTOSIM_EVAL_PYTHON;
      else process.env.AUTOSIM_EVAL_PYTHON = savedPython;
    }
  }, 60_000);

  it("stores the cursor under the documented meta keys", () => {
    expect(STEP_META).toEqual({
      spec: "autosim.run.spec", options: "autosim.run.options",
      cursor: "autosim.run.cursor", iterations: "autosim.run.iterations", carry: "autosim.run.carry",
      environment: "autosim.run.environment",
    });
  });

  // The stalled-search guard counts consecutive identical rejections. In one process that counter
  // lives in the loop; in steps it is carried in the KB, so the run stops at the same attempt.
  it.skipIf(process.platform === "win32")("a run in steps stops on a stalled search at the same attempt as run (exit 24)", async () => {
    const root = tmp();
    const savedPython = process.env.AUTOSIM_EVAL_PYTHON;
    try {
      const py = join(root, "broken-python");
      writeFileSync(py, "#!/bin/sh\ncat >/dev/null\n"
        + "echo 'ValueError: synthetic deterministic candidate failure' >&2\nexit 1\n");
      chmodSync(py, 0o755);
      process.env.AUTOSIM_EVAL_PYTHON = py;
      quietStdout();
      const kb = join(root, "steps", "kb.sqlite");
      mkdirSync(join(root, "steps"));
      await initCommand(OPTS(kb, { datasets: "d", iterations: 9, eval: "subprocess" }));
      const codes: number[] = [];
      for (let k = 0; k < 9; k++) {
        process.exitCode = 0;
        await iterCommand({ kb, quiet: true });
        codes.push(Number(process.exitCode ?? 0));
        if (process.exitCode !== 0) break;
      }
      // The default threshold (5): four ordinary steps, the fifth aborts.
      expect(codes).toEqual([0, 0, 0, 0, 24]);
      const metrics = JSON.parse(readFileSync(join(root, "steps", "metrics.json"), "utf8")) as
        { status?: string; iterations?: number };
      expect(metrics.status).toBe("stalledSearch");
      expect(metrics.iterations).toBe(5);
      process.exitCode = 0;
      await iterCommand({ kb, quiet: true });
      expect(process.exitCode).toBe(RUN_COMPLETE_EXIT_CODE);
    } finally {
      if (savedPython === undefined) delete process.env.AUTOSIM_EVAL_PYTHON;
      else process.env.AUTOSIM_EVAL_PYTHON = savedPython;
    }
    // Twelve evaluator subprocesses: about one second on an idle machine.
  }, 60_000);
});
