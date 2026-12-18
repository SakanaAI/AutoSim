import { afterEach, describe, it, expect, vi } from "vitest";
import { createHash } from "node:crypto";
import { chmodSync, cpSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

import { EVALUATION_FAILED_EXIT_CODE, evaluateCommand } from "./evaluate.js";
import { problemNew } from "./problem.js";
import { execFileSync } from "node:child_process";
import { StubEvalClient } from "../../eval/stub.js";
import { initCommand } from "./run.js";

// `autosim evaluate` scores one given program with the run's evaluator and writes nothing to any
// knowledge base: the naive evaluation of a problem before its search starts.

const PROGRAM = "def rollout(initial_window, scalars, dt, n_steps):\n    return initial_window[-1:].repeat(n_steps, 0)\n";
const hash = (path: string) => createHash("sha256").update(readFileSync(path)).digest("hex");

describe("autosim evaluate (read-only evaluation of one program)", () => {
  const savedExitCode = process.exitCode;
  const roots: string[] = [];
  const tmp = () => { const r = mkdtempSync(join(tmpdir(), "autosim-evaluate-")); roots.push(r); return r; };
  afterEach(() => {
    process.exitCode = savedExitCode;
    vi.restoreAllMocks();
    for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true });
  });
  /** Capture stdout as text. */
  const captureStdout = () => {
    const chunks: string[] = [];
    vi.spyOn(process.stdout, "write").mockImplementation((chunk: string | Uint8Array) => {
      chunks.push(String(chunk));
      return true;
    });
    return () => chunks.join("");
  };

  it("scores a program on a problem given by options and prints the metrics as JSON", async () => {
    const root = tmp();
    const program = join(root, "simulation.py");
    writeFileSync(program, PROGRAM);
    const out = captureStdout();
    process.exitCode = 0;
    await evaluateCommand({ program, datasets: "d1", agent: "none", eval: "stub" });
    expect(process.exitCode).toBe(0);
    const result = JSON.parse(out()) as { scored: boolean; datasetId: string; language: string; evaluation: { ran: boolean; valRmse: number } };
    expect(result).toMatchObject({ scored: true, datasetId: "d1", language: "python" });
    expect(result.evaluation.ran).toBe(true);
    expect(Number.isFinite(result.evaluation.valRmse)).toBe(true);
  });

  it("reads the problem from an initialized KB and writes nothing to it or its bundle", async () => {
    const root = tmp();
    mkdirSync(join(root, "run"));
    const kb = join(root, "run", "kb.sqlite");
    const out = captureStdout();
    await initCommand({
      kb, datasets: "d1,d2", agent: "a", iterations: 1,
      eval: "stub", analysis: "stub", quiet: true,
    });
    const before = { kb: hash(kb), files: readdirSync(join(root, "run")).sort(), trace: readFileSync(join(root, "run", "trace.jsonl"), "utf8") };
    const program = join(root, "simulation.py");
    writeFileSync(program, PROGRAM);
    out(); // discard init output
    process.exitCode = 0;
    await evaluateCommand({ program, kb, dataset: "d2", eval: "stub" });
    expect(process.exitCode).toBe(0);
    const text = out();
    const result = JSON.parse(text.slice(text.lastIndexOf("{\n  \"program\""))) as { scored: boolean; datasetId: string };
    expect(result).toMatchObject({ scored: true, datasetId: "d2" });
    expect(hash(kb)).toBe(before.kb);
    expect(readdirSync(join(root, "run")).sort()).toEqual(before.files);
    expect(readFileSync(join(root, "run", "trace.jsonl"), "utf8")).toBe(before.trace);
  });

  it.skipIf(!process.env.AUTOSIM_EVAL_PYTHON)("generates the seed of --app when --seed is not given", async () => {
    const template = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "examples", "damped-wave", "autosim");
    const app = join(tmp(), "autosim");
    cpSync(template, app, { recursive: true });
    execFileSync(process.env.AUTOSIM_EVAL_PYTHON!, [join(app, "tools", "stage_damped_wave.py"), join(app, "data")]);
    const program = join(app, "tools", "reference_damped_wave.py");
    const savedApp = process.env.AUTOSIM_APP_DIR;
    const savedRoot = process.env.DAMPED_WAVE_DATA_ROOT;
    delete process.env.DAMPED_WAVE_DATA_ROOT;
    const out = captureStdout();
    process.exitCode = 0;
    try {
      await evaluateCommand({ program, app: [app], datasets: "damped_wave", agent: "none",
        simulationLang: "python", eval: "subprocess" });
    } finally {
      if (savedApp === undefined) delete process.env.AUTOSIM_APP_DIR; else process.env.AUTOSIM_APP_DIR = savedApp;
      if (savedRoot !== undefined) process.env.DAMPED_WAVE_DATA_ROOT = savedRoot;
    }
    const text = out();
    const result = JSON.parse(text.slice(text.lastIndexOf("{\n  \"program\""))) as
      { scored: boolean; evaluation: { valRmse: number; message: string } };
    expect(result.scored).toBe(true);
    expect(result.evaluation.valRmse).toBeLessThan(0.05);
  }, 120_000);

  it.skipIf(process.platform === "win32")("exits EVALUATION_FAILED_EXIT_CODE when the program is not scored", async () => {
    const root = tmp();
    const savedPython = process.env.AUTOSIM_EVAL_PYTHON;
    try {
      const py = join(root, "broken-python");
      writeFileSync(py, "#!/bin/sh\ncat >/dev/null\necho 'ValueError: synthetic candidate failure' >&2\nexit 1\n");
      chmodSync(py, 0o755);
      process.env.AUTOSIM_EVAL_PYTHON = py;
      const program = join(root, "simulation.py");
      writeFileSync(program, PROGRAM);
      const out = captureStdout();
      process.exitCode = 0;
      await evaluateCommand({ program, datasets: "d1", agent: "none", eval: "subprocess" });
      expect(process.exitCode).toBe(EVALUATION_FAILED_EXIT_CODE);
      const result = JSON.parse(out()) as { scored: boolean; error?: string };
      expect(result.scored).toBe(false);
      expect(result.error).toContain("synthetic candidate failure");
    } finally {
      if (savedPython === undefined) delete process.env.AUTOSIM_EVAL_PYTHON;
      else process.env.AUTOSIM_EVAL_PYTHON = savedPython;
    }
  }, 60_000);

  it("requests both val and train splits regardless of fit, setting fit=true when fit is defined", async () => {
    const root = tmp();
    const requests: { splits?: string[]; fit?: boolean }[] = [];
    const real = StubEvalClient.prototype.evaluate;
    vi.spyOn(StubEvalClient.prototype, "evaluate").mockImplementation(function (this: StubEvalClient, req) {
      requests.push({ splits: req.splits, fit: req.fit });
      return real.call(this, req);
    });
    const withFit = join(root, "simulation.jl");
    writeFileSync(withFit, "function fit(train)\n  \"ok\"\nend\nfunction rollout(w, s, dt, n)\n  w\nend\n");
    captureStdout();
    await evaluateCommand({ program: withFit, datasets: "d1", agent: "none", eval: "stub" });
    const noFit = join(root, "simulation.py");
    writeFileSync(noFit, PROGRAM);
    await evaluateCommand({ program: noFit, datasets: "d1", agent: "none", eval: "stub" });
    expect(requests).toEqual([{ splits: ["val", "train"], fit: true }, { splits: ["val", "train"], fit: false }]);
  });

  it.skipIf(!process.env.AUTOSIM_EVAL_PYTHON)("--refit runs the refits of a predict problem with refit splits", async () => {
    const root = tmp();
    const py = process.env.AUTOSIM_EVAL_PYTHON!;
    const data = join(root, "data.npz");
    execFileSync(py, ["-c", [
      "import numpy as np, sys",
      "rng = np.random.default_rng(0); n = 200",
      "x = rng.uniform(-1, 1, size=(n, 2)); y = (2 * x[:, :1] - x[:, 1:]) + 0.01 * rng.standard_normal((n, 1))",
      "year = np.repeat(np.arange(1980, 2000), 10)",
      "np.savez(sys.argv[1], forcing=x, response=y, year=year)",
    ].join("\n"), data]);
    const draft = join(root, "draft.json");
    writeFileSync(draft, JSON.stringify({
      schema: "autosim-problem/1", id: "refit_toy", protocol: "predict",
      inputs: { forcing: {} }, targets: { response: {} },
      split: { rule: "block", key: "year", fractions: { val: 0.2, test: 0.2 } },
      subsets: { train_p1: { from: "train", key: "year", max: 1985 }, train_p2: { from: "train", key: "year", min: 1986 } },
      refitSplits: ["train_p1", "train_p2"],
    }));
    const app = join(root, "app");
    expect(problemNew({ data, draft, out: app }).status).toBe("written");
    const program = join(root, "linear.py");
    writeFileSync(program, [
      "import numpy as np", "_w = None",
      "def _a(v, name):", "    return v[name] if isinstance(v, dict) else v",
      "def fit(train):", "    global _w",
      "    X = _a(train['inputs'], 'forcing')",
      "    _w = np.linalg.lstsq(np.c_[X, np.ones(len(X))], _a(train['targets'], 'response'), rcond=None)[0]",
      "def predict(forcing):", "    X = _a(forcing, 'forcing')", "    return np.c_[X, np.ones(len(X))] @ _w",
      "def parameters():", "    return {'w0': float(_w[0][0]), 'w1': float(_w[1][0])}", "",
    ].join("\n"));
    const savedApp = process.env.AUTOSIM_APP_DIR;
    const out = captureStdout();
    process.exitCode = 0;
    try {
      await evaluateCommand({ program, app: [app], datasets: "refit_toy", agent: "none",
        eval: "subprocess", refit: true });
    } finally {
      if (savedApp === undefined) delete process.env.AUTOSIM_APP_DIR; else process.env.AUTOSIM_APP_DIR = savedApp;
    }
    const text = out();
    const result = JSON.parse(text.slice(text.lastIndexOf("{\n  \"program\""))) as
      { scored: boolean; refit: { refits: Record<string, { valRmse: number; parameters: Record<string, number> }> } };
    expect(result.scored).toBe(true);
    expect(Object.keys(result.refit.refits).sort()).toEqual(["train_p1", "train_p2"]);
    expect(result.refit.refits.train_p1!.valRmse).toBeLessThan(0.05);
    expect(result.refit.refits.train_p2!.parameters.w0).toBeCloseTo(2, 1);
  }, 120_000);

  it("sends the dataset's protocol", async () => {
    const root = tmp();
    mkdirSync(join(root, "run"));
    const kb = join(root, "run", "kb.sqlite");
    captureStdout();
    await initCommand({
      kb, datasets: "d1", agent: "a", iterations: 1,
      eval: "stub", analysis: "stub", quiet: true,
    } as Parameters<typeof initCommand>[0]);
    const { DatabaseSync } = createRequire(import.meta.url)("node:sqlite") as typeof import("node:sqlite");
    const db = new DatabaseSync(kb);
    db.prepare("UPDATE datasets SET protocol = ? WHERE id = 'd1'")
      .run(JSON.stringify({ kind: "predict", entry: "predict", inputs: ["x"], outputs: ["y"] }));
    db.close();
    const requests: Array<Record<string, unknown>> = [];
    const real = StubEvalClient.prototype.evaluate;
    vi.spyOn(StubEvalClient.prototype, "evaluate").mockImplementation(function (this: StubEvalClient, req) {
      requests.push(req as unknown as Record<string, unknown>);
      return real.call(this, req);
    });
    const program = join(root, "simulation.py");
    writeFileSync(program, "def fit(train):\n    return 'ok'\n\ndef predict(x):\n    return x\n");
    await evaluateCommand({ program, kb, eval: "stub" });
    expect(requests[0]).toMatchObject({ protocol: { kind: "predict", entry: "predict" } });
  });

  it("reads a run's KB through its run.json, with the run's objective", async () => {
    const root = tmp();
    mkdirSync(join(root, "run"));
    const kb = join(root, "run", "kb.sqlite");
    captureStdout();
    // A finished run: its KB stores no step state; the spec is in run.json beside it.
    const { runCommand } = await import("./run.js");
    await runCommand({
      kb, datasets: "d1", agent: "a", iterations: 1,
      eval: "stub", analysis: "stub", quiet: true,
    } as Parameters<typeof runCommand>[0]);
    // Remove any step state, as in the KB of a finished `autosim run`, so the spec can come
    // only from run.json.
    const { DatabaseSync } = createRequire(import.meta.url)("node:sqlite") as typeof import("node:sqlite");
    const db = new DatabaseSync(kb);
    db.exec("DELETE FROM kb_meta WHERE key LIKE 'autosim.run.%'");
    db.close();
    const before = hash(kb);
    const requests: Array<Record<string, unknown>> = [];
    const real = StubEvalClient.prototype.evaluate;
    vi.spyOn(StubEvalClient.prototype, "evaluate").mockImplementation(function (this: StubEvalClient, req) {
      requests.push(req as unknown as Record<string, unknown>);
      return real.call(this, req);
    });
    const program = join(root, "simulation.py");
    writeFileSync(program, "def fit(train):\n    return 'ok'\n\n" + PROGRAM);
    await evaluateCommand({ program, kb, eval: "stub" });
    expect(requests[0]).toMatchObject({ datasetId: "d1", objective: "application" });
    expect(hash(kb)).toBe(before);
  });

  it("takes the language from the file extension and refuses any other extension", async () => {
    const root = tmp();
    const out = captureStdout();
    const jl = join(root, "simulation.jl");
    writeFileSync(jl, "function rollout(w, s, dt, n)\n  w\nend\n");
    await evaluateCommand({ program: jl, datasets: "d1", agent: "none", eval: "stub" });
    expect((JSON.parse(out()) as { language: string }).language).toBe("julia");
    const bare = join(root, "program.txt");
    writeFileSync(bare, PROGRAM);
    await expect(evaluateCommand({ program: bare, datasets: "d1", agent: "none", eval: "stub" }))
      .rejects.toThrow(/must be a \.py or \.jl file/);
  });
});
