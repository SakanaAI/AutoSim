// The render CLI must read the run's channel layout from the KB *before* it closes it.
//
// `vizAnimate`/`vizFrames` open a KB, pull runCode/datasetId inside a try, and close it in a
// `finally` — then call the renderer. Reading `dataset.fieldNames` after that `finally` is a
// use-after-close: `node:sqlite` throws, and the failure is a runtime error no type-check catches.
// These tests drive the real CLI functions against a real KB file with the renderer mocked, so a
// regression in the READ ORDER fails here.

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { mkdtempSync, rmSync, mkdirSync, writeFileSync, existsSync, chmodSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { KB } from "../../kb/store.js";

const captured: Record<string, unknown>[] = [];

vi.mock("../../viz/animate.js", () => ({
  renderAnimation: vi.fn(async (req: Record<string, unknown>) => {
    captured.push(req);
    return { ok: true, path: "/x.mp4", paths: ["/x.mp4"], format: "mp4", steps: 1, meanRmse: null, message: "" };
  }),
  cachedAnimations: () => [] as string[],
}));

vi.mock("../../viz/frames.js", () => ({
  renderFrames: vi.fn(async (req: Record<string, unknown>) => {
    captured.push(req);
    return { ok: true, paths: [], steps: [], meanRmse: null, message: "" };
  }),
}));

const { vizGraph, vizAnimate, vizFrames, buildVizUiPlan } = await import("./viz.js");

const LAYOUT = ["u", "v", "p", "mask"];
let dir: string;
let stdout: ReturnType<typeof vi.spyOn>;
let stderr: ReturnType<typeof vi.spyOn>;

beforeEach(() => {
  captured.length = 0;
  dir = mkdtempSync(join(tmpdir(), "viz-fieldnames-"));
  const kb = new KB(join(dir, "kb.sqlite"));
  kb.addDataset({ id: "wake_sim", fieldNames: LAYOUT });
  kb.addSimulation({ id: "wake_sim-s001", datasetId: "wake_sim", runCode: "def rollout(): pass",
                     tags: ["agent", "codex"] });
  kb.close();
  stdout = vi.spyOn(process.stdout, "write").mockImplementation(() => true);
  stderr = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
});

afterEach(() => {
  stdout.mockRestore();
  stderr.mockRestore();
  rmSync(dir, { recursive: true, force: true });
});

describe("viz CLI reads the run's fieldNames while the KB is still open", () => {

  it("vizAnimate passes the run's channel layout to the renderer", async () => {
    await vizAnimate(dir, { simulation: "wake_sim-s001" });
    expect(captured).toHaveLength(1);
    // A use-after-close would have THROWN before reaching here; an un-threaded fieldNames
    // would silently render the dataset RULE default.
    expect(captured[0]!.fieldNames).toEqual(LAYOUT);
    expect(captured[0]!.datasetId).toBe("wake_sim");
  });

  it("vizFrames passes the run's channel layout to the renderer", async () => {
    await vizFrames(dir, { simulation: "wake_sim-s001" });
    expect(captured).toHaveLength(1);
    expect(captured[0]!.fieldNames).toEqual(LAYOUT);
  });

  it("a dataset with no declared fieldNames yields undefined, not a crash (rule-default path)", async () => {
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "bare" });
    kb.addSimulation({ id: "bare-s001", datasetId: "bare", runCode: "x" });
    kb.close();
    await vizAnimate(dir, { simulation: "bare-s001" });
    expect(captured[0]!.fieldNames).toEqual([]); // Dataset.fieldNames defaults to []
  });
});

describe("viz animate CLI wires the staged replay artifact", () => {
  const stageNpz = (id: string) => {
    mkdirSync(join(dir, "rollouts"), { recursive: true });
    writeFileSync(join(dir, "rollouts", `${id}.npz`), "PK\x03\x04stub"); // presence is the only thing checked
    return join(dir, "rollouts", `${id}.npz`);
  };

  it("passes replayArtifact when rollouts/<id>.npz exists (replay, not reroll)", async () => {
    const npz = stageNpz("wake_sim-s001");
    await vizAnimate(dir, { simulation: "wake_sim-s001" });
    expect(captured).toHaveLength(1);
    // Without the threading the CLI would always reroll and this would stay undefined.
    expect(captured[0]!.replayArtifact).toBe(npz);
  });

  it("omits replayArtifact when no staged rollout exists (falls back to reroll)", async () => {
    await vizAnimate(dir, { simulation: "wake_sim-s001" });
    expect(captured).toHaveLength(1);
    expect(captured[0]!.replayArtifact).toBeUndefined();
  });

  it("threads run.json spec.spatialScale into the render (coarse-grid caption)", async () => {
    stageNpz("wake_sim-s001");
    writeFileSync(join(dir, "run.json"), JSON.stringify({ spec: { spatialScale: 0.5 } }));
    await vizAnimate(dir, { simulation: "wake_sim-s001" });
    expect(captured[0]!.spatialScale).toBe(0.5);
  });

  // The renderer loads julia through the eval child's own juliacall loader, so the reroll runs the
  // real program and the language must reach it; the caveat is warned on stderr.
  it("rerolls a julia sim with NO staged rollout, passing the language and warning about it", async () => {
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "cyl_julia", fieldNames: LAYOUT });
    kb.addSimulation({ id: "cyl_julia-s001", datasetId: "cyl_julia",
                       runCode: "function rollout() end", language: "julia", tags: ["agent", "codex"] });
    kb.close();
    process.exitCode = 0;
    await vizAnimate(dir, { simulation: "cyl_julia-s001" });
    expect(captured).toHaveLength(1);
    expect(captured[0]?.language).toBe("julia");
    expect(captured[0]?.replayArtifact).toBeUndefined();
    expect(process.exitCode).toBe(0);
    const err = stderr.mock.calls.map((c) => String(c[0])).join("");
    expect(err).toMatch(/RE-ROLL, not a replay/);
    expect(err).toMatch(/juliaProject/);          // the residual, julia-specific caveat is NAMED
  });

  it("a julia sim WITH a staged rollout replays it (faithful) instead of refusing", async () => {
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "cyl_julia", fieldNames: LAYOUT });
    kb.addSimulation({ id: "cyl_julia-s002", datasetId: "cyl_julia",
                       runCode: "function rollout() end", language: "julia", tags: ["agent", "codex"] });
    kb.close();
    const npz = stageNpz("cyl_julia-s002");
    await vizAnimate(dir, { simulation: "cyl_julia-s002" });
    expect(captured).toHaveLength(1);
    expect(captured[0]!.replayArtifact).toBe(npz);
  });

  it("replays a staged rollout whose KB record is GONE (simId reuse) — no stub row needed", async () => {
    // No KB record for this id, but retention staged its rollout. The self-describing npz backfills
    // dataset_id/fields python-side, so the render must proceed instead of throwing 'not found'.
    const npz = stageNpz("ghost-s007");
    process.exitCode = 0;
    await vizAnimate(dir, { simulation: "ghost-s007" });
    expect(captured).toHaveLength(1);
    expect(captured[0]!.replayArtifact).toBe(npz);
    expect(captured[0]!.datasetId).toBe("");        // no record → empty; python fills from the npz
    expect(process.exitCode).not.toBe(1);
  });

  it("a record-less id with NO staged rollout still fails cleanly (nothing to replay)", async () => {
    process.exitCode = 0;
    await vizAnimate(dir, { simulation: "ghost-none" });
    expect(captured).toHaveLength(0);               // no record AND no npz → cannot render
    expect(process.exitCode).toBe(1);
    const out = stdout.mock.calls.map((c) => String(c[0])).join("");
    expect(out).toMatch(/not found and no staged rollout/);
    process.exitCode = 0;
  });
});

describe("viz animate treats the experiment as read-only", () => {
  // Opening `<experiment>/kb.sqlite` IN PLACE on a WAL-mode KB creates `-wal`/`-shm` sidecars beside
  // the database, so rendering a pulled or archived run bundle would MUTATE it on a workflow that
  // reads nothing but the KB. `vizAnimate` goes through `withIsolatedKb`, which cold-copies
  // db+wal+shm to a temp dir and writes media outside the experiment.

  it("renders from a bundle directory it cannot write to", async () => {
    // The sharpest statement of the fix, and not vacuous: opening a WAL-mode kb.sqlite IN PLACE
    // requires creating `-wal`/`-shm` NEXT TO IT, so an in-place open of a read-only bundle fails
    // outright. The cold copy needs only read access. (A clean close does remove the sidecars, so
    // merely asserting they are absent afterwards would pass against an in-place open too.)
    const out = mkdtempSync(join(tmpdir(), "viz-out-"));
    chmodSync(dir, 0o555);
    try {
      await vizAnimate(dir, { simulation: "wake_sim-s001", outDir: out });
      expect(captured).toHaveLength(1);                 // it really did read the KB and render
      expect(captured[0]!.datasetId).toBe("wake_sim");
      expect(existsSync(join(dir, "kb.sqlite-wal"))).toBe(false);
    } finally {
      chmodSync(dir, 0o755);
      rmSync(out, { recursive: true, force: true });
    }
  });

  it("still reads fieldNames through the isolated copy (no use-after-close)", async () => {
    const out = mkdtempSync(join(tmpdir(), "viz-out-"));
    try {
      await vizAnimate(dir, { simulation: "wake_sim-s001", outDir: out });
      expect(captured[0]!.fieldNames).toEqual(LAYOUT);
      expect(captured[0]!.agent).toBe("codex");
    } finally {
      rmSync(out, { recursive: true, force: true });
    }
  });

  it("writes media to the caller's --out-dir, never into <experiment>/viz", async () => {
    const out = mkdtempSync(join(tmpdir(), "viz-out-"));
    try {
      await vizAnimate(dir, { simulation: "wake_sim-s001", outDir: out });
      expect(captured[0]!.outPath).toBe(join(out, "wake_sim-s001.mp4"));
      expect(existsSync(join(dir, "viz"))).toBe(false);
    } finally {
      rmSync(out, { recursive: true, force: true });
    }
  });
});

describe("viz re-rolls load the run's application and the dataset's access code", () => {
  const saved = process.env.AUTOSIM_APP_DIR;
  afterEach(() => {
    if (saved === undefined) delete process.env.AUTOSIM_APP_DIR;
    else process.env.AUTOSIM_APP_DIR = saved;
  });

  const addProblemNewDataset = () => {
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "heat1d", accessCode: "def load_samples(): ...", fieldNames: ["u"] });
    kb.addSimulation({ id: "heat1d-s001", datasetId: "heat1d", runCode: "def rollout(): pass" });
    kb.close();
  };

  it("passes the dataset's access code to animate and frames", async () => {
    addProblemNewDataset();
    await vizAnimate(dir, { simulation: "heat1d-s001" });
    await vizFrames(dir, { simulation: "heat1d-s001" });
    expect(captured.map((r) => r.accessCode)).toEqual(["def load_samples(): ...", "def load_samples(): ..."]);
  });

  it("exports the application directories of run.json as AUTOSIM_APP_DIR", async () => {
    addProblemNewDataset();
    delete process.env.AUTOSIM_APP_DIR;
    const app = join(dir, "project", "autosim");
    mkdirSync(app, { recursive: true });
    writeFileSync(join(app, "__init__.py"), "");
    writeFileSync(join(dir, "run.json"), JSON.stringify({ spec: { applications: [app] } }));
    await vizFrames(dir, { simulation: "heat1d-s001" });
    expect(process.env.AUTOSIM_APP_DIR).toMatch(/project\/autosim$/);
  });

  it("keeps an exported AUTOSIM_APP_DIR and notes a recorded directory that is gone", async () => {
    addProblemNewDataset();
    writeFileSync(join(dir, "run.json"), JSON.stringify({ spec: { applications: [join(dir, "gone")] } }));
    process.env.AUTOSIM_APP_DIR = dir;
    await vizFrames(dir, { simulation: "heat1d-s001" });
    expect(process.env.AUTOSIM_APP_DIR).toBe(dir);
    delete process.env.AUTOSIM_APP_DIR;
    await vizFrames(dir, { simulation: "heat1d-s001" });
    expect(process.env.AUTOSIM_APP_DIR).toBeUndefined();
    const err = stderr.mock.calls.map((c) => String(c[0])).join("");
    expect(err).toMatch(/application directory .*gone of run\.json not found/);
  });
});

describe("viz ui plan", () => {
  it("defaults to marimo run on a single run directory or kb.sqlite", () => {
    const plan = buildVizUiPlan([dir], {}, { AUTOSIM_EVAL_PYTHON: "/opt/py/bin/python" });
    expect(plan.mode).toBe("run");
    expect(plan.python).toBe("/opt/py/bin/python");
    expect(plan.args.slice(0, 6)).toEqual(["-m", "marimo", "run", "--no-sandbox", "--host", "127.0.0.1"]);
    expect(plan.args.slice(-3)).toEqual(["--", "--run", dir]);
    expect(plan.env.AUTOSIM_VIZ_RUN_PATHS).toBe(JSON.stringify([dir]));
    expect(plan.env.PYTHONPATH).toMatch(/py$/);
  });

  it("supports --edit, --port, --headless, custom --notebook copy, and runs.toml catalogs", () => {
    const customNb = join(dir, "custom", "my_analysis.py");
    const editPlan = buildVizUiPlan([join(dir, "kb.sqlite")], { edit: true, host: "0.0.0.0", port: 8918, headless: true, notebook: customNb }, { AUTOSIM_EVAL_PYTHON: "/opt/py/bin/python" });
    expect(editPlan.mode).toBe("edit");
    expect(editPlan.args).toContain("--watch");
    expect(editPlan.args).toContain("--headless");
    expect(editPlan.args).toContain("--port");
    expect(editPlan.args).toContain("8918");
    expect(existsSync(customNb)).toBe(true);
    expect(editPlan.notebookPath).toBe(customNb);
    expect(editPlan.copiedNote).toMatch(/copied the bundled analysis notebook/);

    const toml = join(dir, "runs.toml");
    writeFileSync(toml, '[[run]]\nkey = "a"\npath = "."\n');
    const tomlPlan = buildVizUiPlan([toml], {}, { AUTOSIM_EVAL_PYTHON: "/opt/py/bin/python" });
    expect(tomlPlan.args.slice(-3)).toEqual(["--", "--runs", toml]);
    expect(tomlPlan.env.AUTOSIM_VIZ_RUNS).toBe(toml);
    expect(tomlPlan.env.AUTOSIM_VIZ_RUN_PATHS).toBeUndefined();
  });

  it("rejects missing paths, non-run directories, and invalid ports", () => {
    expect(() => buildVizUiPlan([], {})).toThrow(/at least one/);
    expect(() => buildVizUiPlan([join(dir, "missing")], {})).toThrow(/path not found/);
    expect(() => buildVizUiPlan([dir], { port: 70000 })).toThrow(/--port must be an integer/);
    const parent = mkdtempSync(join(tmpdir(), "autosim-viz-parent-"));
    const child = join(parent, "run1");
    mkdirSync(child);
    writeFileSync(join(child, "run.json"), "{}");
    const empty = join(parent, "empty");
    mkdirSync(empty);
    try {
      expect(() => buildVizUiPlan([parent], {})).toThrow(/found run directories:.*run1/);
      expect(() => buildVizUiPlan([empty], {})).toThrow(/not a run directory/);
    } finally {
      rmSync(parent, { recursive: true, force: true });
    }
  });
});
