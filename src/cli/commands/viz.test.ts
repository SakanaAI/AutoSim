// The render CLI must read the run's channel layout from the KB *before* it closes it.
//
// `vizAnimate`/`vizFrames` open a KB, pull runCode/datasetId inside a try, and close it in a
// `finally` — then call the renderer. Reading `dataset.fieldNames` after that `finally` is a
// use-after-close: `node:sqlite` throws, and the failure is a runtime error no type-check catches.
// These tests drive the real CLI functions against a real KB file with the renderer mocked, so a
// regression in the READ ORDER fails here.

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { mkdtempSync, rmSync, mkdirSync, writeFileSync, existsSync, chmodSync, realpathSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { KB } from "../../kb/store.js";

const captured: Record<string, unknown>[] = [];

vi.mock("../../viz/animate.js", () => ({
  renderAnimation: vi.fn(async (req: Record<string, unknown>) => {
    captured.push(req);
    return { ok: true, path: "/x.mp4", paths: ["/x.mp4"], format: "mp4", steps: 1, meanRmse: null, message: "" };
  }),
  cachedAnimations: () => [] as string[],
}));

// The viewer data are written by a stub: an empty run.json that names the run it came from.
const exported: string[] = [];
vi.mock("../../viz/viewerData.js", () => ({
  exportViewerData: vi.fn(async ({ runDir, outDir }: { runDir: string; outDir: string }) => {
    exported.push(runDir);
    const key = basename(runDir);
    mkdirSync(join(outDir, key), { recursive: true });
    writeFileSync(join(outDir, key, "run.json"), JSON.stringify({ versions: [], exportedFrom: runDir }));
    writeFileSync(join(outDir, "runs.json"), JSON.stringify({ runs: [{ key, label: key }] }));
    return { outDir, runs: [{ key, label: key }], warnings: [] };
  }),
}));

vi.mock("../../viz/frames.js", () => ({
  renderFrames: vi.fn(async (req: Record<string, unknown>) => {
    captured.push(req);
    return { ok: true, paths: [], steps: [], meanRmse: null, message: "" };
  }),
}));

const { vizGraph, vizAnimate, vizFrames, startVizUi } = await import("./viz.js");

const LAYOUT = ["u", "v", "p", "mask"];
let dir: string;
let stdout: ReturnType<typeof vi.spyOn>;
let stderr: ReturnType<typeof vi.spyOn>;

beforeEach(() => {
  captured.length = 0;
  exported.length = 0;
  dir = realpathSync(mkdtempSync(join(tmpdir(), "viz-fieldnames-")));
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

describe("viz ui", () => {
  it("serves the viewer and the exported data of a run on 127.0.0.1 without a browser in headless mode", async () => {
    writeFileSync(join(dir, "status.json"), JSON.stringify({ schema: "autosim-run-status/1", status: "complete" }));
    const server = await startVizUi([dir], { headless: true });
    try {
      const printed = stdout.mock.calls.map((c) => String(c[0])).join("");
      expect(printed).toBe(`AutoSim viewer: ${server.url}\n`);
      expect(server.url).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/$/);
      expect(await (await fetch(server.url)).text()).toContain('src="js/app.js"');
      const runs = (await (await fetch(new URL("data/runs.json", server.url))).json()) as { runs: Array<{ key: string; runDir: string }> };
      expect(runs.runs).toEqual([expect.objectContaining({ key: basename(dir), runDir: dir })]);
      const run = await (await fetch(new URL(`data/${runs.runs[0]!.key}/run.json`, server.url))).json();
      expect(run).toEqual({ versions: [], exportedFrom: dir });
      expect(await (await fetch(new URL(`data/${runs.runs[0]!.key}/status.json`, server.url))).json()).toMatchObject({ status: "complete" });
      expect(exported).toEqual([dir]);
    } finally {
      await server.close();
    }
  });

  it("rejects missing paths, directories without runs, and invalid ports", async () => {
    await expect(startVizUi([], { headless: true })).rejects.toThrow(/at least one run directory/);
    await expect(startVizUi([join(dir, "missing")], { headless: true })).rejects.toThrow(/path not found/);
    await expect(startVizUi([dir], { headless: true, port: 70000 })).rejects.toThrow(/--port must be an integer/);
    const empty = mkdtempSync(join(tmpdir(), "autosim-viz-empty-"));
    try {
      await expect(startVizUi([empty], { headless: true })).rejects.toThrow(/not a run directory/);
    } finally {
      rmSync(empty, { recursive: true, force: true });
    }
  });
});
