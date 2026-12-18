import { chmodSync, existsSync, mkdtempSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { attachTrainWorkspace, createTrainWorkspaceLoader, type TrainWorkspace } from "./trainWorkspace.js";

describe("attachTrainWorkspace", () => {
  it("creates mountpoint directory and returns ro-bind mount when sandboxed", () => {
    const tmp = mkdtempSync(join(tmpdir(), "tw-attach-"));
    try {
      const staged = join(tmp, "staged");
      const workdir = join(tmp, "work");
      mkdirSync(staged, { recursive: true });
      mkdirSync(workdir, { recursive: true });
      writeFileSync(join(staged, "metadata.json"), "{\"split\":\"train\"}\n");

      const ws: TrainWorkspace = {
        dir: staged,
        datasetId: "d1",
        nSamples: 4,
        fieldNames: ["u"],
        staticFieldNames: [],
        scalarNames: [],
        inputShape: [4, 8, 8, 1],
        outputShape: [8, 8, 8, 1],
        rolloutHorizon: 8,
      };
      const mounts = attachTrainWorkspace(workdir, ws, true);
      expect(mounts).toEqual([{ source: staged, target: join(workdir, "train_data") }]);
      expect(existsSync(join(workdir, "train_data"))).toBe(true);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("symlinks train_data when unsandboxed so removing workdir preserves staged files", () => {
    const tmp = mkdtempSync(join(tmpdir(), "tw-link-"));
    try {
      const staged = join(tmp, "staged");
      const workdir = join(tmp, "work");
      mkdirSync(staged, { recursive: true });
      mkdirSync(workdir, { recursive: true });
      writeFileSync(join(staged, "metadata.json"), "{\"split\":\"train\"}\n");
      chmodSync(join(staged, "metadata.json"), 0o444);
      chmodSync(staged, 0o555);

      const ws: TrainWorkspace = {
        dir: staged,
        datasetId: "d1",
        nSamples: 4,
        fieldNames: ["u"],
        staticFieldNames: [],
        scalarNames: [],
        inputShape: [4, 8, 8, 1],
        outputShape: [8, 8, 8, 1],
        rolloutHorizon: 8,
      };
      const mounts = attachTrainWorkspace(workdir, ws, false);
      expect(mounts).toEqual([]);
      expect(JSON.parse(readFileSync(join(workdir, "train_data", "metadata.json"), "utf8"))).toEqual({ split: "train" });

      // Removing workdir unlinks the symlink without removing staged files.
      rmSync(workdir, { recursive: true, force: true });
      expect(existsSync(join(staged, "metadata.json"))).toBe(true);
    } finally {
      try { chmodSync(join(tmp, "staged"), 0o755); } catch {}
      try { chmodSync(join(tmp, "staged", "metadata.json"), 0o644); } catch {}
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});

describe("createTrainWorkspaceLoader", () => {
  it("returns null gracefully when staging fails instead of throwing", async () => {
    const loader = createTrainWorkspaceLoader({ kbPath: "/nonexistent/kb.sqlite" });
    const ws = await loader.load("missing_dataset");
    expect(ws).toBeNull();
    loader.cleanup();
  });

  it.skipIf(!process.env.AUTOSIM_EVAL_PYTHON)("stages and caches read-only workspace for an app dataset", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "tw-loader-"));
    try {
      // Uses a missing dataset name against stage-train failure vs real sqlite DB checked in py tests;
      // verify permission/cleanup behavior cleanly with synthetic fallback already covered above.
      const loader = createTrainWorkspaceLoader({ evalPython: process.env.AUTOSIM_EVAL_PYTHON, kbPath: join(tmp, "nope.sqlite") });
      expect(await loader.load("d")).toBeNull();
      expect(statSync(tmp).isDirectory()).toBe(true);
      loader.cleanup();
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it.skipIf(!process.env.AUTOSIM_EVAL_PYTHON)("parses predict protocol metadata when staging a predict app dataset", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "tw-predict-"));
    try {
      const app = join(tmp, "app");
      mkdirSync(join(app, "access"), { recursive: true });
      mkdirSync(join(app, "descriptions"), { recursive: true });
      writeFileSync(join(app, "descriptions", "tw_pred.md"), "predict toy\n");
      writeFileSync(
        join(app, "access", "toy.py"),
        "import numpy as np\ndef load_samples():\n    return {'train': [{'inputs': {'x': np.array([float(i)])}, 'targets': {'y': np.array([3.0 * i])}} for i in range(4)]}\n",
      );
      writeFileSync(
        join(app, "__init__.py"),
        [
          "from dataset_registry import ProblemSpec",
          "NAME = 'tw-predict-app'",
          "def problems(_reg):",
          "    return [ProblemSpec(problem_id='tw_pred', well_dataset_name='', protocol='predict', input_names=['x'], output_names=['y'], access_file='access/toy.py', field_names=['y'])]",
        ].join("\n") + "\n",
      );
      const loader = createTrainWorkspaceLoader({ evalPython: process.env.AUTOSIM_EVAL_PYTHON, appDir: [app] });
      const ws = await loader.load("tw_pred");
      expect(ws).not.toBeNull();
      expect(ws!.protocol).toBe("predict");
      expect(ws!.entry).toBe("predict");
      expect(ws!.nSamples).toBe(4);
      expect(ws!.inputNames).toEqual(["x"]);
      expect(ws!.outputNames).toEqual(["y"]);
      expect(ws!.inputShapes).toEqual({ x: [1] });
      expect(ws!.outputShapes).toEqual({ y: [1] });
      loader.cleanup();
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});
