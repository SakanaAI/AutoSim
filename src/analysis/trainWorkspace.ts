/**
 * Agent-facing read-only training data workspace.
 *
 * Stages ONLY the `train` split of a dataset once per run (`python -m autosim_eval stage-train`),
 * marks the staged directory read-only, and attaches it at `./train_data/` inside each agent's
 * workdir (via `--ro-bind` under bubblewrap, or a symlink when unsandboxed).
 */
import { execFile } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import type { ReadOnlyMount } from "./agentSandbox.js";

const execFileAsync = promisify(execFile);

export interface TrainWorkspace {
  dir: string;
  datasetId: string;
  protocol?: "rollout" | "predict";
  nSamples: number;
  fieldNames: string[];
  staticFieldNames: string[];
  scalarNames: string[];
  inputShape: number[];
  outputShape: number[];
  rolloutHorizon: number;
  entry?: string;
  inputNames?: string[];
  outputNames?: string[];
  inputShapes?: Record<string, number[]>;
  outputShapes?: Record<string, number[]>;
}

export interface TrainWorkspaceLoader {
  load: (datasetId: string) => Promise<TrainWorkspace | null>;
  cleanup: () => void;
}

function defaultPyDir(): string {
  const here = dirname(fileURLToPath(import.meta.url));
  return resolve(here, "..", "..", "py");
}

function makeReadOnly(dir: string): void {
  try {
    for (const entry of readdirSync(dir)) {
      chmodSync(join(dir, entry), 0o444);
    }
    chmodSync(dir, 0o555);
  } catch {
    // Best-effort permission hardening.
  }
}

function removeStagedDir(dir: string): void {
  try {
    if (!existsSync(dir)) return;
    chmodSync(dir, 0o755);
    for (const entry of readdirSync(dir)) {
      chmodSync(join(dir, entry), 0o644);
    }
  } catch {
    // Ignore chmod errors on partial directories.
  }
  rmSync(dir, { recursive: true, force: true });
}

function shapeMap(raw: unknown): Record<string, number[]> | undefined {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return undefined;
  const out: Record<string, number[]> = {};
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (Array.isArray(v)) out[k] = v.map(Number);
  }
  return out;
}

export function createTrainWorkspaceLoader(opts: {
  kbPath?: string;
  evalPython?: string;
  pyDir?: string;
  appDir?: string | readonly string[];
  seed?: number;
  horizon?: number;
} = {}): TrainWorkspaceLoader {
  const python = opts.evalPython || process.env.AUTOSIM_EVAL_PYTHON || "python3";
  const pyDir = opts.pyDir ?? defaultPyDir();
  const staged = new Map<string, Promise<TrainWorkspace | null>>();
  const createdDirs: string[] = [];

  const cleanup = (): void => {
    for (const d of createdDirs.splice(0)) {
      removeStagedDir(d);
    }
    staged.clear();
  };

  process.once("exit", cleanup);

  const stageOne = async (datasetId: string): Promise<TrainWorkspace | null> => {
    const outDir = mkdtempSync(join(tmpdir(), "autosim-train-ws-"));
    createdDirs.push(outDir);
    try {
      const args = [
        "-m", "autosim_eval", "stage-train",
        "--dataset", datasetId,
        "--out-dir", outDir,
      ];
      if (opts.kbPath) args.push("--kb", resolve(opts.kbPath));
      if (opts.appDir) {
        const dirs = Array.isArray(opts.appDir) ? opts.appDir : [opts.appDir];
        const joined = dirs.filter(Boolean).map((d) => resolve(d)).join(delimiter);
        if (joined) args.push("--app-dir", joined);
      }
      if (opts.seed !== undefined) args.push("--seed", String(opts.seed));
      if (opts.horizon !== undefined && opts.horizon > 0) args.push("--horizon", String(opts.horizon));

      await execFileAsync(python, args, {
        cwd: pyDir,
        env: { ...process.env, PYTHONPATH: process.env.PYTHONPATH ? `${pyDir}:${process.env.PYTHONPATH}` : pyDir },
        timeout: 180_000,
        maxBuffer: 16 * 1024 * 1024,
      });

      const meta = JSON.parse(readFileSync(join(outDir, "metadata.json"), "utf8")) as Record<string, unknown>;
      makeReadOnly(outDir);
      const protocol = meta.protocol === "predict" ? "predict" : "rollout";
      return {
        dir: outDir,
        datasetId,
        protocol,
        nSamples: Number(meta.n_samples ?? 0),
        fieldNames: Array.isArray(meta.field_names) ? meta.field_names.map(String) : [],
        staticFieldNames: Array.isArray(meta.static_field_names) ? meta.static_field_names.map(String) : [],
        scalarNames: Array.isArray(meta.scalar_names) ? meta.scalar_names.map(String) : [],
        inputShape: Array.isArray(meta.input_shape) ? meta.input_shape.map(Number) : [],
        outputShape: Array.isArray(meta.output_shape) ? meta.output_shape.map(Number) : [],
        rolloutHorizon: Number(meta.rollout_horizon ?? 0),
        ...(typeof meta.entry === "string" ? { entry: meta.entry } : {}),
        ...(Array.isArray(meta.input_names) ? { inputNames: meta.input_names.map(String) } : {}),
        ...(Array.isArray(meta.output_names) ? { outputNames: meta.output_names.map(String) } : {}),
        ...(meta.input_shapes ? { inputShapes: shapeMap(meta.input_shapes) } : {}),
        ...(meta.output_shapes ? { outputShapes: shapeMap(meta.output_shapes) } : {}),
      };
    } catch (err) {
      removeStagedDir(outDir);
      process.stderr.write(
        `[train-ws] stage-train failed for ${datasetId} (non-fatal): ${err instanceof Error ? err.message : String(err)}\n`,
      );
      return null;
    }
  };

  return {
    load(datasetId: string): Promise<TrainWorkspace | null> {
      let pending = staged.get(datasetId);
      if (!pending) {
        pending = stageOne(datasetId);
        staged.set(datasetId, pending);
      }
      return pending;
    },
    cleanup,
  };
}

/**
 * Expose a staged read-only training workspace at `<workdir>/train_data`.
 * When `sandboxed` is true, creates an empty mount point directory and returns a `--ro-bind` mount.
 * When `sandboxed` is false, symlinks `<workdir>/train_data` directly so `rmSync(workdir)` only
 * unlinks the symlink without deleting the shared staged workspace.
 */
export function attachTrainWorkspace(
  workdir: string,
  ws: TrainWorkspace | null | undefined,
  sandboxed: boolean,
): ReadOnlyMount[] {
  if (!ws || !existsSync(ws.dir)) return [];
  const target = join(workdir, "train_data");
  if (sandboxed) {
    mkdirSync(target, { recursive: true });
    return [{ source: ws.dir, target }];
  }
  try {
    if (!existsSync(target)) symlinkSync(ws.dir, target, "dir");
  } catch {
    // Non-fatal fallback if symlink already exists or FS forbids symlinks.
  }
  return [];
}
