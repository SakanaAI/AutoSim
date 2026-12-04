// Views defined by an application (`<app dir>/views/<dataset id>.py`): plots, animations and data
// series of each admitted version, run by the data plane (`python -m autosim_render views`) from the
// version's staged rollout, written to `views/<version id>/<view name>/` in the run directory and
// listed in `views/manifest.json`. An optional `<app dir>/views/<dataset id>.js` viewer module is
// copied unchanged to `views/<dataset id>.js` for a viewer to load. No prompt reads them and no agent
// namespace shows them (`AGENT_HIDDEN_BUNDLE_DIRS`); a view never changes a score.
//
// Before a run, the check of the application code (`src/config/appCheck.ts`, `check_views` in
// `py/autosim_eval/app_checks.py`) imports each view module and runs it on training cases; a broken
// view stops the start. During the run a view that fails prints a warning and is recorded in the
// manifest, and the search continues. `autosim viz views` runs the views of a finished run again.

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join, relative } from "node:path";

import { applicationDirs } from "../config/application.js";
import type { KB } from "../kb/store.js";
import type { IterationLog } from "../loop/types.js";
import { resolveStagedRollout } from "../loop/rolloutStaging.js";
import { evalPython, pyDir } from "../util/pythonPlane.js";
import { versionLabel } from "../util/versionIds.js";

export const VIEWS_DIR = "views";
export const VIEWS_MANIFEST = "manifest.json";
export const VIEWS_SCHEMA = "autosim-views/1";
/** One data plane call over all views of the listed versions: the Python side stops starting views
 *  after `CALL_SECONDS` (each view has its own limit of 120 s); the control plane kills the process
 *  `GRACE_SECONDS` later. */
const CALL_SECONDS = 600;
const GRACE_SECONDS = 30;

/** The view module of a dataset in the loaded application directories, or null. */
export interface ViewModule {
  datasetId: string;
  appDir: string;
  /** `<app dir>/views/<dataset id>.py` */
  path: string;
  /** `<app dir>/views/<dataset id>.js` when the application ships a viewer module. */
  viewer: string | null;
}

export function viewModuleFor(datasetId: string, dirs: readonly string[] = applicationDirs()): ViewModule | null {
  for (const appDir of dirs) {
    const path = join(appDir, VIEWS_DIR, `${datasetId}.py`);
    if (!existsSync(path)) continue;
    const viewer = join(appDir, VIEWS_DIR, `${datasetId}.js`);
    return { datasetId, appDir, path, viewer: existsSync(viewer) ? viewer : null };
  }
  return null;
}

export interface ViewFile { path: string; kind: string; bytes: number }
export interface ViewResult {
  name: string; title: string; caption: string | null; files: ViewFile[]; seconds: number; error: string | null;
}
interface VersionResult { id: string; error: string | null; views: ViewResult[] }
interface RunResponse { ok: boolean; error: string | null; views: { name: string; title: string }[]; versions: VersionResult[] }
/** Run `python -m autosim_render views` with one JSON request. Rejects on a crash, a time-out or an
 *  unreadable response, with the end of the process's stderr. */
export function callViews<T>(req: Record<string, unknown>, timeoutMs = (CALL_SECONDS + GRACE_SECONDS) * 1000): Promise<T> {
  return new Promise((resolveP, rejectP) => {
    const child = spawn(evalPython(), ["-m", "autosim_render", "views"], { cwd: pyDir(), stdio: ["pipe", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    const tail = (): string => stderr.trim().split("\n").slice(-12).join("\n");
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      rejectP(new Error(`the views process timed out after ${Math.round(timeoutMs / 1000)} s${tail() ? `:\n${tail()}` : ""}`));
    }, timeoutMs);
    child.stdout.on("data", (d) => (stdout += d.toString()));
    child.stderr.on("data", (d) => (stderr += d.toString()));
    child.on("error", (err) => {
      clearTimeout(timer);
      rejectP(new Error(`the views process could not start: ${err.message}`));
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      try {
        resolveP(JSON.parse(stdout.trim()) as T);
      } catch {
        rejectP(new Error(`the views process exited ${code} without a response${tail() ? `:\n${tail()}` : ""}`));
      }
    });
    child.stdin.write(JSON.stringify(req));
    child.stdin.end();
  });
}

// ── manifest ────────────────────────────────────────────────────────────────────────────────────

export interface ViewsManifest {
  schema: typeof VIEWS_SCHEMA;
  datasets: Record<string, {
    source: string; sha256: string; views: { name: string; title: string }[]; viewer: string | null;
  }>;
  versions: Record<string, {
    datasetId: string; label: string; rollout: string | null; updatedAt: string; error: string | null;
    views: ViewResult[];
  }>;
}

export function readViewsManifest(runDir: string): ViewsManifest {
  const path = join(runDir, VIEWS_DIR, VIEWS_MANIFEST);
  try {
    const raw = JSON.parse(readFileSync(path, "utf8")) as Partial<ViewsManifest>;
    if (raw && raw.schema === VIEWS_SCHEMA) {
      return { schema: VIEWS_SCHEMA, datasets: raw.datasets ?? {}, versions: raw.versions ?? {} };
    }
  } catch { /* absent or unreadable: start a new one */ }
  return { schema: VIEWS_SCHEMA, datasets: {}, versions: {} };
}

function writeViewsManifest(runDir: string, manifest: ViewsManifest): void {
  const dir = join(runDir, VIEWS_DIR);
  mkdirSync(dir, { recursive: true });
  const path = join(dir, VIEWS_MANIFEST);
  const tmp = `${path}.tmp-${process.pid}`;
  writeFileSync(tmp, `${JSON.stringify(manifest, null, 2)}\n`);
  renameSync(tmp, path);
}

/** The reader's name of a version (`V<n>`), as every other text of a run names it. */
export { versionLabel };

export interface VersionToView { id: string; label?: string; rollout: string | null; metrics: Record<string, number> }

/** Run the views of one dataset's versions and record them in the manifest. Never throws: a failure
 *  of the call is recorded on every listed version. Returns the versions' records. */
export async function runViewsFor(
  runDir: string, mod: ViewModule, versions: readonly VersionToView[],
): Promise<ViewsManifest["versions"][string][]> {
  const viewsDir = join(runDir, VIEWS_DIR);
  mkdirSync(viewsDir, { recursive: true });
  const runnable = versions.filter((v) => v.rollout);
  let res: RunResponse | null = null;
  let callError: string | null = null;
  if (runnable.length) {
    try {
      res = await callViews<RunResponse>({
        appDir: mod.appDir, datasetId: mod.datasetId, outDir: viewsDir,
        versions: runnable.map((v) => ({ id: v.id, label: v.label ?? versionLabel(v.id), rollout: v.rollout, metrics: v.metrics })),
      });
      if (!res.ok) callError = res.error ?? "the view module could not be used";
    } catch (error) {
      callError = (error as Error).message;
    }
  }
  const manifest = readViewsManifest(runDir);
  let viewer: string | null = null;
  if (mod.viewer) {
    viewer = `${mod.datasetId}.js`;
    try {
      copyFileSync(mod.viewer, join(viewsDir, viewer));
    } catch (error) {
      viewer = null;
      callError = callError ?? `the viewer module ${mod.viewer} could not be copied: ${(error as Error).message}`;
    }
  }
  const source = readFileSync(mod.path);
  manifest.datasets[mod.datasetId] = {
    source: mod.path,
    sha256: createHash("sha256").update(source).digest("hex"),
    views: res?.ok ? res.views : (manifest.datasets[mod.datasetId]?.views ?? []),
    viewer,
  };
  const now = new Date().toISOString();
  const records = versions.map((v) => {
    const got = res?.versions.find((r) => r.id === v.id);
    const record = {
      datasetId: mod.datasetId,
      label: v.label ?? versionLabel(v.id),
      rollout: v.rollout ? relative(runDir, v.rollout).split("\\").join("/") : null,
      updatedAt: now,
      error: !v.rollout ? "no staged rollout for this version (the stub evaluator stages none)"
        : callError ?? got?.error ?? (got ? null : "no result for this version"),
      views: got?.views ?? [],
    };
    // A failed call leaves no output of this version; files of an earlier call are removed so the
    // directory matches the manifest.
    if (record.error && !record.views.length) rmSync(join(viewsDir, v.id), { recursive: true, force: true });
    manifest.versions[v.id] = record;
    return record;
  });
  writeViewsManifest(runDir, manifest);
  return records;
}

/** The warning lines of a version record: one per failed view, or one for the whole version. */
export function viewWarnings(record: ViewsManifest["versions"][string], versionId: string): string[] {
  const where = `${VIEWS_DIR}/${VIEWS_MANIFEST}`;
  if (record.error) return [`[views] warning: ${record.label} (${versionId}): views not produced: ${record.error} (${where})\n`];
  return record.views.filter((v) => v.error)
    .map((v) => `[views] warning: ${record.label} (${versionId}): view ${v.name} failed: ${v.error} (${where})\n`);
}

function describeRecord(record: ViewsManifest["versions"][string]): string {
  if (record.error) return "views not produced (warning above)";
  const ok = record.views.filter((v) => !v.error);
  const files = ok.reduce((n, v) => n + v.files.length, 0);
  return `${ok.length} of ${record.views.length} view(s), ${files} file(s)`;
}

/** The loop hook of a run whose application defines views for at least one dataset, or undefined.
 *  After each admitted version it runs the dataset's views from the version's staged rollout. It
 *  never throws. */
export function viewHooks(o: {
  kb: KB; runDir: string; rolloutDir: string; datasetIds: readonly string[];
  /** The run's evaluator (`--eval`). Views read the rollouts the Python evaluator (`subprocess`)
   *  stages; under any other evaluator the hook prints one line per view file and runs nothing. */
  evaluator?: string;
  /** Progress lines (one per version); warnings always go to stderr. */
  write?: (line: string) => void;
  dirs?: readonly string[];
}): { afterIteration: (log: IterationLog) => Promise<void> } | undefined {
  const modules = new Map<string, ViewModule>();
  for (const id of o.datasetIds) {
    const mod = viewModuleFor(id, o.dirs ?? applicationDirs());
    if (mod) modules.set(id, mod);
  }
  if (modules.size === 0) return undefined;
  const warn = (line: string): void => { try { process.stderr.write(line); } catch { /* full disk */ } };
  const evaluator = o.evaluator ?? "subprocess";
  if (evaluator !== "subprocess") {
    for (const mod of modules.values()) {
      warn(`[views] ${mod.datasetId}: ${mod.path} is not checked and will not run: views read the rollouts that ` +
        `the Python evaluator stages, and this run uses --eval ${evaluator}\n`);
    }
    return undefined;
  }
  return {
    afterIteration: async (log) => {
      const mod = modules.get(log.datasetId);
      if (!mod || !log.admitted) return;
      // The pass runs between iterations, after the agent and evaluation times of the iteration were
      // reported, so its own wall-clock time is printed with its result.
      const t0 = Date.now();
      try {
        const sim = o.kb.getSimulation(log.simulationId);
        const [record] = await runViewsFor(o.runDir, mod, [{
          id: log.simulationId,
          rollout: resolveStagedRollout(o.rolloutDir, log.simulationId),
          metrics: sim?.metrics ?? {},
        }]);
        if (!record) return;
        for (const line of viewWarnings(record, log.simulationId)) warn(line);
        const seconds = ((Date.now() - t0) / 1000).toFixed(1);
        o.write?.(`[views] ${record.label}: ${describeRecord(record)}; views ${seconds} s` +
          `${record.error ? "" : ` (${VIEWS_DIR}/${log.simulationId}/)`}\n`);
      } catch (error) {
        warn(`[views] warning: ${log.simulationId}: views not produced: ${(error as Error).message}\n`);
      }
    },
  };
}

/** Run the views of a finished run again (`autosim viz views`) for the given stored versions: those
 *  of datasets with a view module. Returns the version records and the datasets without a module;
 *  prints warnings. */
export async function rerunViews(
  runDir: string, sims: readonly { id: string; datasetId: string; metrics: Record<string, number> }[],
  opts: { dirs?: readonly string[] } = {},
): Promise<{ versions: (ViewsManifest["versions"][string] & { id: string })[]; skipped: string[] }> {
  const rolloutDir = join(runDir, "rollouts");
  const byDataset = new Map<string, typeof sims[number][]>();
  for (const sim of sims) byDataset.set(sim.datasetId, [...(byDataset.get(sim.datasetId) ?? []), sim]);
  const out: (ViewsManifest["versions"][string] & { id: string })[] = [];
  const skipped: string[] = [];
  for (const [datasetId, list] of byDataset) {
    const mod = viewModuleFor(datasetId, opts.dirs ?? applicationDirs());
    if (!mod) {
      skipped.push(datasetId);
      continue;
    }
    const versions = list.map((sim) => ({ id: sim.id, rollout: resolveStagedRollout(rolloutDir, sim.id), metrics: sim.metrics }));
    const records = await runViewsFor(runDir, mod, versions);
    records.forEach((r, i) => out.push({ id: versions[i]!.id, ...r }));
  }
  for (const r of out) for (const line of viewWarnings(r, r.id)) process.stderr.write(line);
  return { versions: out, skipped };
}
