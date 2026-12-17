// Viewer data: the files the results page loads (`runs.json`, `<key>/run.json`, rollout frames,
// view files), read from run directories by the data plane (`python -m autosim_render viewer-data`,
// `py/autosim_render/viewer_data.py`). `autosim viz export` writes them; `autosim viz ui` serves
// them beside the page. The run directory is only read. The layout and every field are listed in
// docs/protocols/viewer-data.md.

import { spawn } from "node:child_process";
import { resolve } from "node:path";

import { evalPython, pyDir } from "../util/pythonPlane.js";
import { resolveExperiment } from "./experiment.js";

export const VIEWER_DATA_SCHEMA = "autosim-viewer-data/1";
/** A run with many versions of 2D fields takes minutes (one PNG sprite per channel, sample and
 *  version); the process is killed after this long. */
const TIMEOUT_MS = 30 * 60 * 1000;

/** One entry of `runs.json`: one dataset of one run. */
export interface ViewerDataRun {
  /** Directory of the dataset's files under the output directory, and its name in the page URL:
   *  the run directory's name, with `-<dataset id>` when the run has several datasets. */
  key: string;
  title: string;
  description: string;
  label: string;
  datasetId: string;
  versions: number;
  rollout: "field2d" | "profile1d" | "series" | "predict1d" | "predict2d" | "clip" | "none";
}

export interface ViewerDataResult {
  outDir: string;
  runs: ViewerDataRun[];
  /** Parts of a run that could not be read (a missing application directory, an unreadable
   *  rollout); the rest of the data is written. */
  warnings: string[];
}

export interface ExportViewerDataOptions {
  /** A run directory (or its `kb.sqlite`), or several; each dataset of each run becomes one entry. */
  runDir: string | readonly string[];
  /** Output directory; created when missing. `runs.json` is replaced, the `<key>/` directories of the
   *  listed runs are written again, other files are kept. */
  outDir: string;
}

interface Response {
  ok: boolean;
  error?: string;
  out?: string;
  runs?: ViewerDataRun[];
  warnings?: string[];
}

/** Write the viewer data of one or more runs into `outDir`. The files hold only relative paths
 *  (`codeFile` is relative to the run directory or to the dataset's data directory). Rejects when a path is not a run
 *  directory, or when the data plane fails or times out, with the end of its stderr. */
export async function exportViewerData(opts: ExportViewerDataOptions): Promise<ViewerDataResult> {
  const runDirs = (typeof opts.runDir === "string" ? [opts.runDir] : [...opts.runDir]).map((p) => resolveExperiment(p).dir);
  if (runDirs.length === 0) throw new Error("viewer data: no run directory given");
  const outDir = resolve(opts.outDir);
  const req = { runs: runDirs, out: outDir };
  return await new Promise<ViewerDataResult>((resolveP, rejectP) => {
    const child = spawn(evalPython(), ["-m", "autosim_render", "viewer-data"], { cwd: pyDir(), stdio: ["pipe", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    const tail = (): string => stderr.trim().split("\n").slice(-12).join("\n");
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      rejectP(new Error(`viewer data: the data plane timed out after ${TIMEOUT_MS / 60000} min${tail() ? `:\n${tail()}` : ""}`));
    }, TIMEOUT_MS);
    child.stdout.on("data", (d) => (stdout += d.toString()));
    child.stderr.on("data", (d) => (stderr += d.toString()));
    child.on("error", (err) => {
      clearTimeout(timer);
      rejectP(new Error(`viewer data: the data plane could not start: ${err.message}`));
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      let resp: Response;
      try {
        resp = JSON.parse(stdout.trim()) as Response;
      } catch {
        rejectP(new Error(`viewer data: the data plane exited ${code} without a response${tail() ? `:\n${tail()}` : ""}`));
        return;
      }
      if (!resp.ok) {
        rejectP(new Error(`viewer data: ${resp.error ?? "the data plane failed"}`));
        return;
      }
      resolveP({ outDir: resp.out ?? outDir, runs: resp.runs ?? [], warnings: resp.warnings ?? [] });
    });
    child.stdin.write(JSON.stringify(req));
    child.stdin.end();
  });
}
