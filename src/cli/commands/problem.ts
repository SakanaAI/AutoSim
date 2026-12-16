// `autosim problem new`: write an application directory from a data file and a draft.
//
// The work is done by the Python data plane (`py/autosim_eval/scaffold.py`, `autosim_eval problem-new`):
// it validates the draft (schema `autosim-problem/1`) against the data, makes the splits under the
// declared rule, writes the application directory and runs the setup checks. This command passes the
// options through and prints the plan, the checks, the warnings with their fix and the next command.

import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, dirname, join, resolve } from "node:path";

import { evalPython as python, pyDir as dataPlaneDir } from "../../util/pythonPlane.js";

interface ProblemNewOptions {
  data: string;
  draft: string;
  out: string;
  dataRoot?: boolean;
  check?: boolean;
  json?: boolean;
}

interface ProblemNewReport {
  status: "planned" | "written" | "written-with-failed-checks" | "refused";
  error?: string;
  examples?: number;
  splits?: Record<string, number>;
  subsets?: Record<string, number>;
  shapes?: Record<string, number[]>;
  /** `sharedFrames`: frames of one trajectory used by windows of two splits. */
  leakage?: { duplicates: Record<string, number>; sharedFrames?: Record<string, number>; warnings: string[] };
  files?: string[];
  check?: {
    datasetId?: string;
    controlValRmse: number | null;
    control?: { name: string; valRmse: number | null };
    metricsCheck: Record<string, { ok: boolean }>;
    ok: boolean;
  };
  draft?: { id: string; protocol?: string; goal?: unknown };
  /** Advisory warnings with their fix (generic field names); the written files are the same either way. */
  warnings?: { message: string; fix: string }[];
  next?: string;
}

/** Run the scaffold and return its report (status `refused` with the reason on a refusal). */
export function problemNew(options: ProblemNewOptions): ProblemNewReport {
  const args = ["-m", "autosim_eval", "problem-new", "--data", resolve(options.data), "--draft", resolve(options.draft),
    "--out", resolve(options.out)];
  if (options.dataRoot) args.push("--data-root");
  if (options.check) args.push("--check");
  const pyDir = dataPlaneDir();
  const out = spawnSync(python(), args, { cwd: pyDir, encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
  const line = (out.stdout ?? "").trim().split("\n").pop() ?? "";
  try {
    return JSON.parse(line) as ProblemNewReport;
  } catch {
    return { status: "refused", error: `scaffold failed: ${(out.stderr ?? "").trim().slice(-800) || "no output"}` };
  }
}

/** The human-readable summary of a report. */
export function describeProblemReport(r: ProblemNewReport): string {
  if (r.status === "refused") return `refused: ${r.error}\n`;
  const predict = r.draft?.protocol === "predict";
  const unit = predict ? "examples" : "windows";
  const lines: string[] = [];
  lines.push(`${r.status}: ${r.examples} ${unit}; splits ${JSON.stringify(r.splits)}` +
    (r.subsets && Object.keys(r.subsets).length ? `; subsets ${JSON.stringify(r.subsets)}` : ""));
  lines.push(`shapes ${JSON.stringify(r.shapes)}`);
  if (r.leakage) {
    lines.push(`identical ${unit} across splits ${JSON.stringify(r.leakage.duplicates)}`);
    if (r.leakage.sharedFrames) lines.push(`frames shared across splits ${JSON.stringify(r.leakage.sharedFrames)}`);
    for (const w of r.leakage.warnings) lines.push(`warning: ${w}`);
  }
  lines.push(`${r.status === "planned" ? "would write" : "wrote"}:`);
  for (const f of r.files ?? []) lines.push(`  ${f}`);
  if (r.check) {
    const failed = Object.entries(r.check.metricsCheck).filter(([, v]) => !v.ok).map(([k]) => k);
    lines.push(`checks: ${r.check.control?.name ?? "control"} val RMSE ${r.check.controlValRmse ?? "n/a"}; ` +
      `metrics checked ${Object.keys(r.check.metricsCheck).length}` +
      (failed.length ? ` (failed: ${failed.join(", ")})` : "") + `; ${r.check.ok ? "ok" : "FAILED"}`);
  }
  for (const w of r.warnings ?? []) lines.push(`warning: ${w.message}`, `  fix: ${w.fix}`);
  if (r.next) lines.push(`next: ${r.next}`);
  return lines.join("\n") + "\n";
}

/** Generate the seed JSON of `appDir` (`py/seed_kb.py` with `AUTOSIM_APP_DIR` set to it). */
export function generateSeed(appDir: string, seedPath: string, simulationLang?: string): void {
  const pyDir = dataPlaneDir();
  const env = { ...process.env, AUTOSIM_APP_DIR: appDir, ...(simulationLang ? { AUTOSIM_INTERNAL_SIM_LANG: simulationLang } : {}) };
  const out = spawnSync(python(), [join(pyDir, "seed_kb.py")], { cwd: pyDir, env, encoding: "utf8", maxBuffer: 256 * 1024 * 1024 });
  if (out.status !== 0 || !out.stdout.trim()) {
    throw new Error(`seed generation for ${appDir} failed: ${(out.stderr ?? "").trim().slice(-800)}`);
  }
  writeFileSync(seedPath, out.stdout);
}

/** The dataset ids that the application directories `appDirs` define (not the built-in `rotation`),
 *  read from the seed they generate. */
export function applicationDatasetIds(appDirs: string[]): string[] {
  const dir = mkdtempSync(join(tmpdir(), "autosim-datasets-"));
  try {
    const seedPath = join(dir, "seed.json");
    generateSeed(appDirs.map((d) => resolve(d)).join(delimiter), seedPath);
    const seed = JSON.parse(readFileSync(seedPath, "utf8")) as { applications?: { datasets?: string[] }[] };
    return (seed.applications ?? []).flatMap((a) => a.datasets ?? []);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

/** Generate the seed of the application directories `appDirs` into the run directory of `kbPath`
 *  (`application-seed.json`) and return its path. */
export function applicationSeed(appDirs: string[], kbPath: string, simulationLang?: string): string {
  const kbDir = dirname(resolve(kbPath));
  mkdirSync(kbDir, { recursive: true });
  const seed = join(kbDir, "application-seed.json");
  generateSeed(appDirs.join(delimiter), seed, simulationLang);
  return seed;
}

export function problemNewCommand(options: ProblemNewOptions): void {
  const report = problemNew(options);
  process.stdout.write(options.json ? JSON.stringify(report) + "\n" : describeProblemReport(report));
  if (report.status === "refused") process.exitCode = 2;
  else if (report.status === "written-with-failed-checks") process.exitCode = 1;
}
