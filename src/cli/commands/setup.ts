// `autosim setup`: create the Python environment of the data plane and record its interpreter.
//
// The Python sources of AutoSim ship inside the npm package (`py/`) and are never installed with pip.
// This command creates a virtual environment (with `uv` when it is on PATH, else `python -m venv` and
// pip), installs the numerical requirements of `py/requirements.txt` and of the requested extras
// (`py/requirements-<extra>.txt`), checks that the data plane imports with it, and records the
// interpreter in `<config dir>/python.json` (`src/util/pythonPlane.ts`), where every later command
// finds it. An explicit `AUTOSIM_EVAL_PYTHON` still takes precedence over the record.
//
// The `julia` extra also prepares Julia candidates: it adds the packages of `py/julia-packages.json`
// to the juliapkg project of the environment (`<venv>/julia_env`, the project the evaluator's
// juliacall activates), lets juliapkg install them into the Julia depot (`JULIA_DEPOT_PATH`, default
// `~/.julia`), and loads each package once so that it is precompiled before the first run. The step
// hides `julia` and `juliaup` from PATH, so juliapkg installs its own Julia into the environment,
// where every later start finds it first: a system Julia can lack libraries that the packages'
// binary dependencies load (Homebrew's Julia 1.12 fails to precompile LibSSH2_jll with a fresh
// depot). `PYTHON_JULIAPKG_EXE` still selects a Julia of the user's choice.

import { spawnSync } from "node:child_process";
import { existsSync, lstatSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { delimiter, dirname, join, resolve } from "node:path";

import {
  defaultVenvDir, packageInfo, pyDir, pythonRecordPath, resolveEvalPython, type PythonRecord,
} from "../../util/pythonPlane.js";

/** Python versions with binary wheels of every core requirement. Newer versions are accepted with a
 *  warning, since a missing wheel makes pip or uv compile a package from source (h5py, for example,
 *  then needs the HDF5 library). */
const PYTHON_MIN: [number, number] = [3, 10];
const PYTHON_TESTED_MAX: [number, number] = [3, 14];
/** The version `uv` creates when no `--python` is given (uv downloads it when it is not installed). */
const UV_DEFAULT_PYTHON = "3.12";
/** Interpreter names tried on PATH, in order, when neither uv nor `--python` chooses one. */
const PATH_CANDIDATES = ["python3.12", "python3.13", "python3.11", "python3.14", "python3.10", "python3"];

/** Modules that must import for the data plane to run: the evaluator, seed generation, the scaffold
 *  of `autosim problem new`, the residual card, and the Marimo analysis interface. Run with `py/` as
 *  the working directory. */
export const DATA_PLANE_IMPORTS = [
  "numpy", "scipy", "h5py", "matplotlib", "PIL", "marimo", "pandas", "plotly",
  "dataset_registry", "seed_kb", "autosim_eval.runner", "autosim_eval.scaffold", "autosim_render.candidate_panel",
  "autosim_viz",
];

interface SetupOptions {
  /** Environment directory; default `defaultVenvDir()` (the user cache directory). */
  venv?: string;
  /** Base interpreter or, with uv, a version request such as `3.12`. */
  python?: string;
  /** Comma-separated extras: names of `py/requirements-<extra>.txt`. */
  extras?: string;
  /** Installer; default uv when on PATH, else pip. */
  installer?: string;
  /** Remove an existing environment at the location and create it again. */
  force?: boolean;
  /** Print the plan and write nothing. */
  dryRun?: boolean;
  /** Print `AUTOSIM_EVAL_PYTHON=...` and `AUTOSIM_EVAL_PYDIR=...` for a shell, and change nothing. */
  show?: boolean;
  json?: boolean;
}

/** The Julia step of the `julia` extra, run by the environment's interpreter in `py/`. */
const JULIA_STEP = String.raw`
import json, sys
spec = json.load(open("julia-packages.json"))["packages"]
import juliapkg
for name, p in spec.items():
    juliapkg.add(name, p["uuid"], **({"version": p["version"]} if p.get("version") else {}))
juliapkg.resolve()
from juliacall import Main as jl
for name in spec:
    sys.stderr.write("[setup] julia: using %s\n" % name); sys.stderr.flush()
    jl.seval("using " + name)
print(json.dumps({"executable": juliapkg.executable(), "project": juliapkg.project(),
                  "version": str(jl.seval("string(VERSION)")), "packages": list(spec)}))
`;

interface JuliaReport {
  executable: string;
  version: string;
  project: string;
  packages: string[];
  seconds: number;
}

interface SetupReport {
  status: "created" | "updated" | "planned" | "failed";
  venv: string;
  python: string;
  base: string;
  baseVersion?: string;
  installer: "uv" | "pip";
  profiles: string[];
  requirementFiles: string[];
  record: string;
  seconds?: number;
  sizeMegabytes?: number;
  /** The Julia step of the `julia` extra. */
  julia?: JuliaReport;
  warnings: string[];
  error?: string;
}

/** Every extra the package ships: `py/requirements-<name>.txt`. */
export function availableExtras(dir: string = pyDir()): string[] {
  return readdirSync(dir)
    .map((f) => /^requirements-([a-z0-9_-]+)\.txt$/.exec(f)?.[1])
    .filter((x): x is string => Boolean(x))
    .sort();
}

/** The requirement files of the core profile and the named extras; refuses an unknown extra. */
export function requirementFiles(extras: string[], dir: string = pyDir()): string[] {
  const known = availableExtras(dir);
  const unknown = extras.filter((x) => !known.includes(x));
  if (unknown.length) {
    throw new Error(`unknown extra ${unknown.map((x) => `'${x}'`).join(", ")}; available: ${known.join(", ") || "none"}`);
  }
  return [join(dir, "requirements.txt"), ...extras.map((x) => join(dir, `requirements-${x}.txt`))];
}

/** PATH without the directories that hold a `julia` or `juliaup` executable. */
export function withoutJulia(path: string | undefined): string {
  return (path ?? "").split(delimiter)
    .filter((d) => !d || !["julia", "juliaup"].some((c) => { try { return statSync(join(d, c)).isFile(); } catch { return false; } }))
    .join(delimiter);
}

function onPath(command: string, env: NodeJS.ProcessEnv = process.env): string | null {
  for (const d of (env.PATH ?? "").split(delimiter)) {
    if (!d) continue;
    const p = join(d, command);
    try {
      if (statSync(p).isFile()) return p;
    } catch { /* not in this directory */ }
  }
  return null;
}

/** `major.minor.micro` of an interpreter, or null when it does not run. */
function pythonVersion(python: string): string | null {
  const r = spawnSync(python, ["-c", "import sys; print('%d.%d.%d' % sys.version_info[:3])"], { encoding: "utf8", timeout: 30_000 });
  return r.status === 0 ? r.stdout.trim() : null;
}

/** Compare a `major.minor[.micro]` version with `[major, minor]`: negative, zero or positive. */
export function compareMinor(version: string, ref: [number, number]): number {
  const [maj = 0, min = 0] = version.split(".").map((x) => Number.parseInt(x, 10));
  return maj !== ref[0] ? maj - ref[0] : min - ref[1];
}

/** Warnings for a base version, or an error when it is below the minimum. */
export function versionVerdict(version: string, installer: "uv" | "pip" = "uv"): { error?: string; warning?: string } {
  if (compareMinor(version, PYTHON_MIN) < 0) {
    return {
      error: `Python ${version} is older than ${PYTHON_MIN.join(".")}, the oldest version AutoSim supports` +
        " (install Python 3.10+ or install uv from https://docs.astral.sh/uv/ which downloads Python 3.12 automatically)",
    };
  }
  if (compareMinor(version, PYTHON_TESTED_MAX) > 0) {
    const hint = installer === "uv"
      ? "pass --python 3.12"
      : "pass --python /path/to/python3.12 or install uv";
    return { warning: `Python ${version} is newer than ${PYTHON_TESTED_MAX.join(".")}; a requirement without a binary wheel for it is compiled from source and may fail (${hint})` };
  }
  return {};
}

/** The base interpreter for pip: `--python`, else the first supported interpreter on PATH. */
function pipBase(requested: string | undefined, env: NodeJS.ProcessEnv): string | null {
  if (requested) return requested;
  for (const name of PATH_CANDIDATES) {
    const p = onPath(name, env);
    const v = p ? pythonVersion(p) : null;
    if (p && v && compareMinor(v, PYTHON_MIN) >= 0 && compareMinor(v, PYTHON_TESTED_MAX) <= 0) return p;
  }
  return onPath("python3", env);
}

function directorySizeBytes(dir: string): number {
  let total = 0;
  const stack = [dir];
  while (stack.length) {
    const d = stack.pop()!;
    let entries: string[];
    try { entries = readdirSync(d); } catch { continue; }
    for (const e of entries) {
      const p = join(d, e);
      let s;
      try { s = lstatSync(p); } catch { continue; }
      if (s.isDirectory()) stack.push(p);
      else if (s.isFile()) total += s.size;
    }
  }
  return total;
}

function run(command: string, args: string[], quiet: boolean): { ok: boolean; detail: string } {
  // Installer output goes to stderr so that `--json` keeps stdout to the report.
  const r = spawnSync(command, args, { stdio: ["ignore", quiet ? "pipe" : 2, quiet ? "pipe" : 2], encoding: "utf8" });
  const detail = r.error ? r.error.message : quiet ? `${r.stdout ?? ""}${r.stderr ?? ""}`.trim().slice(-1500) : "";
  return { ok: r.status === 0, detail: detail || `${command} exited with ${r.status ?? r.signal}` };
}

/** Run `autosim setup` and return its report. */
export function setup(o: SetupOptions, env: NodeJS.ProcessEnv = process.env): SetupReport {
  const venv = resolve(o.venv ?? defaultVenvDir(env));
  const python = join(venv, "bin", "python");
  const extras = (o.extras ?? "").split(",").map((x) => x.trim()).filter(Boolean);
  const uv = onPath("uv", env);
  if (o.installer && o.installer !== "uv" && o.installer !== "pip") throw new Error(`--installer must be uv or pip, got '${o.installer}'`);
  if (o.installer === "uv" && !uv) throw new Error("--installer uv: uv is not on PATH");
  const installer: "uv" | "pip" = o.installer === "pip" || !uv ? "pip" : "uv";
  const files = requirementFiles(extras);
  const record = pythonRecordPath(env);
  const report: SetupReport = {
    status: "planned", venv, python, base: "", installer, profiles: ["core", ...extras], requirementFiles: files,
    record, warnings: [],
  };
  const fail = (error: string): SetupReport => ({ ...report, status: "failed", error });

  // The base interpreter. uv takes a path or a version request and downloads a missing version.
  let base: string | null;
  if (installer === "uv") {
    base = o.python ?? UV_DEFAULT_PYTHON;
  } else {
    base = pipBase(o.python, env);
    if (!base) return fail("no python3 on PATH; install Python 3.10 or newer, or install uv (https://docs.astral.sh/uv/)");
  }
  report.base = base;
  const isVersionRequest = installer === "uv" && /^\d+(\.\d+){0,2}$/.test(base);
  if (!isVersionRequest) {
    const v = pythonVersion(base);
    if (!v) return fail(`cannot run the base interpreter '${base}'`);
    report.baseVersion = v;
    const verdict = versionVerdict(v, installer);
    if (verdict.error) return fail(verdict.error);
    if (verdict.warning) report.warnings.push(verdict.warning);
  }

  const exists = existsSync(venv);
  const isVenv = existsSync(join(venv, "pyvenv.cfg"));
  if (exists && !isVenv && readdirSync(venv).length > 0) {
    return fail(`${venv} exists and is not a Python environment; choose another --venv`);
  }
  if (o.dryRun) return report;

  const started = Date.now();
  const quiet = Boolean(o.json);
  const usablePip = installer === "uv"
    || (existsSync(python) && spawnSync(python, ["-m", "pip", "--version"], { stdio: "ignore" }).status === 0);
  if (exists && (o.force || !existsSync(python) || !usablePip)) rmSync(venv, { recursive: true, force: true });
  const reuse = existsSync(python);
  if (!reuse) {
    mkdirSync(dirname(venv), { recursive: true });
    const made = installer === "uv"
      ? run(uv!, ["venv", "--quiet", "--python", base, venv], quiet)
      : run(base, ["-m", "venv", venv], quiet);
    if (!made.ok) {
      if (existsSync(venv)) rmSync(venv, { recursive: true, force: true });
      return fail(`creating the environment failed: ${made.detail}`);
    }
  }
  const reqArgs = files.flatMap((f) => ["-r", f]);
  const installed = installer === "uv"
    ? run(uv!, ["pip", "install", ...(quiet ? ["--quiet"] : []), "--python", python, ...reqArgs], quiet)
    : run(python, ["-m", "pip", "install", "--disable-pip-version-check", ...(quiet ? ["--quiet"] : []), ...reqArgs], quiet);
  if (!installed.ok) return fail(`installing the requirements failed: ${installed.detail}`);

  const check = spawnSync(python, ["-c", `import ${DATA_PLANE_IMPORTS.join(", ")}`], { cwd: pyDir(env), encoding: "utf8", timeout: 300_000 });
  if (check.status !== 0) return fail(`the data plane does not import with ${python}: ${(check.stderr ?? "").trim().slice(-800)}`);
  report.baseVersion = pythonVersion(python) ?? report.baseVersion;

  if (extras.includes("julia")) {
    const juliaStarted = Date.now();
    const step = spawnSync(python, ["-c", JULIA_STEP], {
      cwd: pyDir(env),
      env: { ...env, PATH: withoutJulia(env.PATH), PYTHON_JULIACALL_HANDLE_SIGNALS: env.PYTHON_JULIACALL_HANDLE_SIGNALS ?? "yes" },
      encoding: "utf8", stdio: ["ignore", "pipe", quiet ? "pipe" : 2], maxBuffer: 64 * 1024 * 1024,
    });
    const line = (step.stdout ?? "").trim().split("\n").pop() ?? "";
    let julia: Omit<JuliaReport, "seconds"> | null = null;
    try { julia = step.status === 0 ? JSON.parse(line) as Omit<JuliaReport, "seconds"> : null; } catch { julia = null; }
    if (!julia) {
      const why = step.error ? step.error.message : `${(step.stderr ?? "").trim().slice(-1200)}${line ? `\n${line}` : ""}` || `exit ${step.status}`;
      return fail(`the Julia step of the julia extra failed: ${why}`);
    }
    report.julia = { ...julia, seconds: Math.round((Date.now() - juliaStarted) / 100) / 10 };
    if (process.platform !== "linux") {
      report.warnings.push(`Julia candidates run only under bubblewrap (Linux); on ${process.platform} the evaluator refuses them`);
    }
  }

  let profiles = report.profiles;
  if (reuse && existsSync(record)) {
    try {
      const prev = JSON.parse(readFileSync(record, "utf8")) as Partial<PythonRecord>;
      if (prev.venv && resolve(prev.venv) === venv && Array.isArray(prev.profiles)) {
        profiles = [...new Set([...prev.profiles, ...report.profiles])];
      }
    } catch { /* ignore unreadable prior record */ }
  }
  report.profiles = profiles;
  const rec: PythonRecord = {
    schema: "autosim-python/1", python, venv, base, baseVersion: report.baseVersion ?? "", installer,
    profiles, packageVersion: packageInfo().version, createdAt: new Date().toISOString(),
  };
  mkdirSync(dirname(record), { recursive: true });
  writeFileSync(record, JSON.stringify(rec, null, 2) + "\n");
  if (env.AUTOSIM_EVAL_PYTHON && resolve(env.AUTOSIM_EVAL_PYTHON) !== python) {
    report.warnings.push(`AUTOSIM_EVAL_PYTHON is set (${env.AUTOSIM_EVAL_PYTHON}) and takes precedence over this environment; unset it to use the recorded one`);
  }
  return {
    ...report, status: reuse ? "updated" : "created",
    seconds: Math.round((Date.now() - started) / 100) / 10,
    sizeMegabytes: Math.round(directorySizeBytes(venv) / 1e6),
  };
}

function describeSetupReport(r: SetupReport): string {
  const lines: string[] = [];
  if (r.status === "failed") lines.push(`setup failed: ${r.error}`);
  else if (r.status === "planned") lines.push("plan (nothing written):");
  else lines.push(`${r.status} the Python environment of AutoSim in ${r.seconds} s (${r.sizeMegabytes} MB)`);
  lines.push(`  environment  ${r.venv}`);
  lines.push(`  base         ${r.base}${r.baseVersion ? ` (Python ${r.baseVersion})` : ""}`);
  lines.push(`  installer    ${r.installer}`);
  lines.push(`  profiles     ${r.profiles.join(", ")}`);
  if (r.julia) {
    lines.push(`  julia        Julia ${r.julia.version} (${r.julia.executable}), project ${r.julia.project}, ${r.julia.seconds} s`);
    lines.push(`  packages     ${r.julia.packages.join(", ")}`);
  }
  if (r.status !== "failed") lines.push(`  record       ${r.record}`);
  for (const w of r.warnings) lines.push(`warning: ${w}`);
  if (r.status === "created" || r.status === "updated") lines.push("next: autosim doctor");
  return lines.join("\n") + "\n";
}

/** The interpreter and the data plane directory as shell assignments (`eval "$(autosim setup --show)"`),
 *  for scripts of an application that run the data plane themselves (staging, contract tests). */
export function showEnvironment(env: NodeJS.ProcessEnv = process.env): string {
  const q = (v: string): string => `'${v.replace(/'/g, "'\\''")}'`;
  const { python } = resolveEvalPython(env);
  return `export AUTOSIM_EVAL_PYTHON=${q(python)}\nexport AUTOSIM_EVAL_PYDIR=${q(pyDir(env))}\n`;
}

export function setupCommand(o: SetupOptions): void {
  if (o.show) {
    if (resolveEvalPython().source === "PATH") process.stderr.write("warning: no environment is recorded; run autosim setup\n");
    process.stdout.write(showEnvironment());
    return;
  }
  const report = setup(o);
  process.stdout.write(o.json ? JSON.stringify(report, null, 2) + "\n" : describeSetupReport(report));
  if (report.status === "failed") process.exitCode = 1;
}
