// Locations of the Python data plane: the package root, the `py/` sources and the interpreter.
//
// AutoSim runs from a source checkout or from an installed npm package (a project's
// `node_modules/autosim` or a global prefix). In both layouts this module is `src/util/` or
// `dist/util/` under the package root, so every location is derived from the module's own path and
// none from the current directory.
//
// The interpreter, first match wins:
//   1. `AUTOSIM_EVAL_PYTHON`, an explicit choice, inherited by every subprocess;
//   2. the interpreter that `autosim setup` recorded in `<config dir>/python.json`, while it exists;
//   3. `<package root>/.venv/bin/python`, a development environment inside a checkout;
//   4. `python3` on `PATH`.

import { existsSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { z } from "zod";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");

/** The package root: the directory that holds `package.json`, `dist/` and `py/`. */
export function packageRoot(): string {
  return ROOT;
}

let info: { name: string; version: string } | undefined;

/** Name and version of the running package, from its `package.json`. */
export function packageInfo(): { name: string; version: string } {
  if (!info) {
    const pkg = JSON.parse(readFileSync(join(ROOT, "package.json"), "utf8")) as { name?: unknown; version?: unknown };
    info = { name: String(pkg.name ?? "autosim"), version: String(pkg.version ?? "0.0.0") };
  }
  return info;
}

/** The data plane sources (`python -m autosim_eval` runs with this directory as its working directory).
 *  `AUTOSIM_EVAL_PYDIR` replaces it, for example to test another copy of the sources. */
export function pyDir(env: NodeJS.ProcessEnv = process.env): string {
  return env.AUTOSIM_EVAL_PYDIR || join(ROOT, "py");
}

function home(env: NodeJS.ProcessEnv): string {
  return env.HOME || homedir();
}

/** User configuration directory of AutoSim: `$XDG_CONFIG_HOME/autosim`, else `~/.config/autosim`. */
export function configDir(env: NodeJS.ProcessEnv = process.env): string {
  return join(env.XDG_CONFIG_HOME || join(home(env), ".config"), "autosim");
}

/** User cache directory of AutoSim: `$XDG_CACHE_HOME/autosim`, else `~/.cache/autosim`. */
function cacheDir(env: NodeJS.ProcessEnv = process.env): string {
  return join(env.XDG_CACHE_HOME || join(home(env), ".cache"), "autosim");
}

/** The environment that `autosim setup` creates when no `--venv` is given. */
export function defaultVenvDir(env: NodeJS.ProcessEnv = process.env): string {
  return join(cacheDir(env), "python");
}

/** What `autosim setup` writes after it created and checked an environment. */
export const PythonRecord = z.object({
  schema: z.literal("autosim-python/1"),
  /** The interpreter of the environment. */
  python: z.string().min(1),
  /** The environment directory. */
  venv: z.string().min(1),
  /** The interpreter the environment was created from, and its version. */
  base: z.string(),
  baseVersion: z.string(),
  /** `uv` or `pip`: the tool that installed the requirements. */
  installer: z.enum(["uv", "pip"]),
  /** Requirement profiles installed: `core` and any extras. */
  profiles: z.array(z.string()),
  /** The AutoSim version whose requirement files were installed. */
  packageVersion: z.string(),
  createdAt: z.string(),
});
export type PythonRecord = z.infer<typeof PythonRecord>;

export function pythonRecordPath(env: NodeJS.ProcessEnv = process.env): string {
  return join(configDir(env), "python.json");
}

/** The record of `autosim setup`, or null when there is none or it does not parse. */
export function readPythonRecord(env: NodeJS.ProcessEnv = process.env): PythonRecord | null {
  const path = pythonRecordPath(env);
  if (!existsSync(path)) return null;
  try {
    const parsed = PythonRecord.safeParse(JSON.parse(readFileSync(path, "utf8")));
    return parsed.success ? parsed.data : null;
  } catch {
    return null;
  }
}

type PythonSource = "AUTOSIM_EVAL_PYTHON" | "setup" | "checkout" | "PATH";

/** The data plane interpreter and the rule that chose it (order in the header of this file). */
export function resolveEvalPython(env: NodeJS.ProcessEnv = process.env): { python: string; source: PythonSource } {
  if (env.AUTOSIM_EVAL_PYTHON) return { python: env.AUTOSIM_EVAL_PYTHON, source: "AUTOSIM_EVAL_PYTHON" };
  const recorded = readPythonRecord(env)?.python;
  if (recorded && existsSync(recorded)) return { python: recorded, source: "setup" };
  const venv = join(ROOT, ".venv", "bin", "python");
  if (existsSync(venv)) return { python: venv, source: "checkout" };
  return { python: "python3", source: "PATH" };
}

export function evalPython(env: NodeJS.ProcessEnv = process.env): string {
  return resolveEvalPython(env).python;
}

/** Whether this module runs from an installed package (under a `node_modules` directory). */
export function isInstalledPackage(root: string = ROOT): boolean {
  return root.split(sep).includes("node_modules");
}

/** Keep the Python bytecode of the data plane out of an installed package: point
 *  `PYTHONPYCACHEPREFIX` at `<cache dir>/pycache` unless it is set. A checkout keeps its
 *  `__pycache__` directories. */
export function exportBytecodeCache(env: NodeJS.ProcessEnv = process.env, root: string = ROOT): void {
  if (isInstalledPackage(root) && !env.PYTHONPYCACHEPREFIX) env.PYTHONPYCACHEPREFIX = join(cacheDir(env), "pycache");
}

/** Export the recorded interpreter as `AUTOSIM_EVAL_PYTHON` when none is set, so every subprocess of a
 *  command (evaluator, agent tools, sandbox plans that bind the interpreter's environment) uses the
 *  same one. A checkout `.venv` and `python3` are left implicit, as before `autosim setup` existed. */
export function exportRecordedPython(env: NodeJS.ProcessEnv = process.env): void {
  if (env.AUTOSIM_EVAL_PYTHON) return;
  const chosen = resolveEvalPython(env);
  if (chosen.source === "setup") env.AUTOSIM_EVAL_PYTHON = chosen.python;
}
