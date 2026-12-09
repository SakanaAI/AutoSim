// The data plane location: package root, `py/`, the interpreter order and the record of `autosim setup`.
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

import {
  configDir, defaultVenvDir, exportBytecodeCache, exportRecordedPython, isInstalledPackage, packageInfo, packageRoot,
  pyDir, pythonRecordPath, readPythonRecord, resolveEvalPython, type PythonRecord,
} from "./pythonPlane.js";

const dirs: string[] = [];
const tmp = (): string => { const d = realpathSync(mkdtempSync(join(tmpdir(), "py-plane-"))); dirs.push(d); return d; };
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });

function recordIn(home: string, python: string): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { HOME: home, PATH: "/usr/bin:/bin" };
  const rec: PythonRecord = {
    schema: "autosim-python/1", python, venv: dirname(dirname(python)), base: "3.12", baseVersion: "3.12.0",
    installer: "uv", profiles: ["core"], packageVersion: "0.1.0", createdAt: "2026-11-26T00:00:00.000Z",
  };
  mkdirSync(configDir(env), { recursive: true });
  writeFileSync(pythonRecordPath(env), JSON.stringify(rec));
  return env;
}

describe("python plane", () => {
  it("finds the package root and py/ from the module path, independent of the current directory", () => {
    const pkg = JSON.parse(readFileSync(join(packageRoot(), "package.json"), "utf8"));
    expect(packageInfo()).toEqual({ name: pkg.name, version: pkg.version });
    expect(pyDir({})).toBe(join(packageRoot(), "py"));
    expect(pyDir({ AUTOSIM_EVAL_PYDIR: "/elsewhere/py" })).toBe("/elsewhere/py");
  });

  it("puts configuration and the default environment under the XDG directories, else under HOME", () => {
    expect(configDir({ HOME: "/h" })).toBe("/h/.config/autosim");
    expect(defaultVenvDir({ HOME: "/h" })).toBe("/h/.cache/autosim/python");
    expect(configDir({ HOME: "/h", XDG_CONFIG_HOME: "/c" })).toBe("/c/autosim");
    expect(defaultVenvDir({ HOME: "/h", XDG_CACHE_HOME: "/k" })).toBe("/k/autosim/python");
  });

  it("chooses AUTOSIM_EVAL_PYTHON, then the recorded interpreter while it exists, then python3", () => {
    const home = tmp();
    const python = join(home, "venv", "bin", "python");
    mkdirSync(dirname(python), { recursive: true });
    writeFileSync(python, "");
    const env = recordIn(home, python);
    expect(readPythonRecord(env)?.python).toBe(python);
    expect(resolveEvalPython({ ...env, AUTOSIM_EVAL_PYTHON: "/explicit/python" })).toEqual({ python: "/explicit/python", source: "AUTOSIM_EVAL_PYTHON" });
    expect(resolveEvalPython(env)).toEqual({ python, source: "setup" });
    rmSync(python);
    const fallback = resolveEvalPython(env);
    expect(fallback.source === "checkout" || fallback.source === "PATH").toBe(true);
  });

  it("ignores a record that does not parse", () => {
    const home = tmp();
    const env: NodeJS.ProcessEnv = { HOME: home };
    mkdirSync(configDir(env), { recursive: true });
    writeFileSync(pythonRecordPath(env), "{\"schema\": \"other\"}");
    expect(readPythonRecord(env)).toBeNull();
  });

  it("exports only a recorded interpreter, and never over an explicit one", () => {
    const home = tmp();
    const python = join(home, "venv", "bin", "python");
    mkdirSync(dirname(python), { recursive: true });
    writeFileSync(python, "");
    const env = recordIn(home, python);
    exportRecordedPython(env);
    expect(env.AUTOSIM_EVAL_PYTHON).toBe(python);
    const explicit = { ...recordIn(home, python), AUTOSIM_EVAL_PYTHON: "/explicit/python" };
    exportRecordedPython(explicit);
    expect(explicit.AUTOSIM_EVAL_PYTHON).toBe("/explicit/python");
    const none: NodeJS.ProcessEnv = { HOME: tmp() };
    exportRecordedPython(none);
    expect(none.AUTOSIM_EVAL_PYTHON).toBeUndefined();
  });

  it("keeps the bytecode of an installed package in the user cache, and leaves a checkout alone", () => {
    const installed = "/p/lib/node_modules/autosim";
    expect(isInstalledPackage(installed)).toBe(true);
    expect(isInstalledPackage("/home/u/autosim")).toBe(false);
    const env: NodeJS.ProcessEnv = { HOME: "/h" };
    exportBytecodeCache(env, installed);
    expect(env.PYTHONPYCACHEPREFIX).toBe("/h/.cache/autosim/pycache");
    const own: NodeJS.ProcessEnv = { HOME: "/h", PYTHONPYCACHEPREFIX: "/mine" };
    exportBytecodeCache(own, installed);
    expect(own.PYTHONPYCACHEPREFIX).toBe("/mine");
    const checkout: NodeJS.ProcessEnv = { HOME: "/h" };
    exportBytecodeCache(checkout, "/home/u/autosim");
    expect(checkout.PYTHONPYCACHEPREFIX).toBeUndefined();
  });
});
