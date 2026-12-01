// `autosim setup`: requirement profiles, Python version rules and the plan. Creating a real
// environment downloads packages, so the install itself is covered by the pack-install smoke
// (.github/scripts/pack-install-smoke.sh), not here.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

import { pyDir, pythonRecordPath } from "../../util/pythonPlane.js";
import { availableExtras, compareMinor, requirementFiles, setup, showEnvironment, versionVerdict, withoutJulia } from "./setup.js";

const dirs: string[] = [];
const tmp = (): string => { const d = realpathSync(mkdtempSync(join(tmpdir(), "setup-"))); dirs.push(d); return d; };
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });

const requirement = (line: string): string => line.split("#", 1)[0]!.trim().split(/[<>=!~ ]/, 1)[0]!.toLowerCase();

describe("autosim setup", () => {
  it("ships a core profile with the numerical and visualization requirements, and the extras apart", () => {
    const core = readFileSync(join(pyDir(), "requirements.txt"), "utf8").split("\n").map(requirement).filter(Boolean);
    expect(core.sort()).toEqual(["h5py", "marimo", "matplotlib", "numpy", "pandas", "pillow", "plotly", "scipy"]);
    expect(availableExtras()).toEqual(expect.arrayContaining(["julia", "media", "solvers", "test", "well"]));
    expect(requirementFiles(["media"])).toEqual([join(pyDir(), "requirements.txt"), join(pyDir(), "requirements-media.txt")]);
    expect(() => requirementFiles(["gpu"])).toThrow(/unknown extra 'gpu'; available: /);
  });

  it("refuses Python older than 3.10 and warns above the newest tested version", () => {
    expect(compareMinor("3.12.1", [3, 12])).toBe(0);
    expect(compareMinor("3.9.18", [3, 10])).toBeLessThan(0);
    expect(versionVerdict("3.9.18").error).toMatch(/older than 3\.10.*uv/);
    expect(versionVerdict("3.12.13")).toEqual({});
    expect(versionVerdict("3.15.2", "uv").warning).toMatch(/newer than 3\.14.*--python 3\.12/);
    expect(versionVerdict("3.15.2", "pip").warning).toMatch(/\/path\/to\/python3\.12/);
  });

  it("plans without writing: environment, base, installer, profiles and record", () => {
    const home = tmp();
    const env: NodeJS.ProcessEnv = { HOME: home, PATH: process.env.PATH };
    const venv = join(home, "env");
    const plan = setup({ venv, installer: "pip", python: process.env.AUTOSIM_EVAL_PYTHON || "python3", extras: "media", dryRun: true }, env);
    expect(plan.status).toBe("planned");
    expect(plan.venv).toBe(venv);
    expect(plan.installer).toBe("pip");
    expect(plan.profiles).toEqual(["core", "media"]);
    expect(plan.record).toBe(pythonRecordPath(env));
    expect(existsSync(venv)).toBe(false);
    expect(existsSync(plan.record)).toBe(false);
  });

  it("refuses a directory that holds other files, and an interpreter that does not run", () => {
    const home = tmp();
    const env: NodeJS.ProcessEnv = { HOME: home, PATH: process.env.PATH };
    const busy = join(home, "busy");
    mkdirSync(busy);
    writeFileSync(join(busy, "notes.txt"), "x");
    const python = process.env.AUTOSIM_EVAL_PYTHON || "python3";
    expect(setup({ venv: busy, installer: "pip", python, dryRun: true }, env)).toMatchObject({
      status: "failed", error: expect.stringMatching(/is not a Python environment/),
    });
    expect(setup({ venv: join(home, "env"), installer: "pip", python: join(home, "no-python"), dryRun: true }, env)).toMatchObject({
      status: "failed", error: expect.stringMatching(/cannot run the base interpreter/),
    });
  });

  it("hides the directories of julia and juliaup from the Julia step", () => {
    const root = tmp();
    for (const [dir, file] of [["a", "julia"], ["b", "juliaup"], ["c", "python3"]] as const) {
      mkdirSync(join(root, dir));
      writeFileSync(join(root, dir, file), "");
    }
    expect(withoutJulia([join(root, "a"), join(root, "b"), join(root, "c"), "/usr/bin"].join(":"))).toBe([join(root, "c"), "/usr/bin"].join(":"));
  });

  it("ships the Julia packages of the julia extra with their registry UUIDs", () => {
    const spec = JSON.parse(readFileSync(join(pyDir(), "julia-packages.json"), "utf8")) as { packages: Record<string, { uuid: string }> };
    expect(Object.keys(spec.packages)).toEqual(["OrdinaryDiffEq", "StaticArrays", "FFTW", "Optim", "LsqFit", "ForwardDiff"]);
    for (const p of Object.values(spec.packages)) expect(p.uuid).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/);
  });

  it("prints the interpreter and the data plane directory as shell assignments", () => {
    const out = showEnvironment({ HOME: tmp(), AUTOSIM_EVAL_PYTHON: "/opt/it's/python" });
    expect(out).toBe(`export AUTOSIM_EVAL_PYTHON='/opt/it'\\''s/python'\nexport AUTOSIM_EVAL_PYDIR='${pyDir()}'\n`);
  });
});
