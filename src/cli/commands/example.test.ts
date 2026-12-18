// `autosim example copy`: the example applications, outside the package, with their .gitignore.
import { existsSync, mkdtempSync, readFileSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

import { packageRoot } from "../../util/pythonPlane.js";
import { EXAMPLE_GITIGNORE, EXAMPLES, exampleCopy, exampleNext } from "./example.js";

const dirs: string[] = [];
const tmp = (): string => { const d = realpathSync(mkdtempSync(join(tmpdir(), "example-"))); dirs.push(d); return d; };
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });

describe("autosim example copy", () => {
  it("copies the template with a .gitignore and refuses an existing directory or a place inside the package", () => {
    const target = join(tmp(), "my-application");
    expect(exampleCopy(target)).toBe(target);
    for (const f of ["autosim/__init__.py", "autosim/access/damped_wave.py", "autosim/tools/stage_damped_wave.py", "README.md"]) {
      expect(existsSync(join(target, f))).toBe(true);
    }
    expect(readFileSync(join(target, ".gitignore"), "utf8")).toBe(EXAMPLE_GITIGNORE);
    expect(existsSync(join(target, "agents"))).toBe(false);
    expect(existsSync(join(target, "autosim", "data"))).toBe(false);
    expect(() => exampleCopy(target)).toThrow(/exists; choose a new directory/);
    expect(() => exampleCopy(join(packageRoot(), "examples", "damped-wave", "x"))).toThrow(/outside the package/);
  });

  it("copies the plankton example without data; its printed commands never name the hidden model", () => {
    const target = join(tmp(), "plankton");
    expect(exampleCopy(target, "plankton-patches")).toBe(target);
    for (const f of [
      "README.md", "autosim/__init__.py", "autosim/access/plankton_patches.py", "autosim/descriptions/plankton_patches.md",
      "autosim/tools/stage_plankton.py", "autosim/tools/reference_plankton.py", "autosim/tests/test_contract.py",
    ]) {
      expect(existsSync(join(target, f))).toBe(true);
    }
    expect(existsSync(join(target, "autosim", "data"))).toBe(false);
    expect(readFileSync(join(target, ".gitignore"), "utf8")).toBe(EXAMPLES["plankton-patches"]!.gitignore);
    expect(EXAMPLES["plankton-patches"]!.gitignore).toMatch(/^autosim\/data\/$/m);
    expect(existsSync(join(target, "agents"))).toBe(false);
    // The printed commands stage and run this example's dataset and never name its hidden model.
    const next = exampleNext("plankton-patches", false).join("\n");
    expect(next).toMatch(/stage_plankton\.py/);
    expect(next).not.toMatch(/damped_wave|stage_damped_wave|reference_plankton/);
  });

  it("copies the turbulent radiative layer example with its reference licence and refuses an unknown name", () => {
    const target = join(tmp(), "trl2d");
    expect(exampleCopy(target, "turbulent-radiative-layer-2d")).toBe(target);
    for (const f of [
      "README.md", "autosim/__init__.py", "autosim/descriptions/turbulent_radiative_layer_2D.md",
      "autosim/rubrics/turbulent_radiative_layer_2D.json", "autosim/references/manifest.json",
      "autosim/references/athena_kh_cpp.txt", "autosim/references/LICENSE.athena", "autosim/tools/persistence.py",
      "autosim/tests/test_contract.py",
    ]) {
      expect(existsSync(join(target, f))).toBe(true);
    }
    expect(readFileSync(join(target, ".gitignore"), "utf8")).toBe(EXAMPLES["turbulent-radiative-layer-2d"]!.gitignore);
    expect(existsSync(join(target, "agents"))).toBe(false);
    // Every command printed after the copy names this example's dataset or its setup.
    expect(exampleNext("turbulent-radiative-layer-2d", false).join("\n")).not.toMatch(/damped_wave|stage_damped_wave/);
    expect(() => exampleCopy(join(tmp(), "x"), "no-such-example")).toThrow(/unknown example 'no-such-example'; available: damped-wave, driven-oscillator, plankton-patches, turbulent-radiative-layer-2d/);
  });

  it("copies the driven-oscillator predict starter without data and stages when requested", () => {
    const target = join(tmp(), "oscillator");
    expect(exampleCopy(target, "driven-oscillator")).toBe(target);
    for (const f of [
      "README.md", "autosim/__init__.py", "autosim/access/driven_oscillator.py",
      "autosim/descriptions/driven_oscillator.md", "autosim/tools/stage_driven_oscillator.py",
      "autosim/tools/reference_driven_oscillator.py", "autosim/tests/test_contract.py",
    ]) {
      expect(existsSync(join(target, f))).toBe(true);
    }
    expect(existsSync(join(target, "autosim", "data"))).toBe(false);
    expect(readFileSync(join(target, ".gitignore"), "utf8")).toBe(EXAMPLES["driven-oscillator"]!.gitignore);
    const next = exampleNext("driven-oscillator", false).join("\n");
    expect(next).toMatch(/stage_driven_oscillator\.py autosim\/data/);
    expect(next).toContain("reference_driven_oscillator.py");
    if (process.env.AUTOSIM_EVAL_PYTHON) {
      const stagedTarget = join(tmp(), "oscillator-staged");
      expect(exampleCopy(stagedTarget, "driven-oscillator", { stage: true })).toBe(stagedTarget);
      expect(existsSync(join(stagedTarget, "autosim", "data", "driven_oscillator", "examples.npz"))).toBe(true);
    }
  });

  it.skipIf(!process.env.AUTOSIM_EVAL_PYTHON)("stages the data of the copy with --stage, and the printed commands then skip the staging lines", () => {
    const target = join(tmp(), "staged");
    expect(exampleCopy(target, "damped-wave", { stage: true })).toBe(target);
    for (const f of ["val.hdf5", "test.hdf5", "train.hdf5"]) expect(existsSync(join(target, "autosim", "data", "damped_wave", "data", "valid", f))).toBe(true);
    const staged = exampleNext("damped-wave", true).join("\n");
    const manual = exampleNext("damped-wave", false).join("\n");
    expect(staged).not.toMatch(/stage_damped_wave|setup --show/);
    expect(manual).toMatch(/setup --show[\s\S]*stage_damped_wave\.py autosim\/data/);
  });

  it("refuses --stage before copying anything: an example without a staging script, or no recorded Python", () => {
    const target = join(tmp(), "none");
    expect(() => exampleCopy(target, "turbulent-radiative-layer-2d", { stage: true })).toThrow(/has no staging script: its data is a download/);
    expect(existsSync(target)).toBe(false);
    const noPython = { HOME: tmp(), PATH: "" };
    if (!existsSync(join(packageRoot(), ".venv", "bin", "python"))) {
      expect(() => exampleCopy(target, "damped-wave", { stage: true, env: noPython })).toThrow(/run `autosim setup` first/);
      expect(existsSync(target)).toBe(false);
    }
  });

  it("keeps the copy and prints the manual commands when staging fails", () => {
    const target = join(tmp(), "broken");
    expect(() => exampleCopy(target, "damped-wave", { stage: true, env: { AUTOSIM_EVAL_PYTHON: join(tmp(), "missing-python"), PATH: "" } }))
      .toThrow(/staging the data failed .*the copy is kept at .*to finish by hand:[\s\S]*stage_damped_wave\.py/);
    expect(existsSync(join(target, "autosim", "__init__.py"))).toBe(true);
  });

  it("shows the same commands in the README, the example READMEs and the quickstart skill as it prints", () => {
    const read = (...p: string[]): string => readFileSync(join(packageRoot(), ...p), "utf8");
    const docs: Record<string, string[]> = {
      "damped-wave": [read("README.md"), read("examples", "damped-wave", "README.md"), read("skills", "autosim-quickstart", "SKILL.md")],
      "driven-oscillator": [read("examples", "driven-oscillator", "README.md"), read("skills", "autosim-quickstart", "SKILL.md")],
      "plankton-patches": [read("examples", "plankton-patches", "README.md"), read("skills", "autosim-quickstart", "SKILL.md")],
    };
    for (const [name, texts] of Object.entries(docs)) {
      for (const text of texts) {
        for (const line of EXAMPLES[name]!.next) expect(text, `${name}: ${line}`).toContain(line);
        expect(text).toContain("--stage");
        expect(text).not.toMatch(/stage_(damped_wave|driven_oscillator|plankton)\.py autosim\/data/);
      }
    }
  });
});
