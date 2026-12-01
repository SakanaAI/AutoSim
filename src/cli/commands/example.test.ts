// `autosim example copy`: the example applications, outside the package, with their .gitignore.
import { existsSync, mkdtempSync, readFileSync, realpathSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

import { packageRoot } from "../../util/pythonPlane.js";
import { EXAMPLE_GITIGNORE, EXAMPLES, exampleCopy } from "./example.js";

const dirs: string[] = [];
const tmp = (): string => { const d = realpathSync(mkdtempSync(join(tmpdir(), "example-"))); dirs.push(d); return d; };
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });

describe("autosim example copy", () => {
  it("copies the template with a .gitignore and refuses an existing directory or a place inside the package", () => {
    const target = join(tmp(), "my-application");
    expect(exampleCopy(target)).toBe(target);
    for (const f of ["autosim/__init__.py", "autosim/access/app_template_toy.py", "autosim/tools/stage_toy.py", "README.md"]) {
      expect(existsSync(join(target, f))).toBe(true);
    }
    expect(readFileSync(join(target, ".gitignore"), "utf8")).toBe(EXAMPLE_GITIGNORE);
    expect(statSync(join(target, "agents", "persistence-agent.cjs")).mode & 0o111).not.toBe(0);
    expect(existsSync(join(target, "autosim", "data"))).toBe(false);
    expect(() => exampleCopy(target)).toThrow(/exists; choose a new directory/);
    expect(() => exampleCopy(join(packageRoot(), "examples", "application-template", "x"))).toThrow(/outside the package/);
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
    expect(statSync(join(target, "agents", "persistence-agent.cjs")).mode & 0o111).not.toBe(0);
    // The printed commands stage and run this example's dataset and never name its hidden model.
    const next = EXAMPLES["plankton-patches"]!.next.join("\n");
    expect(next).toMatch(/stage_plankton\.py/);
    expect(next).not.toMatch(/app_template_toy|stage_toy|reference_plankton/);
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
    expect(statSync(join(target, "agents", "persistence-agent.cjs")).mode & 0o111).not.toBe(0);
    // Every command printed after the copy names this example's dataset or its setup.
    expect(EXAMPLES["turbulent-radiative-layer-2d"]!.next.join("\n")).not.toMatch(/app_template_toy|stage_toy/);
    expect(() => exampleCopy(join(tmp(), "x"), "no-such-example")).toThrow(/unknown example 'no-such-example'; available: application-template, plankton-patches, turbulent-radiative-layer-2d/);
  });
});
