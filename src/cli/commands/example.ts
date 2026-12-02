// `autosim example copy <dir>`: copy an example application of the package (`examples/<name>/`) into a
// new directory, ready for `git init`, without the need to know where npm installed the package. npm
// leaves `.gitignore` files out of a package, so the copy writes the example's `.gitignore` itself. The
// copy also holds the scripted agent of `examples/agents/` in `agents/`, for a run without a coding
// agent.

import { cpSync, existsSync, writeFileSync } from "node:fs";
import { join, relative, resolve, sep } from "node:path";

import { packageRoot } from "../../util/pythonPlane.js";

export const EXAMPLE_GITIGNORE =
  "# Staged data (tools/stage_damped_wave.py): hidden from agents and candidates, not part of the repository.\nautosim/data/\n";

interface Example {
  /** The `.gitignore` the copy receives. */
  gitignore: string;
  /** The commands printed after the copy, run from the copy's directory. */
  next: string[];
}

/** The example applications of the package, by directory name under `examples/`. */
export const EXAMPLES: Record<string, Example> = {
  // A damped travelling wave that `autosim setup` alone runs: the install check and the skeleton to edit.
  "damped-wave": {
    gitignore: EXAMPLE_GITIGNORE,
    next: [
      'eval "$(autosim setup --show)"',
      '"$AUTOSIM_EVAL_PYTHON" autosim/tools/stage_damped_wave.py autosim/data',
      "autosim doctor --app autosim",
      "autosim evaluate --app autosim --datasets damped_wave --program autosim/tools/reference_damped_wave.py",
      "autosim run --app autosim --datasets damped_wave --agent ./agents/persistence-agent.cjs --iterations 2 --kb ../runs/check/kb.sqlite",
    ],
  },
  // A synthetic two-field dataset generated at staging time (no data in the package), whose
  // generating model stays in `tools/`: the demonstration of a search that improves over iterations.
  "plankton-patches": {
    gitignore: "# Staged data (tools/stage_plankton.py): hidden from agents and candidates, not part of the repository.\nautosim/data/\n",
    next: [
      'eval "$(autosim setup --show)"',
      '"$AUTOSIM_EVAL_PYTHON" autosim/tools/stage_plankton.py autosim/data',
      "autosim doctor --app autosim",
      "autosim run --app autosim --datasets plankton_patches --agent ./agents/persistence-agent.cjs --iterations 2 --kb ../runs/check/kb.sqlite",
      "autosim run --app autosim --datasets plankton_patches --iterations 5 --kb ../runs/plankton-1/kb.sqlite",
    ],
  },
  // A dataset of the AutoSim paper, read with The Well's loader from a downloaded copy outside the
  // repository (the `valid` split, 0.7 GB, is the only split AutoSim reads).
  "turbulent-radiative-layer-2d": {
    gitignore: "__pycache__/\n",
    next: [
      "autosim setup --extras well",
      'eval "$(autosim setup --show)"',
      'mkdir -p ../the_well && export TRL2D_DATA_ROOT="$(cd ../the_well && pwd)/datasets"',
      '"$AUTOSIM_EVAL_PYTHON" -m the_well.utils.download --base-path ../the_well --dataset turbulent_radiative_layer_2D --split valid',
      "autosim doctor --app autosim",
      "autosim evaluate --app autosim --datasets turbulent_radiative_layer_2D --program autosim/tools/persistence.py",
      "autosim run --app autosim --datasets turbulent_radiative_layer_2D --agent ./agents/persistence-agent.cjs --iterations 2 --kb ../runs/check/kb.sqlite",
      "autosim run --app autosim --datasets turbulent_radiative_layer_2D --iterations 10 --kb ../runs/trl2d-1/kb.sqlite",
    ],
  },
};

export const DEFAULT_EXAMPLE = "damped-wave";

function exampleOf(name: string): Example {
  const example = EXAMPLES[name];
  if (!example) throw new Error(`unknown example '${name}'; available: ${Object.keys(EXAMPLES).join(", ")}`);
  return example;
}

/** Copy the example application `name` to `dir` (which must not exist) and return the copy's path. */
export function exampleCopy(dir: string, name: string = DEFAULT_EXAMPLE): string {
  const example = exampleOf(name);
  const source = join(packageRoot(), "examples", name);
  const target = resolve(dir);
  if (existsSync(target)) throw new Error(`${target} exists; choose a new directory`);
  if (target === source || target.startsWith(source + sep)) throw new Error("the copy must lie outside the package");
  cpSync(source, target, {
    recursive: true,
    // Interpreter caches and data staged inside a checkout's example are not part of the example.
    filter: (path) => {
      const rel = relative(source, path).split(sep);
      return !rel.includes("__pycache__") && !(rel[0] === "autosim" && rel[1] === "data");
    },
  });
  writeFileSync(join(target, ".gitignore"), example.gitignore);
  cpSync(join(packageRoot(), "examples", "agents"), join(target, "agents"), { recursive: true });
  return target;
}

export function exampleCopyCommand(dir: string, o: { example?: string } = {}): void {
  const name = o.example ?? DEFAULT_EXAMPLE;
  const target = exampleCopy(dir, name);
  process.stdout.write([
    `copied the example application ${name} to ${target}`,
    "next:",
    `  cd ${target} && git init`,
    ...exampleOf(name).next.map((line) => `  ${line}`),
    "",
  ].join("\n"));
}
