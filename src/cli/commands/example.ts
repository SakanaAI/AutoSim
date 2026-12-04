// `autosim example copy <dir>`: copy an example application of the package (`examples/<name>/`) into a
// new directory, ready for `git init`, without the need to know where npm installed the package. npm
// leaves `.gitignore` files out of a package, so the copy writes the example's `.gitignore` itself. The
// copy also holds the scripted agent of `examples/agents/` in `agents/`, for a run without a coding
// agent.

import { spawnSync } from "node:child_process";
import { cpSync, existsSync, writeFileSync } from "node:fs";
import { join, relative, resolve, sep } from "node:path";

import { packageRoot, resolveEvalPython } from "../../util/pythonPlane.js";

export const EXAMPLE_GITIGNORE =
  "# Staged data (tools/stage_damped_wave.py): hidden from agents and candidates, not part of the repository.\nautosim/data/\n";

interface Example {
  /** The `.gitignore` the copy receives. */
  gitignore: string;
  /** The script that writes the example's data (path inside the copy) and the directory it writes
   *  to; null: the example has no staging script (its data is a download, see `next`). */
  stage: { script: string; out: string } | null;
  /** The commands printed after the copy, run from the copy's directory, once the data is staged
   *  (an example without a staging script: all of them). The README and the quickstart skill show the
   *  same lines (`example.test.ts` checks it). */
  next: string[];
  /** Further commands printed after `next`: the run without a coding agent. */
  agentFree: string[];
}

/** The example applications of the package, by directory name under `examples/`. */
export const EXAMPLES: Record<string, Example> = {
  // A damped travelling wave that `autosim setup` alone runs: the install check and the skeleton to edit.
  "damped-wave": {
    gitignore: EXAMPLE_GITIGNORE,
    stage: { script: "autosim/tools/stage_damped_wave.py", out: "autosim/data" },
    next: [
      "autosim evaluate --app autosim --datasets damped_wave --program autosim/tools/reference_damped_wave.py",
      "autosim run --app autosim --datasets damped_wave --agent claude --iterations 2 --kb ../runs/first/kb.sqlite",
    ],
    agentFree: [
      "autosim run --app autosim --datasets damped_wave --agent ./agents/persistence-agent.cjs --iterations 2 --kb ../runs/check/kb.sqlite",
    ],
  },
  // A synthetic two-field dataset generated at staging time (no data in the package), whose
  // generating model stays in `tools/`: the demonstration of a search that improves over iterations.
  "plankton-patches": {
    gitignore: "# Staged data (tools/stage_plankton.py): hidden from agents and candidates, not part of the repository.\nautosim/data/\n",
    stage: { script: "autosim/tools/stage_plankton.py", out: "autosim/data" },
    next: [
      "autosim run --app autosim --datasets plankton_patches --agent claude --iterations 5 --kb ../runs/plankton-1/kb.sqlite",
    ],
    agentFree: [
      "autosim run --app autosim --datasets plankton_patches --agent ./agents/persistence-agent.cjs --iterations 2 --kb ../runs/plankton-check/kb.sqlite",
    ],
  },
  // A dataset of the AutoSim paper, read with The Well's loader from a downloaded copy outside the
  // repository (the `valid` split, 0.7 GB, is the only split AutoSim reads).
  "turbulent-radiative-layer-2d": {
    gitignore: "__pycache__/\n",
    stage: null,
    next: [
      "autosim setup --extras well",
      'eval "$(autosim setup --show)"',
      'mkdir -p ../the_well && export TRL2D_DATA_ROOT="$(cd ../the_well && pwd)/datasets"',
      '"$AUTOSIM_EVAL_PYTHON" -m the_well.utils.download --base-path ../the_well --dataset turbulent_radiative_layer_2D --split valid',
      "autosim doctor --app autosim",
      "autosim evaluate --app autosim --datasets turbulent_radiative_layer_2D --program autosim/tools/persistence.py",
      "autosim run --app autosim --datasets turbulent_radiative_layer_2D --agent claude --iterations 10 --kb ../runs/trl2d-1/kb.sqlite",
    ],
    agentFree: [
      "autosim run --app autosim --datasets turbulent_radiative_layer_2D --agent ./agents/persistence-agent.cjs --iterations 2 --kb ../runs/trl2d-check/kb.sqlite",
    ],
  },
};

export const DEFAULT_EXAMPLE = "damped-wave";

function exampleOf(name: string): Example {
  const example = EXAMPLES[name];
  if (!example) throw new Error(`unknown example '${name}'; available: ${Object.keys(EXAMPLES).join(", ")}`);
  return example;
}

/** The commands that stage the data by hand, for a copy made without `--stage`. */
export function manualStageCommands(name: string): string[] {
  const { stage } = exampleOf(name);
  return stage ? ['eval "$(autosim setup --show)"', `"$AUTOSIM_EVAL_PYTHON" ${stage.script} ${stage.out}`] : [];
}

/** The commands printed after the copy: the staging lines first when the copy was not staged. */
export function exampleNext(name: string, staged: boolean): string[] {
  const example = exampleOf(name);
  return [...(staged ? [] : manualStageCommands(name)), ...example.next, ...example.agentFree];
}

/** The Python that stages the data: the one `autosim setup` recorded (or `AUTOSIM_EVAL_PYTHON`),
 *  never a `python3` that happens to be on PATH. */
function stagingPython(env: NodeJS.ProcessEnv = process.env): string {
  const { python, source } = resolveEvalPython(env);
  if (source === "PATH") throw new Error("no Python environment is recorded for AutoSim; run `autosim setup` first (then `--stage` can write the data)");
  return python;
}

/** Copy the example application `name` to `dir` (which must not exist) and return the copy's path.
 *  With `stage`, the example's staging script then writes its data into the copy. The recorded
 *  Python is resolved before anything is copied, and an example without a staging script is refused
 *  before the copy, so a refusal leaves nothing behind. */
export function exampleCopy(dir: string, name: string = DEFAULT_EXAMPLE, o: { stage?: boolean; env?: NodeJS.ProcessEnv } = {}): string {
  const example = exampleOf(name);
  let python = "";
  if (o.stage) {
    if (!example.stage) {
      throw new Error(`${name} has no staging script: its data is a download. Copy it without --stage and run:\n  ${example.next.join("\n  ")}`);
    }
    python = stagingPython(o.env);
  }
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
  if (o.stage && example.stage) {
    const r = spawnSync(python, [join(target, example.stage.script), join(target, example.stage.out)], { encoding: "utf8", cwd: target });
    if (r.status !== 0) {
      const why = (r.error?.message ?? r.stderr.trim().split("\n").slice(-3).join("\n")) || `exit ${r.status}`;
      throw new Error(`staging the data failed (${why}); the copy is kept at ${target}; to finish by hand:\n  cd ${target}\n  ${manualStageCommands(name).join("\n  ")}`);
    }
  }
  return target;
}

export function exampleCopyCommand(dir: string, o: { example?: string; stage?: boolean } = {}): void {
  const name = o.example ?? DEFAULT_EXAMPLE;
  const target = exampleCopy(dir, name, { stage: o.stage });
  process.stdout.write([
    `copied the example application ${name} to ${target}${o.stage ? " and staged its data" : ""}`,
    "next:",
    `  cd ${target}`,
    ...exampleNext(name, o.stage === true).map((line) => `  ${line}`),
    "",
  ].join("\n"));
}
