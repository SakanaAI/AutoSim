// Resolve an "experiment" pointer to its on-disk artefacts. An experiment is a
// run directory (the directory of a run's `--kb`) containing kb.sqlite
// (+ result.json, seed.json). For convenience the pointer may also be the
// kb.sqlite file itself.

import { existsSync, statSync } from "node:fs";
import { join, resolve, dirname } from "node:path";

export interface Experiment {
  /** Absolute path to the run directory holding the experiment artefacts. */
  dir: string;
  /** Absolute path to the KB SQLite file. */
  kbPath: string;
  /** Where generated viz artefacts (animations, etc.) are cached. */
  vizDir: string;
  /** The bundle's `rollouts/` dir. `rollouts/<simId>.npz` (when present) is the scorer's
   *  staged rollout — its existence makes a render a REPLAY instead of a re-simulation. */
  rolloutsDir: string;
}

/** Resolve a CLI experiment path (a run dir or a kb.sqlite) to an Experiment. */
export function resolveExperiment(pathArg: string): Experiment {
  const p = resolve(pathArg);
  if (!existsSync(p)) throw new Error(`experiment path not found: ${p}`);

  let kbPath: string;
  let dir: string;
  if (statSync(p).isDirectory()) {
    kbPath = join(p, "kb.sqlite");
    dir = p;
    if (!existsSync(kbPath)) throw new Error(`no kb.sqlite in experiment dir: ${p}`);
  } else {
    kbPath = p;
    dir = dirname(p);
  }
  return { dir, kbPath, vizDir: join(dir, "viz"), rolloutsDir: join(dir, "rollouts") };
}
