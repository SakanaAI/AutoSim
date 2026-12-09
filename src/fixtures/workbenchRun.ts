// Test support for runs through `runCommand` with a fake agent on PATH.
//
// An agent run uses the observation workbench: before the first modification call the framework
// computes the train-only observation profile of the dataset, which needs the dataset's access code,
// and the modification call must write `proposal.json` beside the program. These helpers give a
// test the hermetic `rotation` dataset of `py/seed_kb.py` and the shell lines a fake agent runs to
// write a valid proposal.

import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

/** Writes the seed of the hermetic `rotation` dataset to `<dir>/seed.json` and returns its path. */
export function rotationSeed(dir: string): string {
  const path = join(dir, "seed.json");
  const script = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "py", "seed_kb.py");
  writeFileSync(path, execFileSync(process.env.AUTOSIM_EVAL_PYTHON ?? "python3", [script], { maxBuffer: 1 << 28 }));
  return path;
}

/** Shell lines (POSIX sh) for the modification call of a fake agent: write `proposal.json` citing the
 *  first observation id of the prompt and, when the prompt names versions, the newest one as the
 *  parent. Run them in the call's working directory, where the prompt is `PROMPT.md`. */
export const WRITE_PROPOSAL_SH: readonly string[] = [
  'obs=$(grep -oE "[a-z0-9_]+-o-[0-9a-f]{8,}" PROMPT.md | sort -u | head -n 1)',
  'parent=$(grep -oE "[a-z0-9_]+-[sv][0-9]+" PROMPT.md | sort -V -u | tail -n 1)',
  'if [ -n "$parent" ]; then parents="[\\"$parent\\"]"; else parents="[]"; fi',
  'printf \'{"parentSimulationIds":%s,"observationIds":["%s"],"hypothesis":"The field changes slowly, so the last frame predicts the next ones.","change":"Repeat the last observed frame.","expectedChanges":{"valRmse":"decrease"}}\' "$parents" "$obs" > proposal.json',
];
