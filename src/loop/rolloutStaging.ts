// Staged rollouts: naming + resolution for `rollouts/<simId>@<attempt8>.npz`.
//
// A simulation id is NOT a unique key for an EVALUATION. `discovery.ts` allocates
// `<datasetId>-v<n>` (the next version number) BEFORE the eval, so every candidate evaluated between two
// admissions claims the SAME id and therefore the same staging path. In the serial loop the earlier
// claimant is unlinked at its own gate, so nothing is clobbered today — but the path is shared by
// construction, which (a) makes a staged npz unaddressable by iteration (attribution would need each
// npz's carried `val_rmse` matched against trace records), and
// (b) is an unguarded collision the moment two claimants are in flight at once.
//
// So the staged file carries the ATTEMPT as well: `rollouts/<simId>@<attempt8>.npz`. `@` never occurs
// in a dataset id or a simulation id, so the simId is recoverable by cutting at the first `@`.

import { existsSync, mkdirSync, readdirSync, renameSync, rmSync, statSync } from "node:fs";
import { basename, join } from "node:path";

/** Separates the simulation id from the per-evaluation discriminator in a staged filename. Must not
 *  occur in a dataset id or a simulation id (`<datasetId>-v<n>`), so the split is unambiguous. */
const STAGE_SEP = "@";

/** Discriminator length. The attempt id is a UUID; its first 8 hex chars are ample within one run. */
const DISCRIMINATOR_CHARS = 8;

/** The staged-rollout path for one EVALUATION: unique per attempt, so two claimants of the same
 *  logical simulation slot never write to the same file. */
export function stagedRolloutPath(dir: string, simulationId: string, attemptId: string): string {
  const tag = attemptId.replace(/[^0-9a-zA-Z]/g, "").slice(0, DISCRIMINATOR_CHARS) || "0";
  return join(dir, `${simulationId}${STAGE_SEP}${tag}.npz`);
}

/** The simulation id a staged filename `<simId>@<attempt>.npz` belongs to: the stem before the
 *  first `@` (the whole stem when it has none). */
export function stagedSimulationId(fileName: string): string {
  const stem = fileName.endsWith(".npz") ? fileName.slice(0, -4) : fileName;
  const cut = stem.indexOf(STAGE_SEP);
  return cut < 0 ? stem : stem.slice(0, cut);
}

/** Resolve the staged rollout for `simulationId` in `dir`, or null when none is staged: the NEWEST
 *  attempt-keyed file for that id. Retention keeps at most one per admitted id, so this is normally a
 *  single candidate; picking the newest keeps the choice defined if it ever isn't. */
export function resolveStagedRollout(dir: string, simulationId: string): string | null {
  let best: { path: string; mtimeMs: number } | null = null;
  let entries: string[];
  try {
    entries = readdirSync(dir);
  } catch {
    return null; // no rollouts/ dir: a bundle that never staged
  }
  for (const name of entries) {
    if (!name.endsWith(".npz") || stagedSimulationId(name) !== simulationId) continue;
    const path = join(dir, name);
    let mtimeMs = 0;
    try {
      mtimeMs = statSync(path).mtimeMs;
    } catch {
      continue;
    }
    if (!best || mtimeMs > best.mtimeMs) best = { path, mtimeMs };
  }
  return best?.path ?? null;
}

/** Subdirectory of `rollouts/` holding the last-K REJECTED candidates' staged artifacts.
 *
 *  A separate namespace, not a filename marker, and deliberately so:
 *  - `resolveStagedRollout` lists `rollouts/` non-recursively, so a retained rejection can never be
 *    served as the artifact of an ADMITTED simulation — the two share a simulation id whenever a
 *    rejection precedes an admission, which is the normal case.
 *  - `RunBundle.pruneRollouts` only removes `*.npz` entries directly in `rollouts/`, so the run-end
 *    retention policy leaves the ring alone. That is the point: the evidence a rejection produced is
 *    exactly what a post-hoc review cannot otherwise recover, and the ring already bounds its cost. */
export const REJECTED_SUBDIR = "rejected";

/** Ring size: how many most-recent REJECTED artifacts to retain PER DATASET. 0 restores the original
 *  unlink-on-reject behaviour. */
export const REJECTED_ROLLOUT_RETENTION = 3;

/** Retain a rejected candidate's staged rollout in the per-dataset ring, evicting the oldest.
 *
 *  Returns the retained artifact's path relative to `rolloutDir` (`rejected/<simId>@<attempt>.npz`),
 *  or null when nothing was retained (no artifact was staged, `keep <= 0`, or the move failed). The
 *  staged file always leaves the admitted namespace: on any failure it is unlinked, never left
 *  behind under a simulation id it does not belong to.
 *
 *  Eviction is oldest-first by mtime, tie-broken by name, over this dataset's retained files only —
 *  read from disk rather than from loop state so a resumed run still honours the bound. The
 *  just-retained artifact is never its own victim. Admitted artifacts live in `rolloutDir` itself
 *  and are never considered. */
export function retainRejectedRollout(
  rolloutDir: string,
  stagedPath: string,
  datasetId: string,
  keep: number = REJECTED_ROLLOUT_RETENTION,
): string | null {
  if (!existsSync(stagedPath)) return null; // eval crashed / never dumped
  if (!(keep > 0)) {
    rmSync(stagedPath, { force: true });
    return null;
  }
  const dir = join(rolloutDir, REJECTED_SUBDIR);
  const name = basename(stagedPath);
  const dest = join(dir, name);
  try {
    mkdirSync(dir, { recursive: true });
    renameSync(stagedPath, dest);
  } catch (cause) {
    process.stderr.write(`[rollouts] could not retain rejected ${name}: ${String(cause)}\n`);
    rmSync(stagedPath, { force: true });
    return null;
  }

  // `<datasetId>-s###@...` — the prefix match mirrors how discovery.ts builds a simulation id, so a
  // dataset whose id is a prefix of another's ("d1" vs "d1x") cannot capture its neighbour's files.
  const prefix = `${datasetId}-s`;
  const others: Array<{ path: string; mtimeMs: number; name: string }> = [];
  for (const f of readdirSync(dir)) {
    if (f === name || !f.endsWith(".npz") || !f.startsWith(prefix)) continue;
    const path = join(dir, f);
    try {
      others.push({ path, mtimeMs: statSync(path).mtimeMs, name: f });
    } catch {
      continue; // vanished under us
    }
  }
  others.sort((a, b) => a.mtimeMs - b.mtimeMs || a.name.localeCompare(b.name));
  const overflow = others.length + 1 - keep; // +1 = the artifact just retained
  for (const victim of others.slice(0, Math.max(0, overflow))) {
    rmSync(victim.path, { force: true });
  }
  return `${REJECTED_SUBDIR}/${name}`;
}
