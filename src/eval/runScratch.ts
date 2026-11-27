// Lifecycle of the node-local scratch a run owns: the eval-split DECODE CACHE
// (`AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE`) and the root the per-eval scratch directories are created under
// (`AUTOSIM_EVAL_SCRATCH_DIR`).
//
// Both only make sense for the lifetime of ONE run.
//
//   * The cache: the Python data plane (`py/autosim_eval/runner.py:_cached_load`) writes one
//     content-keyed pickle of the decoded split per (accessCode, seed, splits, rolloutHorizon,
//     staticFields) so a run's iterations decode the HDF5 once instead of once per evaluation.
//     Nothing reads it after the run: the key is content-addressed, but the DIRECTORY is per-run, so
//     a finished run's cache is dead weight.
//   * The eval scratch root: `runner.py` puts each evaluation's request/fit/response `.npz` in a
//     `autosim-eval-*` directory beneath it. The data plane deletes each one as it finishes; the root
//     exists so that what a hard kill leaves behind is under ONE advertised path the surrounding job
//     script can delete, instead of scattered across `/tmp` with no owner.
//
// Both are big dead weight: ~48-59 GiB of cache for one large 3D run (13-22 GiB and ~3.6 GiB on
// smaller datasets) and up to 29 GiB in a single eval scratch. When `/tmp` is not a separate
// filesystem and shares a node's root disk with other jobs, two finished runs' leftovers can
// exhaust it, and every job scheduled there afterwards dies of ENOSPC. Hence: a run deletes its OWN
// directories when it ends, on every exit path we can observe, and advertises them for the trap that
// covers the paths we cannot.
//
// The in-run footprint is bounded separately, in the data plane (`py/autosim_eval/scratch.py`): a byte
// cap with LRU eviction on the cache and a free-space floor both families respect. Deleting at the
// end is not enough when the healthy peak is itself too large for a shared disk.
//
// OWNERSHIP IS THE SAFETY RULE. We delete only a directory this process created, at the exact path
// this process chose. An operator who exports `AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE` / `AUTOSIM_EVAL_SCRATCH_DIR`
// keeps their directory (their choice, possibly shared, possibly deliberately persistent) and we
// never touch it; `AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE=""` disables caching entirely. There is deliberately NO
// glob over `/tmp` and no TTL sweep of other runs' scratch here — a sweep would have to reason about
// other live runs' PIDs, which is a different (cross-run) problem than "clean up after yourself".

import { existsSync, mkdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

/** Signals that should take the scratch with them. SIGKILL is uncatchable — see the module docs. */
const CLEANUP_SIGNALS: NodeJS.Signals[] = ["SIGINT", "SIGTERM", "SIGHUP"];

export interface ScratchLease {
  /** The directory this run owns. */
  readonly dir: string;
  /** Delete the directory and drop the exit/signal hooks. Idempotent; never throws. */
  release(): void;
}

/** Best-effort stderr write — cleanup logging must never be the thing that fails a run. */
function note(line: string): void {
  try {
    process.stderr.write(line);
  } catch {
    /* a full disk is exactly when this fires; the cleanup itself still matters */
  }
}

/**
 * Create `dir`, own it, and delete it on every exit path this process can observe.
 *
 * The directory is created EAGERLY rather than left to the data plane's lazy `makedirs`, so
 * ownership is a fact on disk from the moment we advertise the path, and "the scratch is gone after
 * the run" is a falsifiable claim even for a run whose evals never populate it.
 *
 * Returns null when the directory could not be created — the caller then runs without it rather than
 * failing a run over scratch bookkeeping.
 */
function lease(dir: string, label: string): ScratchLease | null {
  // A directory already at OUR exact path is definitionally an orphan: the path carries this
  // process's PID, and no other live process can hold it. Reclaim it rather than inheriting an
  // unknown-provenance directory (and its disk footprint) from a run that died before it could clean up.
  if (existsSync(dir)) {
    note(`[${label}] reclaiming orphaned ${label} at ${dir} (same path, dead owner)\n`);
    try {
      rmSync(dir, { recursive: true, force: true });
    } catch (cause) {
      note(`[${label}] could not reclaim ${dir}: ${String(cause)}\n`);
    }
  }
  try {
    mkdirSync(dir, { recursive: true });
  } catch (cause) {
    note(`[${label}] disabled: could not create ${dir}: ${String(cause)}\n`);
    return null;
  }

  let released = false;
  const remove = (): void => {
    if (released) return;
    released = true;
    try {
      rmSync(dir, { recursive: true, force: true });
      note(`[${label}] removed ${dir}\n`);
    } catch (cause) {
      note(`[${label}] could not remove ${dir}: ${String(cause)}\n`);
    }
  };

  const onExit = (): void => remove();
  const onSignal = (signal: NodeJS.Signals): void => {
    remove();
    detach();
    // Re-raise so the process still dies of the signal it was sent: installing a handler suppresses
    // Node's default terminate, and a run that swallowed a SIGTERM would be worse than a leak.
    process.kill(process.pid, signal);
  };
  const handlers = new Map<NodeJS.Signals, () => void>();
  const detach = (): void => {
    process.off("exit", onExit);
    for (const [signal, handler] of handlers) process.off(signal, handler);
    handlers.clear();
  };
  process.on("exit", onExit);
  for (const signal of CLEANUP_SIGNALS) {
    const handler = () => onSignal(signal);
    handlers.set(signal, handler);
    process.on(signal, handler);
  }

  return {
    dir,
    release(): void {
      detach();
      remove();
    },
  };
}

/**
 * Stop advertising a directory once it is gone. A released lease's path no longer exists, so leaving
 * it in the environment would point a later child (or a second run in the same process) at a deleted
 * directory — and would make `acquire*` mistake our own stale advertisement for an operator's choice.
 */
function unadvertiseOnRelease(held: ScratchLease, envVar: string): ScratchLease {
  return {
    dir: held.dir,
    release(): void {
      held.release();
      if (process.env[envVar] === held.dir) delete process.env[envVar];
    },
  };
}

/**
 * Claim a per-run split-decode cache directory for this process.
 *
 * Returns `null` when the cache is not ours to manage: the operator exported
 * `AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE` (their path, their lifetime) or set it empty (caching off).
 */
export function acquireSplitCache(runId: string): ScratchLease | null {
  if (process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE !== undefined) return null;

  // Named by the run id, so an operator reading the temporary directory sees which run owns it.
  const dir = join(tmpdir(), `autosim-split-cache-${runId}-${process.pid}`);
  const held = lease(dir, "cache");
  if (!held) {
    // Cannot create scratch => run without a cache rather than failing the run over an optimization.
    process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE = "";
    return null;
  }
  process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE = dir;
  note(`[cache] split decode cache at ${dir} (deterministic per dataset/seed/horizon)\n`);
  return unadvertiseOnRelease(held, "AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE");
}

/**
 * Claim the root the data plane creates each evaluation's `autosim-eval-*` scratch under.
 *
 * Returns `null` when an operator has already chosen the location (`AUTOSIM_EVAL_SCRATCH_DIR`) — the
 * knob a job script uses to move tens of GiB per eval off a shared root disk and onto a roomier
 * filesystem. Unmanaged is not unclean: the data plane still deletes each eval's own scratch.
 *
 * The name is deliberately SHORT (`autosim-eval-scratch-<pid>`, not the run id): the eval scratch is a
 * parent for `mkdtemp` names and for the paths inside them, and the run id can be 50+ characters.
 */
export function acquireEvalScratch(): ScratchLease | null {
  if (process.env.AUTOSIM_EVAL_SCRATCH_DIR !== undefined) return null;

  const dir = join(tmpdir(), `autosim-eval-scratch-${process.pid}`);
  const held = lease(dir, "scratch");
  if (!held) return null; // no root => the data plane falls back to TMPDIR, exactly as before
  process.env.AUTOSIM_EVAL_SCRATCH_DIR = dir;
  note(`[scratch] eval scratch root at ${dir}\n`);
  return unadvertiseOnRelease(held, "AUTOSIM_EVAL_SCRATCH_DIR");
}
