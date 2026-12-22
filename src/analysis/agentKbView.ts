// The per-call copy of the run's KB that every agent call with the `autosim` shim reads.
//
// The `autosim` shim is the agent's access path to the KB, and every read it serves in agent
// context drops the held-out splits (`test*`/`ood*` metric keys and the test/ood `metricValues`
// entries; see `agentSafeSim` in `cli/commands/inspect.ts`). The KB file itself sits in the run
// bundle, which the agent namespace can write. An agent that opened `kb.sqlite` or its WAL directly
// (`sqlite3`, `strings`, `grep -a`) would get every row without that filter, and could write any
// row, scores included.
//
// So each shimmed call reads a copy written for it in the call's private bin directory: `AUTOSIM_INTERNAL_KB`
// names the copy, and the sandbox blanks the bundle's `kb.sqlite`, `kb.sqlite-wal` and
// `kb.sqlite-shm` in every agent namespace (`AGENT_KB_FILES` in `agentSandbox.ts`). `VACUUM INTO`
// takes the copy as one consistent snapshot of the committed state, the WAL included, so the copy
// is a standalone file with no `-wal` and no live writer, and a read-only open reads all of it.
//
// Held-out values reach the KB only in the held-out pass that follows a dataset's iterations. Three
// configurations have agent calls after one: a later dataset of a multi-dataset run (the earlier
// datasets' test metrics are in the KB), a run that lists one dataset twice, and
// `--previous-kb` (the copied KB holds the earlier run's test metrics from the start). In
// those the copy is written with the held-out values removed, so the shim serves the same answers
// from a file that never held them. Otherwise the copy is the snapshot as taken.
//
// The shim's one write verb, `simulation note` (generation call),
// lands in the copy; `mergeAgentKbNotes` applies those notes to the run's KB after the call. Every
// other change an agent makes to the copy is discarded with it.

import { mkdirSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";

import { agentVisibleMetricValues } from "../kb/metricProjection.js";

// Loaded at runtime for the reason given in `kb/store.ts`: vitest rewrites a static `node:sqlite`
// import into a package lookup that fails.
const { DatabaseSync } = createRequire(import.meta.url)("node:sqlite") as typeof import("node:sqlite");

/** A flat metric key the agent never sees (the same rule as `agentSafeSim`). */
const HELD_OUT_METRIC = /^(test|ood)/i;
/** The minimal metric allow-list used when `--metrics-feedback minimal` is active. */
const MINIMAL_ALLOWED_METRICS = new Set([
  "valRmse",
  "trainRmse",
  "scoredHorizon",
  "admissionHorizon",
  "admissionValRmse",
]);

const parse = (text: unknown): Record<string, unknown> => {
  try {
    const v = JSON.parse(String(text ?? "{}")) as unknown;
    return v && typeof v === "object" && !Array.isArray(v) ? v as Record<string, unknown> : {};
  } catch { return {}; }
};

/** The agent-visible projection of one stored simulation row's `metrics` and `metricValues`. */
function agentVisibleRow(
  metrics: Record<string, unknown>,
  metricValues: Record<string, unknown>,
  minimalMetrics = false,
): { metrics: Record<string, unknown>; metricValues: Record<string, unknown> } {
  const kept: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(metrics)) {
    if (HELD_OUT_METRIC.test(k)) continue;
    if (minimalMetrics && !MINIMAL_ALLOWED_METRICS.has(k)) continue;
    kept[k] = v;
  }
  return {
    metrics: kept,
    metricValues: minimalMetrics ? {} : agentVisibleMetricValues(metricValues),
  };
}

export interface AgentKbView {
  /** The filtered copy the agent's `AUTOSIM_INTERNAL_KB` names. */
  path: string;
  /** Each simulation's notes as written into the copy, to find what the call changed. */
  notesBefore: Map<string, string>;
  /** Simulation rows whose held-out values were removed from the copy (0 on most calls). */
  filtered: number;
}

/** Write the copy into `dir` (created if needed). `VACUUM INTO` takes a consistent snapshot
 *  including the WAL. When a simulation row carries held-out values they are then removed with
 *  `secure_delete` on, and a final `VACUUM` rebuilds the file so no freed page still holds them; a
 *  KB without them is left as the snapshot wrote it. */
export function createAgentKbView(
  kbPath: string,
  dir: string,
  opts: { minimalMetrics?: boolean } = {},
): AgentKbView {
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  const path = join(dir, "kb.sqlite");
  const src = new DatabaseSync(kbPath, { readOnly: true });
  try {
    src.exec(`VACUUM INTO '${path.replace(/'/g, "''")}'`);
  } finally {
    src.close();
  }
  const db = new DatabaseSync(path);
  const notesBefore = new Map<string, string>();
  let filtered = 0;
  try {
    db.exec("PRAGMA secure_delete = ON;");
    const rows = db.prepare("SELECT id, metrics, metricValues, notes FROM simulations").all() as
      Array<{ id: string; metrics: unknown; metricValues: unknown; notes: unknown }>;
    const update = db.prepare("UPDATE simulations SET metrics = ?, metricValues = ? WHERE id = ?");
    db.exec("BEGIN");
    for (const r of rows) {
      notesBefore.set(r.id, String(r.notes ?? ""));
      const metrics = parse(r.metrics);
      const metricValues = parse(r.metricValues);
      const visible = agentVisibleRow(metrics, metricValues, opts.minimalMetrics === true);
      if (Object.keys(visible.metrics).length === Object.keys(metrics).length
        && Object.keys(visible.metricValues).length === Object.keys(metricValues).length) continue;
      update.run(JSON.stringify(visible.metrics), JSON.stringify(visible.metricValues), r.id);
      filtered += 1;
    }
    db.exec("COMMIT");
    if (filtered > 0) db.exec("VACUUM");
  } finally {
    db.close();
  }
  return { path, notesBefore, filtered };
}

/** Apply the notes the call wrote into the view to the run's KB. Returns the simulation ids
 *  written. Only a note that changed during the call is copied, so a note the framework wrote to the
 *  run's KB in the meantime (it writes none during an agent call) is never overwritten. */
export function mergeAgentKbNotes(view: AgentKbView, kbPath: string): string[] {
  const changed: Array<[string, string]> = [];
  const vdb = new DatabaseSync(view.path, { readOnly: true });
  try {
    const rows = vdb.prepare("SELECT id, notes FROM simulations").all() as Array<{ id: string; notes: unknown }>;
    for (const r of rows) {
      const notes = String(r.notes ?? "");
      if (view.notesBefore.has(r.id) && view.notesBefore.get(r.id) !== notes) changed.push([r.id, notes]);
    }
  } finally {
    vdb.close();
  }
  if (changed.length === 0) return [];
  const db = new DatabaseSync(kbPath);
  try {
    db.exec("PRAGMA busy_timeout = 5000;");
    const update = db.prepare("UPDATE simulations SET notes = ? WHERE id = ?");
    for (const [id, notes] of changed) update.run(notes, id);
  } finally {
    db.close();
  }
  return changed.map(([id]) => id);
}
