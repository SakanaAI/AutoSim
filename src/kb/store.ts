// Knowledge-base store over node:sqlite (built-in; synchronous, ideal for a
// CLI). The control plane is the single writer. This wraps a SQLite file +
// the dataset/simulation/analysis/lineage schema and exposes typed CRUD, the
// lineage edges, and dead-end notes.
//
// (the original design specified better-sqlite3; node:sqlite has the same synchronous
// shape with zero native-build risk on current Node. The engine is isolated
// here, so swapping is a one-file change.)

import { createRequire } from "node:module";
import type { DatabaseSync as SqliteDb } from "node:sqlite";

import {
  Analysis,
  Calibration,
  Dataset,
  Lineage,
  Observation,
  type MetricDescriptor,
  type MetricValue,
  type ObservationStatus,
  Simulation,
} from "../protocol/records.js";
import {
  CAPABILITY_BUNDLE_SCHEMA,
  CAPABILITY_SHELF_LIMIT,
  PackedCapabilityBundle,
  type CapabilityShelfEntry,
  type PackedCapabilityBundle as PackedCapabilityBundleRecord,
} from "../protocol/capabilityProtocol.js";
import { selectGated, type GateConfig } from "../selection/dynamicsGate.js";
import { hasFiniteRollout, preferFiniteRollouts } from "../selection/finiteRollout.js";
import { metricValuesFromMetrics } from "./metricProjection.js";
import { openReadOnlyDatabase } from "./readOnly.js";


const SCHEMA = `
CREATE TABLE IF NOT EXISTS datasets (
  id          TEXT PRIMARY KEY,
  accessCode  TEXT NOT NULL DEFAULT '',
  description TEXT,
  tags        TEXT NOT NULL DEFAULT '[]',
  fieldNames  TEXT NOT NULL DEFAULT '[]',
  staticFieldNames TEXT NOT NULL DEFAULT '[]',
  deadEnds    TEXT NOT NULL DEFAULT '[]',
  discovered  TEXT NOT NULL DEFAULT '[]',
  refs        TEXT NOT NULL DEFAULT '[]',
  rubric      TEXT,
  maxHorizon  INTEGER,
  promptContract TEXT,
  metrics     TEXT NOT NULL DEFAULT '[]',
  protocol    TEXT,
  createdAt   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capabilities (
  capabilityHash      TEXT PRIMARY KEY,
  manifest            TEXT NOT NULL,
  files               TEXT NOT NULL,
  definitionCanonical TEXT NOT NULL,
  createdAt           TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capabilityInstances (
  instanceHash      TEXT PRIMARY KEY,
  capabilityHash    TEXT NOT NULL REFERENCES capabilities(capabilityHash),
  instance          TEXT NOT NULL,
  instanceCanonical TEXT NOT NULL,
  createdAt         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS simulations (
  id                 TEXT PRIMARY KEY,
  datasetId          TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  tags               TEXT NOT NULL DEFAULT '[]',
  runCode            TEXT NOT NULL DEFAULT '',
  language           TEXT NOT NULL DEFAULT 'python',
  capabilityInstanceHash TEXT REFERENCES capabilityInstances(instanceHash),
  capabilityUses     TEXT NOT NULL DEFAULT '[]',
  implementationKind TEXT NOT NULL DEFAULT 'inline',
  baseCapabilityHash TEXT,
  createdByAnalysisId TEXT,
  mcTier             TEXT NOT NULL DEFAULT 'none',
  metrics            TEXT NOT NULL DEFAULT '{}',
  metricValues       TEXT NOT NULL DEFAULT '{}',
  notes              TEXT NOT NULL DEFAULT '',
  createdAt          TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS analyses (
  id               TEXT PRIMARY KEY,
  datasetId        TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  comparedSimulationIds TEXT NOT NULL DEFAULT '[]',
  code             TEXT NOT NULL DEFAULT '',
  findings         TEXT NOT NULL DEFAULT '',
  diagnostics      TEXT NOT NULL DEFAULT '',
  errorTrace       TEXT NOT NULL DEFAULT '{}',
  failureMode      TEXT NOT NULL DEFAULT 'unknown',
  recommendedOperator TEXT NOT NULL DEFAULT 'unknown',
  observationIds   TEXT NOT NULL DEFAULT '[]',
  hypothesis       TEXT NOT NULL DEFAULT '',
  proposedChange   TEXT NOT NULL DEFAULT '',
  expectedChanges  TEXT NOT NULL DEFAULT '{}',
  predictionResults TEXT NOT NULL DEFAULT '{}',
  producedSimulationId  TEXT,
  createdAt        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS observations (
  id             TEXT PRIMARY KEY,
  datasetId      TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  simulationId   TEXT,
  toolName       TEXT NOT NULL,
  toolVersion    TEXT NOT NULL,
  scope          TEXT NOT NULL,
  parameters     TEXT NOT NULL DEFAULT '{}',
  measurements   TEXT NOT NULL DEFAULT '{}',
  summary        TEXT NOT NULL DEFAULT '',
  applicability  TEXT NOT NULL DEFAULT '{}',
  artifactRefs   TEXT NOT NULL DEFAULT '[]',
  provenance     TEXT NOT NULL DEFAULT '{}',
  status         TEXT NOT NULL DEFAULT 'complete',
  createdAt      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS calibrations (
  id             TEXT PRIMARY KEY,
  datasetId      TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  code           TEXT NOT NULL DEFAULT '',
  simulationIds  TEXT NOT NULL DEFAULT '[]',
  findings       TEXT NOT NULL DEFAULT '',
  createdAt      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS lineage (
  childId  TEXT NOT NULL,
  parentId TEXT NOT NULL,
  PRIMARY KEY (childId, parentId)
);
CREATE TABLE IF NOT EXISTS journal (
  id               INTEGER PRIMARY KEY,
  datasetId        TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  iteration        INTEGER NOT NULL,
  datasetIteration INTEGER NOT NULL,
  kind             TEXT NOT NULL,
  attemptId        TEXT,
  parentId         TEXT,
  text             TEXT NOT NULL,
  description      TEXT,
  createdAt        TEXT NOT NULL
);
-- One row per attempt: how it differs from its parent and what its fit() did (exploration measures).
CREATE TABLE IF NOT EXISTS exploration_marks (
  attemptId        TEXT PRIMARY KEY,
  datasetId        TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  simulationId     TEXT,
  parentId         TEXT,
  iteration        INTEGER NOT NULL,
  changeKind       TEXT NOT NULL DEFAULT '',
  fitEffect        TEXT NOT NULL DEFAULT '',
  createdAt        TEXT NOT NULL,
  lostCause        TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS kb_meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_simulations_dataset ON simulations(datasetId);
CREATE INDEX IF NOT EXISTS idx_simulations_capability_instance ON simulations(capabilityInstanceHash);
CREATE INDEX IF NOT EXISTS idx_journal_dataset ON journal(datasetId, id);
CREATE INDEX IF NOT EXISTS idx_capability_instances_definition ON capabilityInstances(capabilityHash);
CREATE INDEX IF NOT EXISTS idx_calibrations_dataset ON calibrations(datasetId);
CREATE INDEX IF NOT EXISTS idx_analyses_dataset ON analyses(datasetId);
CREATE INDEX IF NOT EXISTS idx_observations_dataset ON observations(datasetId);
CREATE INDEX IF NOT EXISTS idx_observations_simulation ON observations(simulationId);
CREATE INDEX IF NOT EXISTS idx_lineage_child ON lineage(childId);
CREATE INDEX IF NOT EXISTS idx_lineage_parent ON lineage(parentId);
`;

// Load the `node:sqlite` builtin at runtime. A static `import` of it is
// rewritten by some bundlers (vite/vitest strip the `node:` prefix and then
// fail to find an `sqlite` package); requiring it sidesteps that entirely.
const { DatabaseSync } = createRequire(import.meta.url)("node:sqlite") as typeof import("node:sqlite");

type Row = Record<string, unknown>;

/** Size cap of one journal entry's text (characters). */
export const JOURNAL_ENTRY_MAX_CHARS = 400;
/** Size of the journal window rendered into a prompt (characters). The journal is rendered into
 *  every later prompt, so the window bounds its share of the prompt budget: 8000 characters is about
 *  two pages, enough for a 30-iteration run. The most recent entries are kept. */
const JOURNAL_WINDOW_CHARS = 8000;
type JournalKind = "selection" | "tried";
interface JournalEntry {
  id: number;
  datasetId: string;
  iteration: number;
  datasetIteration: number;
  kind: JournalKind;
  attemptId: string | null;
  parentId: string | null;
  text: string;
  description: string | null;
  createdAt: string;
}
/** One attempt's exploration marks (table `exploration_marks`). `changeKind` is `root`, `identical`,
 *  `parameter_only`, `fit_only` or `structural` relative to the parent; `fitEffect` is `none`,
 *  `not_run`, `inert`, `state_changed` or `unknown`. */
interface ExplorationMarkRecord {
  attemptId: string;
  datasetId: string;
  simulationId: string | null;
  parentId: string | null;
  iteration: number;
  changeKind: string;
  fitEffect: string;
  createdAt: string;
  /** Why the attempt produced no evaluated program ('' when it produced one). */
  lostCause?: string;
}

/** Cut `text` to `max` characters, ending with a marker when it was longer. */
export function capText(text: string, max: number): { text: string; overflow: number } {
  const t = text.trim();
  if (t.length <= max) return { text: t, overflow: 0 };
  const marker = " [cut]";
  return { text: t.slice(0, max - marker.length).trimEnd() + marker, overflow: t.length - max };
}

const j = (v: unknown): string => JSON.stringify(v);
const pj = <T>(v: unknown, fallback: T): T => {
  if (typeof v !== "string") return fallback;
  try {
    return JSON.parse(v) as T;
  } catch {
    return fallback;
  }
};

/** KB meta key of the run's selection gate: the JSON of a `GateConfig`, or `null` for a run without
 *  the gate. Absent in a KB that no run has opened, which selects without the gate. */
const SELECTION_GATE_META = "selectionGate";

/** A version with a lower selection score than the reported one, and why it was not reported. */
export interface SkippedVersion {
  simulationId: string;
  /** The selection score (`selectionScore`: objectiveScore ?? valRmse); lower is better. */
  score: number;
  reason: string;
}

function readSelectionGate(db: SqliteDb): GateConfig | null {
  let raw: string | null;
  try {
    raw = readMetaRaw(db, SELECTION_GATE_META);
  } catch {
    return null; // a read-only file without the `kb_meta` table
  }
  if (raw === null) return null;
  const parsed = JSON.parse(raw) as { tau?: unknown } | null;
  return parsed && typeof parsed.tau === "number" ? { tau: parsed.tau } : null;
}

function readMetaRaw(db: SqliteDb, key: string): string | null {
  const row = db.prepare("SELECT value FROM kb_meta WHERE key = ?").get(key) as Row | undefined;
  return row ? String(row.value) : null;
}

export class KB {
  readonly db: SqliteDb;
  private readonly readOnly: boolean;

  /** Dynamics-gate selection. Null = gate off ⇒ `bestSimulation` is the plain objectiveScore/valRmse
   *  argmin. A run sets it at its start (`setSelectionGate`), which also stores it in `kb_meta`
   *  (`SELECTION_GATE_META`); opening the KB reads it back. Every `bestSimulation` caller therefore
   *  agrees: parent choice, the reported version, the held-out test, `summary.md`, `metrics.json`, and
   *  the commands that read the KB afterwards (`simulation best`, `kb status`, `viz graph`, the agent's
   *  per-call copy of the KB). */
  private selectionGate: GateConfig | null = null;

  /** Pluggable selection scalar (run-scoped, in-memory). Null = the default
   *  `objectiveScore ?? valRmse`. When set, `selectionScore` — the ONE scalar every ranking site
   *  should call — uses it instead, so a metric choice installs at a single seam and reaches
   *  `bestSimulation` (and, once routed, curation) at once. The default policy is unchanged. */
  private selectionScalar: ((metrics: Record<string, number>) => number) | null = null;

  constructor(path: string, opts: { readOnlyDb?: SqliteDb } = {}) {
    const raw = opts.readOnlyDb ?? new DatabaseSync(path);
    this.db = raw;
    this.readOnly = Boolean(opts.readOnlyDb);
    if (!opts.readOnlyDb) {
      this.db.exec("PRAGMA journal_mode = WAL;");
      this.db.exec("PRAGMA foreign_keys = ON;");
      // The agent's `autosim` subprocess reads/curates the same KB while the loop
      // holds it open; WAL + a busy timeout keep concurrent access from erroring.
      this.db.exec("PRAGMA busy_timeout = 5000;");
      this.db.exec(SCHEMA);
      this.migrate();
    }
    this.selectionGate = readSelectionGate(this.db);
  }

  private migrate(): void {
    const cols = new Set(
      (this.db.prepare(`PRAGMA table_info(datasets)`).all() as Array<{ name: string }>).map((c) => c.name),
    );
    if (!cols.has("protocol")) this.db.exec(`ALTER TABLE datasets ADD COLUMN protocol TEXT`);
  }

  /**
   * Open a KB for reading without changing the file: SQLite's read-only flag, no journal-mode
   * change, no schema creation (`readOnly.ts` explains the WAL handling). Write methods fail on the
   * read-only handle.
   */
  static openReadOnly(path: string): KB {
    return new KB(path, { readOnlyDb: openReadOnlyDatabase(path) });
  }

  close(): void {
    this.db.close();
  }

  // ── meta (KB-wide key/value, e.g. the seeded comparison harness) ────────────

  setMeta(key: string, value: string): void {
    this.db.prepare(`INSERT OR REPLACE INTO kb_meta (key, value) VALUES (?, ?)`).run(key, value);
  }

  getMeta(key: string): string | null {
    const row = this.db.prepare(`SELECT value FROM kb_meta WHERE key = ?`).get(key) as Row | undefined;
    return row ? String(row.value) : null;
  }

  deleteMeta(key: string): void {
    this.db.prepare(`DELETE FROM kb_meta WHERE key = ?`).run(key);
  }

  // ── datasets ──────────────────────────────────────────────────────────────

  addDataset(input: unknown): Dataset {
    const d = Dataset.parse(input);
    this.db
      .prepare(
        `INSERT INTO datasets (id, accessCode, description, tags, fieldNames, staticFieldNames, deadEnds, discovered, refs, rubric, maxHorizon, promptContract, metrics, protocol, createdAt)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(d.id, d.accessCode, d.description, j(d.tags), j(d.fieldNames), j(d.staticFieldNames), j(d.deadEnds), j(d.discovered), j(d.references), d.rubric ? j(d.rubric) : null, d.maxHorizon, d.promptContract, j(d.metrics), d.protocol ? j(d.protocol) : null, d.createdAt);
    return d;
  }

  getDataset(id: string): Dataset | null {
    const row = this.db.prepare(`SELECT * FROM datasets WHERE id = ?`).get(id) as Row | undefined;
    return row ? this.rowToDataset(row) : null;
  }

  listDatasets(): Dataset[] {
    const rows = this.db.prepare(`SELECT * FROM datasets ORDER BY createdAt`).all() as Row[];
    return rows.map((r) => this.rowToDataset(r));
  }

  /** Append a concise dead-end note to a dataset (recorded when an analysis is pruned). */
  appendDeadEnd(datasetId: string, note: string): void {
    const d = this.getDataset(datasetId);
    if (!d) throw new Error(`appendDeadEnd: unknown dataset '${datasetId}'`);
    if (!note.trim() || d.deadEnds.includes(note)) return;
    const next = [...d.deadEnds, note].slice(-24);
    this.db.prepare(`UPDATE datasets SET deadEnds = ? WHERE id = ?`).run(j(next), datasetId);
  }

  /** OVERWRITE a dataset's description.
   *
   *  Written by the per-iteration SELECTION call, whose brief includes restating what the problem
   *  IS from everything the run has learned.
   *
   *  Overwrite, not append: the description is a STATEMENT of the task, and a statement that grows a
   *  new paragraph every iteration stops being one. The history lives in `notes`. */
  /** Undo of an iteration that a provider usage limit stopped before it was recorded
   *  (`analysis/usageLimit.ts`): put back the description it replaced (null: the column is cleared), and
   *  delete the journal entry and the observations it wrote. Not for any other use: journal entries
   *  and observations of a recorded iteration are never rewritten. */
  undoIterationWrites(datasetId: string, w: { description?: { previous: string | null }; journalIds?: number[]; observationIds?: string[] }): void {
    if (w.description) {
      this.db.prepare(`UPDATE datasets SET description = ? WHERE id = ?`).run(w.description.previous, datasetId);
    }
    for (const id of w.journalIds ?? []) this.db.prepare(`DELETE FROM journal WHERE id = ? AND datasetId = ?`).run(id, datasetId);
    for (const id of w.observationIds ?? []) this.db.prepare(`DELETE FROM observations WHERE id = ? AND datasetId = ?`).run(id, datasetId);
  }

  /** Replace the parts of a dataset's definition that come from its application files (a
   *  continuation with `--previous-kb` after the files changed). Absent field = unchanged. */
  refreshDatasetDefinition(datasetId: string, d: {
    description?: string | null;
    rubric?: Dataset["rubric"];
    references?: Dataset["references"];
    promptContract?: string | null;
  }): void {
    if (!this.getDataset(datasetId)) throw new Error(`refreshDatasetDefinition: unknown dataset '${datasetId}'`);
    const set = (column: string, value: string | null) =>
      this.db.prepare(`UPDATE datasets SET ${column} = ? WHERE id = ?`).run(value, datasetId);
    if (d.description !== undefined) set("description", d.description);
    if (d.rubric !== undefined) set("rubric", d.rubric ? j(d.rubric) : null);
    if (d.references !== undefined) set("refs", j(d.references));
    if (d.promptContract !== undefined) set("promptContract", d.promptContract);
  }

  setDatasetDescription(datasetId: string, description: string): void {
    const d = this.getDataset(datasetId);
    if (!d) throw new Error(`setDatasetDescription: unknown dataset '${datasetId}'`);
    const text = description.trim();
    if (!text) return; // an empty write is a no-op, never a silent erasure of what is there
    this.db.prepare(`UPDATE datasets SET description = ? WHERE id = ?`).run(text, datasetId);
  }

  /** Grow what's known about a dataset (a fit() finding). De-duped, capped. */
  appendDiscovered(datasetId: string, fact: string): void {
    const d = this.getDataset(datasetId);
    if (!d || !fact.trim()) return;
    if (d.discovered.includes(fact)) return;
    const next = [...d.discovered, fact].slice(-12); // keep the most recent
    this.db.prepare(`UPDATE datasets SET discovered = ? WHERE id = ?`).run(j(next), datasetId);
  }

  // ── simulator capabilities ───────────────────────────────────────────────────

  private storeCapabilityBundle(bundle: PackedCapabilityBundleRecord): void {
    const checked = PackedCapabilityBundle.parse(bundle);
    const now = new Date().toISOString();
    this.db.prepare(
      `INSERT OR IGNORE INTO capabilities
         (capabilityHash, manifest, files, definitionCanonical, createdAt)
       VALUES (?, ?, ?, ?, ?)`,
    ).run(
      checked.capabilityHash,
      j(checked.manifest),
      j(checked.files),
      checked.definitionCanonical,
      now,
    );
    this.db.prepare(
      `INSERT OR IGNORE INTO capabilityInstances
         (instanceHash, capabilityHash, instance, instanceCanonical, createdAt)
       VALUES (?, ?, ?, ?, ?)`,
    ).run(
      checked.instanceHash,
      checked.capabilityHash,
      j(checked.instance),
      checked.instanceCanonical,
      now,
    );
  }

  private capabilityBundleForInstance(instanceHash: string): PackedCapabilityBundleRecord | null {
    const row = this.db.prepare(
      `SELECT c.capabilityHash, c.manifest, c.files, c.definitionCanonical,
              i.instanceHash, i.instance, i.instanceCanonical
         FROM capabilityInstances i
         JOIN capabilities c ON c.capabilityHash = i.capabilityHash
        WHERE i.instanceHash = ?`,
    ).get(instanceHash) as Row | undefined;
    if (!row) return null;
    return PackedCapabilityBundle.parse({
      schema: CAPABILITY_BUNDLE_SCHEMA,
      manifest: pj(row.manifest, {}),
      instance: pj(row.instance, {}),
      files: pj(row.files, []),
      definitionCanonical: row.definitionCanonical,
      instanceCanonical: row.instanceCanonical,
      capabilityHash: row.capabilityHash,
      instanceHash: row.instanceHash,
    });
  }

  /** One packed bundle per capability DEFINITION, for the import (`uses`) path.
   *
   *  Importing a module never calls `configure()`, so the instance riding along is provenance, not
   *  configuration — any instance of the definition materializes byte-identical source. The newest
   *  instance is chosen so the surfaced instance hash tracks the most recent admitted configuration
   *  rather than an arbitrary historical one. */
  capabilityBundleForDefinition(capabilityHash: string): PackedCapabilityBundleRecord | null {
    const row = this.db.prepare(
      `SELECT instanceHash FROM capabilityInstances
        WHERE capabilityHash = ? ORDER BY createdAt DESC, instanceHash DESC LIMIT 1`,
    ).get(capabilityHash) as Row | undefined;
    return row ? this.capabilityBundleForInstance(String(row.instanceHash)) : null;
  }

  /** Every immutable instance in this KB, reconstructed as an executable packed bundle. */
  listCapabilityBundles(): PackedCapabilityBundleRecord[] {
    const rows = this.db.prepare(
      `SELECT instanceHash FROM capabilityInstances ORDER BY createdAt, instanceHash`,
    ).all() as Row[];
    return rows
      .map((row) => this.capabilityBundleForInstance(String(row.instanceHash)))
      .filter((bundle): bundle is PackedCapabilityBundleRecord => bundle !== null);
  }

  /** The capability SHELF: which immutable definitions an iteration may be shown, with the evidence
   *  the prompt line reports.
   *
   *  `datasetId` set (the shelf of a run) keeps only definitions some simulation on that dataset
   *  already used; omitted (`autosim kb capability ls` without `--dataset`) keeps every definition in
   *  the KB. Each entry carries the dataset it ORIGINATED on.
   *
   *  "Used" means a simulation whose implementation IS this definition (configure/fork/author) or
   *  that IMPORTS it (`uses`). Every simulation row was admitted, so the count is admission
   *  evidence. A `baseCapabilityHash` is deliberately NOT counted: forking a definition is lineage,
   *  not a use of its code.
   *
   *  Every stored definition with an instance is on the shelf: nothing removes one.
   *
   *  RANKING is reuse evidence, not creation order: most-used first, then most-recently-used, then
   *  newest definition, then hash for determinism. Oldest-first with a cap made the ninth capability
   *  on a dataset permanently unreachable no matter how good it was.
   *
   *  `language` filters by `manifest.runtime.language`, and the loop always passes the run's own.
   *  A runtime-language mismatch is a HARD PREFLIGHT FAILURE in the child
   *  (`simulation_runner.py`: `capability runtime language 'python' != request language 'julia'`),
   *  so an off-language definition is not a weaker option on the shelf — it is an attempt destroyed
   *  before any numerical work happens. The shelf is capped at 8 and ranked purely by reuse, and the
   *  KB is carried ACROSS runs and datasets by design, so an unfiltered shelf on a julia run in a
   *  python-majority KB could be 8/8 unusable. Omitting the option keeps every language (what
   *  `autosim inspect` wants: report the KB, do not model one run's view of it). */
  listCapabilityShelf(
    opts: { datasetId?: string; language?: string; limit?: number } = {},
  ): CapabilityShelfEntry[] {
    const usage = new Map<string, {
      datasets: Set<string>; originDatasetId: string; useCount: number; lastUsedAt: string;
    }>();
    for (const simulation of this.listSimulations()) { // createdAt ascending
      const hashes = new Set<string>();
      if (simulation.capabilityBundle) hashes.add(simulation.capabilityBundle.capabilityHash);
      for (const used of simulation.capabilityUses) hashes.add(used.capabilityHash);
      for (const hash of hashes) {
        const seen = usage.get(hash);
        if (seen) {
          seen.datasets.add(simulation.datasetId);
          seen.useCount += 1;
          seen.lastUsedAt = simulation.createdAt;
        } else {
          usage.set(hash, {
            datasets: new Set([simulation.datasetId]),
            originDatasetId: simulation.datasetId,
            useCount: 1,
            lastUsedAt: simulation.createdAt,
          });
        }
      }
    }

    const rows = this.db.prepare(
      `SELECT capabilityHash, createdAt FROM capabilities ORDER BY createdAt, capabilityHash`,
    ).all() as Row[];
    const entries: CapabilityShelfEntry[] = [];
    for (const row of rows) {
      const capabilityHash = String(row.capabilityHash);
      const used = usage.get(capabilityHash);
      if (opts.datasetId !== undefined && !used?.datasets.has(opts.datasetId)) continue;
      const bundle = this.capabilityBundleForDefinition(capabilityHash);
      if (!bundle) continue; // a definition with no instance cannot be materialized
      if (opts.language !== undefined && bundle.manifest.runtime.language !== opts.language) continue;
      entries.push({
        bundle,
        originDatasetId: used?.originDatasetId ?? null,
        useCount: used?.useCount ?? 0,
        lastUsedAt: used?.lastUsedAt ?? null,
        createdAt: String(row.createdAt),
      });
    }
    const rank = (a: CapabilityShelfEntry, b: CapabilityShelfEntry): number =>
      b.useCount - a.useCount
      || (b.lastUsedAt ?? "").localeCompare(a.lastUsedAt ?? "")
      || b.createdAt.localeCompare(a.createdAt)
      || a.bundle.capabilityHash.localeCompare(b.bundle.capabilityHash);
    return entries.sort(rank).slice(0, opts.limit ?? CAPABILITY_SHELF_LIMIT);
  }

  /** Every definition — the inspection surface behind `autosim kb capability ls`. Unranked and
   *  uncapped: this is the catalogue, not the shelf. */
  listCapabilityDefinitions(): Array<{
    capabilityHash: string; id: string; language: string; createdAt: string; instances: number;
  }> {
    const rows = this.db.prepare(
      `SELECT c.capabilityHash, c.manifest, c.createdAt,
              (SELECT count(*) FROM capabilityInstances i
                WHERE i.capabilityHash = c.capabilityHash) AS instances
         FROM capabilities c ORDER BY c.createdAt, c.capabilityHash`,
    ).all() as Row[];
    return rows.map((row) => {
      const manifest = pj<{ id?: string; runtime?: { language?: string } }>(row.manifest, {});
      return {
        capabilityHash: String(row.capabilityHash),
        id: manifest.id ?? "(unknown)",
        language: manifest.runtime?.language ?? "(unknown)",
        createdAt: String(row.createdAt),
        instances: Number(row.instances),
      };
    });
  }

  // ── simulations ────────────────────────────────────────────────────────────────

  addSimulation(input: unknown): Simulation {
    const m = Simulation.parse(input);
    if (m.capabilityBundle) this.storeCapabilityBundle(m.capabilityBundle);
    // An imported capability is stored as a first-class definition too, not merely referenced: the
    // shelf must survive independently of whichever simulation happened to import it first.
    for (const used of m.capabilityUses) this.storeCapabilityBundle(used);
    this.db
      .prepare(
        `INSERT INTO simulations
           (id, datasetId, tags, runCode, language, capabilityInstanceHash,
            capabilityUses, implementationKind, baseCapabilityHash, createdByAnalysisId, mcTier,
            metrics, metricValues, notes, createdAt)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        m.id, m.datasetId, j(m.tags), m.runCode, m.language,
        m.capabilityBundle?.instanceHash ?? null,
        j(m.capabilityUses.map((used) => used.capabilityHash)),
        m.implementationKind, m.baseCapabilityHash, m.createdByAnalysisId,
        m.mcTier, j(m.metrics), j(m.metricValues), m.notes, m.createdAt,
      );
    // Project here too, not only in updateSimulationMetrics. The loop admits a candidate with its
    // eval metrics in ONE addSimulation call (`runIteration` in discovery.ts), so the PRIMARY write
    // path never crosses the update seam. Log-only and idempotent, exactly as on the update path.
    if (Object.keys(m.metrics).length) this.projectMetricValues(m.id, m.datasetId, m.metrics);
    return m;
  }

  getSimulation(id: string): Simulation | null {
    const row = this.db.prepare(`SELECT * FROM simulations WHERE id = ?`).get(id) as Row | undefined;
    return row ? this.rowToSimulation(row) : null;
  }

  listSimulations(opts: { datasetId?: string } = {}): Simulation[] {
    const where: string[] = [];
    const params: (string | null)[] = [];
    if (opts.datasetId) { where.push("datasetId = ?"); params.push(opts.datasetId); }
    const sql = `SELECT * FROM simulations ${where.length ? "WHERE " + where.join(" AND ") : ""} ORDER BY createdAt`;
    const rows = this.db.prepare(sql).all(...params) as Row[];
    return rows.map((r) => this.rowToSimulation(r));
  }

  /** Update a simulation's free-text notes (agent annotation). */
  setSimulationNotes(id: string, notes: string): void {
    this.db.prepare(`UPDATE simulations SET notes = ? WHERE id = ?`).run(notes, id);
  }

  /** Merge scalar metrics into an existing simulation's metrics record (lineage/row intact) and
   *  optionally clear named scalars in the same DB write. The clear set supports atomic replacement
   *  of nullable metric snapshots without admitting null into the numeric metrics blob. */
  updateSimulationMetrics(
    id: string, patch: Record<string, number>, clearKeys: readonly string[] = [],
  ): void {
    const sim = this.getSimulation(id);
    if (!sim) return;
    const merged = { ...sim.metrics, ...patch };
    for (const key of clearKeys) delete merged[key];
    this.db.prepare(`UPDATE simulations SET metrics = ? WHERE id = ?`).run(j(merged), id);
    // Also project the merged flat metrics into the rich `metricValues` profile — one seam covers
    // every updateSimulationMetrics caller. LOG-ONLY + inert (nothing renders/selects on
    // metricValues until a run opts in); a no-op until the dataset's battery is seeded, so a
    // non-profile run that never seeds the battery writes nothing (byte-identical selection/prompt).
    this.projectMetricValues(id, sim.datasetId, merged);
  }

  /** Project a simulation's merged flat metrics → keyed `metricValues` over its dataset's battery, for
   *  each scored split (val=selection, test/ood=held-out). No-op if the battery is unseeded. Log-only. */
  private projectMetricValues(id: string, datasetId: string, merged: Record<string, number>): void {
    const ds = this.getDataset(datasetId);
    if (!ds || ds.metrics.length === 0) return; // inert until battery seeded (profile runs)
    const patch: Record<string, MetricValue> = {};
    for (const [split, evalPass] of [["val", "selection"], ["test", "held-out"], ["ood", "held-out"]] as const) {
      Object.assign(patch, metricValuesFromMetrics(merged, ds.metrics, split, evalPass));
    }
    if (Object.keys(patch).length) this.upsertMetricValues(id, patch);
  }

  /** Merge rich metric-profile values (keyed metric×split×eval via `metricValueKey`) into a
   *  simulation's `metricValues`. Framework-written at eval time; additive patch, mirrors
   *  `updateSimulationMetrics`. No-op if the simulation is absent. Behavior-inert (stored, not yet
   *  rendered/selected-on) until a run opts in. */
  upsertMetricValues(id: string, patch: Record<string, MetricValue>): void {
    const sim = this.getSimulation(id);
    if (!sim) return;
    const merged = { ...sim.metricValues, ...patch };
    this.db.prepare(`UPDATE simulations SET metricValues = ? WHERE id = ?`).run(j(merged), id);
  }

  /** Set (replace) a dataset's metric battery — the `dataset.metrics` registry. Used by the
   *  seed-by-type mechanism at kb-init. No-op if the dataset is absent. */
  setDatasetMetrics(datasetId: string, metrics: MetricDescriptor[]): void {
    if (!this.getDataset(datasetId)) return;
    this.db.prepare(`UPDATE datasets SET metrics = ? WHERE id = ?`).run(j(metrics), datasetId);
  }

  /** Configure (or clear, with null) the dynamics gate on selection and store it in the KB, so a
   *  later open of the file selects the same version. Touches ONLY the gate: the selection scalar
   *  is unaffected; `setSelectionPolicy` sets both at once. */
  setSelectionGate(cfg: GateConfig | null): void {
    this.selectionGate = cfg;
    if (!this.readOnly) this.setMeta(SELECTION_GATE_META, JSON.stringify(cfg));
  }

  /** Configure the run-scoped selection policy — the pluggable ranking `scalar` (lower =
   *  better) and/or the dynamics `gate`. Null clears BOTH (back to the default
   *  `objectiveScore ?? valRmse`, no gate). Absent field = unchanged. */
  setSelectionPolicy(policy: { scalar?: (metrics: Record<string, number>) => number; gate?: GateConfig } | null): void {
    if (policy === null) { this.selectionScalar = null; this.setSelectionGate(null); return; }
    if ("scalar" in policy) this.selectionScalar = policy.scalar ?? null;
    if ("gate" in policy) this.setSelectionGate(policy.gate ?? null);
  }

  /** THE selection scalar every ranking site should call (lower = better, nulls-last at
   *  Infinity). Default (no policy) = `objectiveScore ?? valRmse`; a configured policy scalar
   *  overrides it. This is the single seam where another metric replaces valRmse. */
  selectionScore(metrics: Record<string, number>): number {
    if (this.selectionScalar) return this.selectionScalar(metrics);
    return typeof metrics.objectiveScore === "number" ? metrics.objectiveScore
      : typeof metrics.valRmse === "number" ? metrics.valRmse : Infinity;
  }

  /** The rule `bestSimulation` applies, in words, for `summary.md`. */
  selectionRule(): string {
    const base = "the lowest selection score (objectiveScore, else valRmse) among the active versions " +
      "whose validation rollout stayed finite";
    if (!this.selectionGate) return base;
    return `${base}, whose valDynamicsPenalty is below ${this.selectionGate.tau} and whose codeGenuine is not 0 ` +
      "(when no version passes the last two conditions, the lowest score among all of them)";
  }

  /** Best active simulation for a dataset — the single selector (parent-choice, reported carrier,
   *  held-out-test target, and every command that reports a best version). By default the
   *  objectiveScore/valRmse argmin (nulls last). Under the dynamics gate (the run's setting, stored in
   *  the KB), prefers a MOVING carrier over a lower-RMSE frozen one. In both cases it ranks only the
   *  versions whose validation rollout stayed finite when there is one (`selection/finiteRollout.ts`):
   *  a version cut to its finite leading steps is scored on a shorter horizon, so its valRmse does not
   *  compare with a finite version's. */
  bestSimulation(datasetId: string): Simulation | null {
    return this.bestSimulationGate(datasetId)?.simulation ?? null;
  }

  /** Like `bestSimulation`, but also reports whether the dynamics gate BOUND the choice and which
   *  versions the selector skipped. `gateBound === false` means the gate was ON but no active sim
   *  passed it (all frozen / null-penalty) and the selector fell back to the ungated argmin (the
   *  frozen-carrier trap, a GENERATION problem the gate cannot fix). `true` when the gate selected a
   *  moving carrier OR when the gate is off (nothing to fall back from). `skipped` lists every active
   *  version with a lower selection score than the pick, lowest score first, with the reason it was
   *  not reported (a non-finite validation rollout, or the gate's `gateRejection`). Null only for an
   *  empty active set. */
  bestSimulationGate(
    datasetId: string,
    gateOverride?: GateConfig | null,
  ): { simulation: Simulation; gateBound: boolean; skipped: SkippedVersion[] } | null {
    const listed = this.listSimulations({ datasetId });
    if (listed.length === 0) return null;
    // Versions whose validation rollout went non-finite are ranked only when no version stayed finite,
    // so the pick of a non-empty set is never null. A KB without non-finite versions is unchanged.
    const ranked = preferFiniteRollouts(listed);
    const active = ranked.versions;
    // `gateOverride === undefined` → use the run's gate (the default). An explicit `null` forces the
    // ungated argmin; an explicit config computes a gated pick WITHOUT changing the KB's setting
    // (rollout retention computes both the objective pick and the gated pick).
    const gate = gateOverride === undefined ? this.selectionGate : gateOverride;
    let simulation: Simulation;
    let gateBound = true;
    const skipped: SkippedVersion[] = [];
    if (!gate) {
      // Gate off: the plain argmin on the (pluggable) selection scalar. `gateBound: true` = "not a frozen fallback" (there is no
      // gate to fall back from), so consumers can key on `!gateBound`.
      simulation = active.reduce((a, m) => (this.selectionScore(m.metrics) < this.selectionScore(a.metrics) ? m : a));
    } else {
      const picked = selectGated(
        active.map((m) => ({
          score: this.selectionScore(m.metrics),
          dynamicsPenalty: m.metrics.valDynamicsPenalty ?? null,
          codeGenuine: m.metrics.codeGenuine ?? null, // AND-rule input (null = unreadable source, EITHER language)
        })),
        gate,
      )!; // non-null: active.length > 0
      simulation = active[picked.index]!;
      gateBound = picked.gateBound;
      for (const { index, reason } of picked.skipped) {
        const m = active[index]!;
        skipped.push({ simulationId: m.id, score: this.selectionScore(m.metrics), reason });
      }
    }
    if (!ranked.allNonFinite) {
      const pickScore = this.selectionScore(simulation.metrics);
      for (const m of listed) {
        if (hasFiniteRollout(m.metrics)) continue;
        const score = this.selectionScore(m.metrics);
        if (!(score < pickScore)) continue;
        const total = m.metrics.valNTotalIc ?? 0;
        const finite = m.metrics.valNScoredIc ?? 0;
        skipped.push({
          simulationId: m.id, score,
          reason: `validation rollout went non-finite on ${total - finite} of ${total} cases, so its valRmse covers fewer steps`,
        });
      }
      skipped.sort((a, b) => a.score - b.score);
    }
    return { simulation, gateBound, skipped };
  }

  // ── analyses ──────────────────────────────────────────────────────────────

  addAnalysis(input: unknown): Analysis {
    const a = Analysis.parse(input);
    this.db
      .prepare(
        `INSERT INTO analyses (id, datasetId, comparedSimulationIds, code, findings, diagnostics, errorTrace, failureMode, recommendedOperator, observationIds, hypothesis, proposedChange, expectedChanges, predictionResults, producedSimulationId, createdAt)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        a.id, a.datasetId, j(a.comparedSimulationIds), a.code, a.findings, a.diagnostics,
        j(a.errorTrace), a.failureMode, a.recommendedOperator, j(a.observationIds), a.hypothesis, a.proposedChange, j(a.expectedChanges),
        j(a.predictionResults), a.producedSimulationId, a.createdAt,
      );
    return a;
  }

  getAnalysis(id: string): Analysis | null {
    const row = this.db.prepare(`SELECT * FROM analyses WHERE id = ?`).get(id) as Row | undefined;
    return row ? this.rowToAnalysis(row) : null;
  }

  listAnalyses(opts: { datasetId?: string } = {}): Analysis[] {
    const sql = opts.datasetId
      ? `SELECT * FROM analyses WHERE datasetId = ? ORDER BY createdAt`
      : `SELECT * FROM analyses ORDER BY createdAt`;
    const rows = (opts.datasetId ? this.db.prepare(sql).all(opts.datasetId) : this.db.prepare(sql).all()) as Row[];
    return rows.map((r) => this.rowToAnalysis(r));
  }

  // ── observations ───────────────────────────────────────────────────────────

  /** Idempotent by content-derived id so a cached dataset card is stored once per KB. */
  addObservation(input: unknown): Observation {
    const o = Observation.parse(input);
    this.db.prepare(
      `INSERT OR IGNORE INTO observations
       (id, datasetId, simulationId, toolName, toolVersion, scope, parameters, measurements,
        summary, applicability, artifactRefs, provenance, status, createdAt)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ).run(
      o.id, o.datasetId, o.simulationId, o.toolName, o.toolVersion, o.scope,
      j(o.parameters), j(o.measurements), o.summary, j(o.applicability),
      j(o.artifactRefs), j(o.provenance), o.status, o.createdAt,
    );
    return this.getObservation(o.id)!;
  }

  getObservation(id: string): Observation | null {
    const row = this.db.prepare(`SELECT * FROM observations WHERE id = ?`).get(id) as Row | undefined;
    return row ? this.rowToObservation(row) : null;
  }

  listObservations(opts: {
    datasetId?: string; simulationId?: string; status?: ObservationStatus;
  } = {}): Observation[] {
    const where: string[] = [];
    const params: string[] = [];
    if (opts.datasetId) { where.push("datasetId = ?"); params.push(opts.datasetId); }
    if (opts.simulationId) { where.push("simulationId = ?"); params.push(opts.simulationId); }
    if (opts.status) { where.push("status = ?"); params.push(opts.status); }
    const sql = `SELECT * FROM observations ${where.length ? "WHERE " + where.join(" AND ") : ""} ORDER BY createdAt, id`;
    return (this.db.prepare(sql).all(...params) as Row[]).map((row) => this.rowToObservation(row));
  }

  // ── calibrations ────────────────────────────────────────────────────────────

  addCalibration(input: unknown): Calibration {
    const c = Calibration.parse(input);
    this.db
      .prepare(
        `INSERT INTO calibrations (id, datasetId, code, simulationIds, findings, createdAt)
         VALUES (?, ?, ?, ?, ?, ?)`,
      )
      .run(c.id, c.datasetId, c.code, j(c.simulationIds), c.findings, c.createdAt);
    return c;
  }

  getCalibration(id: string): Calibration | null {
    const row = this.db.prepare(`SELECT * FROM calibrations WHERE id = ?`).get(id) as Row | undefined;
    return row ? this.rowToCalibration(row) : null;
  }

  listCalibrations(opts: { datasetId?: string } = {}): Calibration[] {
    const where: string[] = [];
    const params: string[] = [];
    if (opts.datasetId) { where.push("datasetId = ?"); params.push(opts.datasetId); }
    const sql = `SELECT * FROM calibrations ${where.length ? "WHERE " + where.join(" AND ") : ""} ORDER BY createdAt`;
    const rows = this.db.prepare(sql).all(...params) as Row[];
    return rows.map((r) => this.rowToCalibration(r));
  }

  private rowToCalibration(r: Row): Calibration {
    return Calibration.parse({
      id: r.id,
      datasetId: r.datasetId,
      code: r.code,
      simulationIds: pj(r.simulationIds, []),
      findings: r.findings,
      createdAt: r.createdAt,
    });
  }

  // ── journal (development log, one row per entry) ─────────────────────────────

  /** Append one journal entry. The text is cut to `JOURNAL_ENTRY_MAX_CHARS` (with a marker); the
   *  returned `overflow` is the number of characters cut. Entries are never rewritten. */
  addJournalEntry(input: {
    datasetId: string; iteration: number; datasetIteration: number; kind: JournalKind;
    attemptId?: string | null; parentId?: string | null; text: string; description?: string | null;
  }): { entry: JournalEntry; overflow: number } | null {
    if (!this.getDataset(input.datasetId)) throw new Error(`addJournalEntry: unknown dataset '${input.datasetId}'`);
    const { text, overflow } = capText(input.text.replace(/\s+/g, " "), JOURNAL_ENTRY_MAX_CHARS);
    if (!text) return null;
    const createdAt = new Date().toISOString();
    const res = this.db.prepare(
      `INSERT INTO journal (datasetId, iteration, datasetIteration, kind, attemptId, parentId, text, description, createdAt)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ).run(input.datasetId, input.iteration, input.datasetIteration, input.kind, input.attemptId ?? null,
      input.parentId ?? null, text, input.description ?? null, createdAt);
    return {
      entry: { id: Number(res.lastInsertRowid), datasetId: input.datasetId, iteration: input.iteration,
        datasetIteration: input.datasetIteration, kind: input.kind, attemptId: input.attemptId ?? null,
        parentId: input.parentId ?? null, text, description: input.description ?? null, createdAt },
      overflow,
    };
  }

  /** Journal entries in write order, optionally for one dataset. */
  listJournal(opts: { datasetId?: string } = {}): JournalEntry[] {
    const rows = (opts.datasetId
      ? this.db.prepare(`SELECT * FROM journal WHERE datasetId = ? ORDER BY id`).all(opts.datasetId)
      : this.db.prepare(`SELECT * FROM journal ORDER BY id`).all()) as Row[];
    return rows.map((r) => ({
      id: Number(r.id), datasetId: String(r.datasetId), iteration: Number(r.iteration),
      datasetIteration: Number(r.datasetIteration), kind: String(r.kind) as JournalKind,
      attemptId: (r.attemptId as string | null) ?? null, parentId: (r.parentId as string | null) ?? null,
      text: String(r.text), description: (r.description as string | null) ?? null, createdAt: String(r.createdAt),
    }));
  }

  /** The dataset's journal as prompt text: one line per entry, oldest first, each prefixed by its
   *  iteration and kind. Only the most recent entries that fit in `window` characters are shown,
   *  with a line counting the rest. Null when there is nothing to show. */
  journalText(datasetId: string, window = JOURNAL_WINDOW_CHARS): string | null {
    const lines = this.listJournal({ datasetId }).map((e) =>
      `- [iteration ${e.datasetIteration} ${e.kind}${e.parentId ? `, parent ${e.parentId}` : ""}] ${e.text}`);
    if (!lines.length) return null;
    const kept: string[] = [];
    let used = 0;
    for (let i = lines.length - 1; i >= 0; i--) {
      const cost = lines[i]!.length + 1;
      if (kept.length && used + cost > window) break;
      kept.unshift(lines[i]!.length > window ? lines[i]!.slice(0, window) : lines[i]!);
      used += cost;
    }
    const omitted = lines.length - kept.length;
    return [...(omitted ? [`(${omitted} earlier journal ${omitted === 1 ? "entry" : "entries"} not shown)`] : []), ...kept].join("\n");
  }

  // ── exploration marks (one row per attempt) ─────────────────────────────────

  upsertExplorationMark(m: Omit<ExplorationMarkRecord, "createdAt"> & { createdAt?: string }): ExplorationMarkRecord {
    const rec: ExplorationMarkRecord = { ...m, createdAt: m.createdAt ?? new Date().toISOString() };
    this.db.prepare(
      `INSERT INTO exploration_marks (attemptId, datasetId, simulationId, parentId, iteration, changeKind,
         fitEffect, createdAt, lostCause)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
       ON CONFLICT(attemptId) DO UPDATE SET simulationId = excluded.simulationId, parentId = excluded.parentId,
         changeKind = excluded.changeKind, fitEffect = excluded.fitEffect, lostCause = excluded.lostCause`,
    ).run(rec.attemptId, rec.datasetId, rec.simulationId, rec.parentId, rec.iteration, rec.changeKind,
      rec.fitEffect, rec.createdAt, rec.lostCause ?? "");
    return rec;
  }

  listExplorationMarks(opts: { datasetId?: string } = {}): ExplorationMarkRecord[] {
    const rows = (opts.datasetId
      ? this.db.prepare(`SELECT * FROM exploration_marks WHERE datasetId = ? ORDER BY iteration, createdAt`).all(opts.datasetId)
      : this.db.prepare(`SELECT * FROM exploration_marks ORDER BY iteration, createdAt`).all()) as Row[];
    return rows.map((r) => ({
      attemptId: String(r.attemptId), datasetId: String(r.datasetId),
      simulationId: r.simulationId == null ? null : String(r.simulationId),
      parentId: r.parentId == null ? null : String(r.parentId),
      iteration: Number(r.iteration), changeKind: String(r.changeKind),
      fitEffect: String(r.fitEffect), createdAt: String(r.createdAt),
      lostCause: String(r.lostCause ?? ""),
    }));
  }

  // ── lineage ───────────────────────────────────────────────────────────────

  addLineage(input: unknown): Lineage {
    const l = Lineage.parse(input);
    this.db
      .prepare(`INSERT OR REPLACE INTO lineage (childId, parentId) VALUES (?, ?)`)
      .run(l.childId, l.parentId);
    return l;
  }

  parentsOf(id: string): string[] {
    const rows = this.db.prepare(`SELECT parentId FROM lineage WHERE childId = ?`).all(id) as Row[];
    return rows.map((r) => String(r.parentId));
  }

  childrenOf(id: string): string[] {
    const rows = this.db.prepare(`SELECT childId FROM lineage WHERE parentId = ?`).all(id) as Row[];
    return rows.map((r) => String(r.childId));
  }

  // ── row mappers ────────────────────────────────────────────────────────────

  private rowToDataset(r: Row): Dataset {
    return Dataset.parse({
      id: r.id,
      accessCode: r.accessCode,
      description: r.description ?? null,
      tags: pj(r.tags, []),
      fieldNames: pj(r.fieldNames, []),
      staticFieldNames: pj(r.staticFieldNames, []),
      deadEnds: pj(r.deadEnds, []),
      discovered: pj(r.discovered, []),
      references: pj(r.refs, []),
      rubric: typeof r.rubric === "string" && r.rubric.length > 0 ? pj(r.rubric, null) : null,
      maxHorizon: typeof r.maxHorizon === "number" ? r.maxHorizon : null,
      promptContract: typeof r.promptContract === "string" && r.promptContract.length > 0 ? r.promptContract : null,
      metrics: pj(r.metrics, []),
      protocol: typeof r.protocol === "string" && r.protocol.length > 0 ? pj(r.protocol, null) : null,
      createdAt: r.createdAt,
    });
  }

  private rowToSimulation(r: Row): Simulation {
    const normalizedBundle = typeof r.capabilityInstanceHash === "string"
      ? this.capabilityBundleForInstance(r.capabilityInstanceHash)
      : null;
    return Simulation.parse({
      id: r.id,
      datasetId: r.datasetId,
      tags: pj(r.tags, []),
      runCode: r.runCode,
      language: r.language,
      capabilityBundle: normalizedBundle,
      capabilityUses: pj<string[]>(r.capabilityUses, [])
        .map((hash) => this.capabilityBundleForDefinition(hash))
        .filter((bundle): bundle is PackedCapabilityBundleRecord => bundle !== null),
      implementationKind: r.implementationKind ?? "inline",
      baseCapabilityHash: r.baseCapabilityHash ?? null,
      createdByAnalysisId: r.createdByAnalysisId ?? null,
      mcTier: r.mcTier,
      metrics: pj(r.metrics, {}),
      metricValues: pj(r.metricValues, {}),
      notes: r.notes,
      createdAt: r.createdAt,
    });
  }

  private rowToAnalysis(r: Row): Analysis {
    return Analysis.parse({
      id: r.id,
      datasetId: r.datasetId,
      comparedSimulationIds: pj(r.comparedSimulationIds, []),
      code: r.code,
      findings: r.findings,
      diagnostics: r.diagnostics ?? "",
      errorTrace: pj(r.errorTrace, {}),
      failureMode: r.failureMode ?? "unknown",
      recommendedOperator: r.recommendedOperator ?? "unknown",
      observationIds: pj(r.observationIds, []),
      hypothesis: r.hypothesis ?? "",
      proposedChange: r.proposedChange ?? "",
      expectedChanges: pj(r.expectedChanges, {}),
      predictionResults: pj(r.predictionResults, {}),
      producedSimulationId: r.producedSimulationId ?? null,
      createdAt: r.createdAt,
    });
  }

  private rowToObservation(r: Row): Observation {
    return Observation.parse({
      id: r.id,
      datasetId: r.datasetId,
      simulationId: r.simulationId ?? null,
      toolName: r.toolName,
      toolVersion: r.toolVersion,
      scope: r.scope,
      parameters: pj(r.parameters, {}),
      measurements: pj(r.measurements, {}),
      summary: r.summary,
      applicability: pj(r.applicability, { status: "invalid", reason: "missing applicability" }),
      artifactRefs: pj(r.artifactRefs, []),
      provenance: pj(r.provenance, {}),
      status: r.status,
      createdAt: r.createdAt,
    });
  }
}
