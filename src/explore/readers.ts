// Read-only inputs of the exploration measures: the run's KB and the bundle's `trace.jsonl` and
// `attempts/`. A column the KB lacks becomes a missing input, never a default value.
//
// The loop's own exploration records are read too: the trace field `exploration` (change kind and
// fit effect per attempt) and the KB table `exploration_marks`.
//
// The KB is opened with SQLite's read-only flag and no migration. Never point this at the KB of a
// running job: copy `kb.sqlite` with its `-wal` and `-shm` files first.

import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import type { ChangeKind, ChangeLang } from "./changeKind.js";
import type { RunInput, VersionInput } from "./stats.js";
import { openReadOnlyDatabase } from "../kb/readOnly.js";
import { compareVersionIds } from "../util/versionIds.js";

const CHANGE_KINDS = new Set<string>(["identical", "parameter_only", "structural"]);

interface ExploreInputPaths {
  kb?: string;
  bundle?: string;
}

const asLang = (x: unknown): ChangeLang | null => (x === "julia" || x === "python" ? x : null);

function finiteMetrics(obj: unknown): Record<string, number> {
  const out: Record<string, number> = {};
  if (Array.isArray(obj)) {
    for (const m of obj) {
      const key = (m as { key?: unknown })?.key;
      const value = (m as { value?: unknown })?.value;
      if (typeof key === "string" && typeof value === "number" && Number.isFinite(value)) out[key] = value;
    }
  } else if (obj && typeof obj === "object") {
    for (const [k, v] of Object.entries(obj as Record<string, unknown>)) if (typeof v === "number" && Number.isFinite(v)) out[k] = v;
  }
  return out;
}

function parseJson(text: unknown): unknown {
  if (typeof text !== "string" || text.length === 0) return null;
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

interface KbVersion {
  id: string;
  datasetId: string;
  source: string;
  language: ChangeLang | null;
  metrics: Record<string, number>;
  createdAt: string;
  parentId: string | null;
}

/** One row of `exploration_marks`, the loop's per-attempt exploration record in the KB. */
interface Mark {
  attemptId: string;
  simulationId: string | null;
  changeKind: string;
  fitEffect: string;
}

interface KbRead {
  /** Dataset ids of the `datasets` table (a run that never admitted anything still lists them). */
  datasetIds: string[];
  /** Entry function of each `predict` dataset (others use `rollout`). */
  entries: Map<string, string[]>;
  /** Enabled goal metrics per dataset (KB meta `autosim.goal.<datasetId>`). */
  goals: Map<string, Array<{ name: string; direction: "lower" | "higher" | "none" }>>;
  versions: KbVersion[];
  marks: Mark[];
}

function readKb(path: string): KbRead {
  const db = openReadOnlyDatabase(path);
  try {
    const tables = new Set((db.prepare("SELECT name FROM sqlite_master WHERE type = 'table'").all() as Array<{ name: string }>).map((r) => r.name));
    if (!tables.has("simulations")) throw new Error(`${path}: no simulations table`);
    const rows = db.prepare("SELECT id, datasetId, runCode, language, metrics, createdAt FROM simulations").all() as Array<Record<string, unknown>>;
    const parents = new Map<string, string>();
    if (tables.has("lineage")) {
      for (const r of db.prepare("SELECT childId, parentId FROM lineage ORDER BY rowid").all() as Array<{ childId: string; parentId: string }>) {
        if (!parents.has(r.childId)) parents.set(r.childId, r.parentId);
      }
    }
    const versions = rows.map((r) => ({
      id: String(r.id),
      datasetId: String(r.datasetId),
      source: typeof r.runCode === "string" ? r.runCode : "",
      language: asLang(r.language),
      metrics: finiteMetrics(parseJson(r.metrics)),
      createdAt: typeof r.createdAt === "string" ? r.createdAt : "",
      parentId: parents.get(String(r.id)) ?? null,
    }));
    versions.sort((a, b) => (a.createdAt < b.createdAt ? -1 : a.createdAt > b.createdAt ? 1 : compareVersionIds(a.id, b.id)));
    let marks: Mark[] = [];
    if (tables.has("exploration_marks")) {
      marks = (db.prepare("SELECT attemptId, simulationId, changeKind, fitEffect FROM exploration_marks").all() as Array<Record<string, unknown>>)
        .map((r) => ({
          attemptId: String(r.attemptId),
          simulationId: typeof r.simulationId === "string" ? r.simulationId : null,
          changeKind: typeof r.changeKind === "string" ? r.changeKind : "",
          fitEffect: typeof r.fitEffect === "string" ? r.fitEffect : "",
        }));
    }
    const datasetIds: string[] = [];
    const entries = new Map<string, string[]>();
    if (tables.has("datasets")) {
      const dcols = new Set((db.prepare("PRAGMA table_info(datasets)").all() as Array<{ name: string }>).map((r) => r.name));
      const rows = db.prepare(`SELECT id${dcols.has("protocol") ? ", protocol" : ""} FROM datasets ORDER BY rowid`).all() as Array<Record<string, unknown>>;
      for (const r of rows) {
        datasetIds.push(String(r.id));
        const protocol = parseJson(r.protocol) as { kind?: unknown; entry?: unknown } | null;
        if (protocol?.kind === "predict") entries.set(String(r.id), [typeof protocol.entry === "string" ? protocol.entry : "predict"]);
      }
    }
    const goals = new Map<string, Array<{ name: string; direction: "lower" | "higher" | "none" }>>();
    if (tables.has("kb_meta")) {
      const rows = db.prepare("SELECT key, value FROM kb_meta WHERE key LIKE 'autosim.goal.%'").all() as Array<{ key: string; value: string }>;
      for (const r of rows) {
        const doc = parseJson(r.value) as { metrics?: Array<{ name?: unknown; direction?: unknown }> } | null;
        const list = (doc?.metrics ?? [])
          .filter((m) => typeof m.name === "string")
          .map((m) => ({
            name: m.name as string,
            direction: (m.direction === "higher" ? "higher" : m.direction === "none" ? "none" : "lower") as "lower" | "higher" | "none",
          }));
        if (list.length > 0) goals.set(String(r.key).slice("autosim.goal.".length), list);
      }
    }
    return { datasetIds, entries, goals, versions, marks };
  } finally {
    db.close();
  }
}

interface TraceAttempt {
  attemptId: string;
  datasetId: string;
  simulationId: string;
  admitted: boolean;
  parentId: string | null;
  language: ChangeLang | null;
  fit: { defined: boolean | null; executed: boolean | null; mutated: boolean | null; fromDigest?: boolean };
  changeKind: { kind: ChangeKind; fitOnly: boolean } | null;
  fitEffect: string | null;
  metrics: Record<string, number>;
}

const bool = (x: unknown): boolean | null => (typeof x === "boolean" ? x : null);

/** The fit lifecycle of a trace event. When the witness left `fitMutatedState` null and both state
 *  digests are recorded and differ, the state did change (`fromDigest`): the changed part was
 *  digestible even though a complete verdict was not. Equal digests stay null (inertness unproven). */
function fitOf(evalBlock: Record<string, unknown>): { defined: boolean | null; executed: boolean | null; mutated: boolean | null; fromDigest?: boolean } {
  const out = { defined: bool(evalBlock.fitDefined), executed: bool(evalBlock.fitExecuted), mutated: bool(evalBlock.fitMutatedState) };
  const before = evalBlock.fitStateDigestBefore;
  const after = evalBlock.fitStateDigestAfter;
  if (out.mutated === null && out.executed === true && typeof before === "string" && typeof after === "string" && before && after && before !== after) {
    return { ...out, mutated: true, fromDigest: true };
  }
  return out;
}

/** The change kind the loop recorded for an attempt, under any of the keys it has used. The loop's
 *  `fit_only` is a structural change with the fit-only flag. */
function recordedKind(ev: Record<string, unknown>): { kind: ChangeKind; fitOnly: boolean } | null {
  const candidate = ev.candidate as Record<string, unknown> | undefined;
  for (const v of [ev.changeKind, candidate?.changeKind, (ev.exploration as Record<string, unknown> | undefined)?.changeKind]) {
    const kind = typeof v === "string" ? v : (v as { kind?: unknown } | undefined)?.kind;
    if (kind === "fit_only") return { kind: "structural", fitOnly: true };
    if (typeof kind === "string" && CHANGE_KINDS.has(kind)) return { kind: kind as ChangeKind, fitOnly: false };
  }
  return null;
}

function readTrace(path: string): TraceAttempt[] {
  const out: TraceAttempt[] = [];
  for (const line of readFileSync(path, "utf8").split("\n")) {
    if (!line.trim()) continue;
    let ev: Record<string, unknown>;
    try {
      ev = JSON.parse(line) as Record<string, unknown>;
    } catch {
      continue;
    }
    if (typeof ev.attemptId !== "string" || typeof ev.datasetId !== "string") continue;
    const selection = ev.selection as { parentId?: unknown } | undefined;
    const proposal = ev.proposal as { parentSimulationIds?: unknown } | undefined;
    const declared = Array.isArray(proposal?.parentSimulationIds) ? (proposal!.parentSimulationIds as unknown[]) : [];
    const parentId = typeof selection?.parentId === "string" ? selection.parentId : typeof declared[0] === "string" ? (declared[0] as string) : null;
    const evalBlock = (ev.eval ?? {}) as Record<string, unknown>;
    out.push({
      attemptId: ev.attemptId,
      datasetId: ev.datasetId,
      simulationId: typeof ev.simulationId === "string" ? ev.simulationId : "",
      admitted: (ev.decision as { admitted?: unknown } | undefined)?.admitted === true,
      parentId,
      language: asLang(ev.language),
      fit: fitOf(evalBlock),
      changeKind: recordedKind(ev),
      fitEffect: typeof (ev.exploration as { fitEffect?: unknown } | undefined)?.fitEffect === "string"
        ? ((ev.exploration as { fitEffect: string }).fitEffect)
        : null,
      metrics: finiteMetrics(evalBlock),
    });
  }
  return out;
}

/** The candidate source of an attempt from `attempts/<attemptId>/`, when the bundle kept it. */
function attemptSource(bundle: string, attemptId: string): { source: string; language: ChangeLang } | null {
  const dir = join(bundle, "attempts", attemptId);
  for (const [file, language] of [["candidate.jl", "julia"], ["candidate.py", "python"]] as const) {
    const p = join(dir, file);
    if (existsSync(p)) return { source: readFileSync(p, "utf8"), language };
  }
  return null;
}

/** Build one `RunInput` per dataset from a KB and/or a bundle directory. */
export function loadRunInputs(paths: ExploreInputPaths): RunInput[] {
  const bundle = paths.bundle ?? (paths.kb ? dirname(paths.kb) : undefined);
  const kbPath = paths.kb ?? (bundle && existsSync(join(bundle, "kb.sqlite")) ? join(bundle, "kb.sqlite") : undefined);
  const tracePath = bundle && existsSync(join(bundle, "trace.jsonl")) ? join(bundle, "trace.jsonl") : undefined;
  if (!kbPath && !tracePath) throw new Error("exploration measures: no kb.sqlite or trace.jsonl found");

  const kb: KbRead = kbPath ? readKb(kbPath) : { datasetIds: [], entries: new Map(), goals: new Map(), versions: [], marks: [] };
  const markByAttempt = new Map(kb.marks.map((m) => [m.attemptId, m]));
  const markBySimulation = new Map(kb.marks.filter((m) => m.simulationId).map((m) => [m.simulationId!, m]));
  const asKind = (k: string | undefined): ChangeKind | null =>
    k === "fit_only" ? "structural" : k && CHANGE_KINDS.has(k) ? (k as ChangeKind) : null;
  const trace = tracePath ? readTrace(tracePath) : [];
  const datasets = [...new Set([...trace.map((t) => t.datasetId), ...kb.versions.map((v) => v.datasetId), ...kb.datasetIds])];
  const fromKb = (k: KbVersion, order: number): VersionInput => {
    const mark = markBySimulation.get(k.id);
    return {
      id: k.id, order, admitted: true, parentId: k.parentId, language: k.language, source: k.source,
      metrics: k.metrics, fit: { defined: null, executed: null, mutated: null },
      fitEffect: mark?.fitEffect || null, recordedChangeKind: asKind(mark?.changeKind), recordedFitOnly: mark?.changeKind === "fit_only",
    };
  };
  const runs: RunInput[] = [];
  for (const datasetId of datasets) {
    const kbVersions = kb.versions.filter((v) => v.datasetId === datasetId);
    const kbById = new Map(kbVersions.map((v) => [v.id, v]));
    const events = trace.filter((t) => t.datasetId === datasetId);
    const versions: VersionInput[] = [];
    const sources = [...(kbPath ? ["kb"] : []), ...(tracePath ? ["trace"] : [])];
    let usedAttempts = false;
    if (events.length > 0) {
      const covered = new Set<string>();
      events.forEach((e, order) => {
        const k = e.admitted ? kbById.get(e.simulationId) : undefined;
        const fromAttempts = bundle ? attemptSource(bundle, e.attemptId) : null;
        if (fromAttempts) usedAttempts = true;
        const id = e.admitted ? e.simulationId : e.attemptId;
        const mark = markByAttempt.get(e.attemptId);
        covered.add(id);
        versions.push({
          id,
          order,
          admitted: e.admitted,
          parentId: e.parentId ?? k?.parentId ?? null,
          language: k?.language ?? fromAttempts?.language ?? e.language,
          source: k?.source ?? fromAttempts?.source ?? null,
          metrics: k && Object.keys(k.metrics).length > 0 ? k.metrics : e.metrics,
          fit: e.fit,
          fitEffect: e.fitEffect ?? (mark?.fitEffect || null),
          recordedChangeKind: e.changeKind?.kind ?? asKind(mark?.changeKind),
          recordedFitOnly: e.changeKind ? e.changeKind.fitOnly : mark?.changeKind === "fit_only",
        });
      });
      // Admitted versions in the KB that the trace does not list (a trace cut short) follow it.
      for (const k of kbVersions) {
        if (covered.has(k.id)) continue;
        versions.push(fromKb(k, versions.length));
      }
    } else {
      kbVersions.forEach((k, order) => versions.push(fromKb(k, order)));
    }
    if (usedAttempts) sources.push("attempts");
    runs.push({
      datasetId,
      sources,
      versions,
      ...(kb.entries.has(datasetId) ? { entry: kb.entries.get(datasetId)! } : {}),
      ...(kb.goals.has(datasetId) ? { goalMetrics: kb.goals.get(datasetId)! } : {}),
      has: {
        rejectedAttempts: events.length > 0,
        fitExecution: events.some((e) => e.fit.executed !== null),
      },
    });
  }
  return runs;
}
