// The facts of a run that the analysis-content calls are given: the admitted program versions with
// their source, lineage, train and validation metrics, change texts and fit records, and the
// rejected attempts. Read from the knowledge base and the bundle's `trace.jsonl` by the framework;
// the agent never opens either file for this purpose.
//
// Split rule: the calls see the same splits as every other agent call of a run, train and
// validation. Metric keys that name the test or out-of-distribution splits are dropped here, so a
// held-out score the end-of-dataset pass wrote into the KB never reaches a prompt.

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

import type { KB } from "../kb/store.js";
import { versionLabel } from "../util/versionIds.js";

/** One fitted value from a run's fit record (`parameters()` output of the program). */
export interface FitValue {
  value: number;
  unit?: string;
  description?: string;
  fitted?: boolean;
  bounds?: [number, number];
}

export interface VersionFacts {
  id: string;
  /** `V9` for `<dataset>-v9` on a run with one dataset; `<dataset> V9` otherwise. */
  label: string;
  datasetId: string;
  language: string;
  source: string;
  parentId: string | null;
  /** The parent's label (`V4`), null without a parent. */
  parentLabel: string | null;
  createdAt: string;
  status: string;
  iteration: number | null;
  attemptId: string | null;
  /** Train and validation metrics only. */
  metrics: Record<string, number>;
  /** The selection score (`objectiveScore`, else `valRmse`); null when neither is recorded. */
  objective: number | null;
  /** The per-version summary written by the run's write-up call (`simulations.notes`). */
  summary: string;
  /** The change the modification call declared, else the analysis record's proposed change. */
  change: string;
  hypothesis: string;
  fit: {
    /** Name to value, from the trace `eval.fitParameters` of the admitted attempt. */
    parameters: Record<string, FitValue>;
    /** The text the program's `fit()` returned (`eval.fitReturn`), else the calibration findings. */
    text: string;
  };
}

export interface RejectedFacts {
  simulationId: string;
  label: string;
  datasetId: string;
  iteration: number | null;
  parentIds: string[];
  tier: string;
  message: string;
  summary: string;
}

export interface DatasetFacts {
  id: string;
  description: string | null;
  fieldNames: string[];
  deadEnds: string[];
}

export interface RunFacts {
  runKey: string;
  datasets: DatasetFacts[];
  versions: VersionFacts[];
  rejected: RejectedFacts[];
  /** `objectiveScore` when any version records it, else `valRmse`. */
  objectiveKey: string;
}

/** A metric key the agent calls may see: no test or out-of-distribution split. */
export function agentVisibleMetric(key: string): boolean {
  return !/test|ood/i.test(key);
}

const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const str = (v: unknown): string => (typeof v === "string" ? v : "");

function fitValue(raw: unknown): FitValue | null {
  if (finite(raw)) return { value: raw };
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const r = raw as Record<string, unknown>;
  if (!finite(r.value)) return null;
  const unit = str(r.unit) || str(r.units);
  const description = str(r.description) || str(r.meaning);
  const bounds = Array.isArray(r.bounds) && r.bounds.length === 2 && r.bounds.every(finite)
    ? (r.bounds as [number, number]) : undefined;
  return {
    value: r.value,
    ...(unit ? { unit } : {}),
    ...(description ? { description } : {}),
    ...(typeof r.fitted === "boolean" ? { fitted: r.fitted } : {}),
    ...(bounds ? { bounds } : {}),
  };
}

/** The numeric values of a `parameters()` record, whatever its shape: `{name: number}`,
 *  `{name: {value, unit}}`, `{parameters: [{name, value, units}]}` or `{parameters: {name: ...}}`.
 *  Entries without a finite numeric value are dropped. */
export function flattenFitParameters(record: unknown): Record<string, FitValue> {
  const out: Record<string, FitValue> = {};
  if (!record || typeof record !== "object") return out;
  const r = record as Record<string, unknown>;
  const list = r.parameters;
  if (Array.isArray(list)) {
    for (const item of list) {
      const name = item && typeof item === "object" ? str((item as Record<string, unknown>).name) : "";
      const value = fitValue(item);
      if (name && value) out[name] = value;
    }
    return out;
  }
  const map = list && typeof list === "object" ? (list as Record<string, unknown>) : r;
  for (const [name, raw] of Object.entries(map)) {
    const value = fitValue(raw);
    if (value) out[name] = value;
  }
  return out;
}

interface TraceRow {
  simulationId?: string;
  attemptId?: string;
  iteration?: number;
  datasetId?: string;
  declaredParents?: string[];
  decision?: { admitted?: boolean; tier?: string };
  eval?: Record<string, unknown>;
  proposal?: { change?: string; hypothesis?: string; parentSimulationIds?: string[] };
  summary?: { text?: string };
}

/** The rows of `trace.jsonl`; unreadable lines are skipped. */
export function readTrace(bundleDir: string): TraceRow[] {
  const path = join(bundleDir, "trace.jsonl");
  if (!existsSync(path)) return [];
  const rows: TraceRow[] = [];
  for (const line of readFileSync(path, "utf8").split("\n")) {
    if (!line.trim()) continue;
    try { rows.push(JSON.parse(line) as TraceRow); } catch { /* a torn last line */ }
  }
  return rows;
}

/** The name of a version in the analysis content: `V<n>` on a run with one dataset, and
 *  `<dataset> V<n>` on a run with several (`versionLabel`). */
export function shortLabel(id: string, singleDataset: boolean): string {
  return versionLabel(id, { datasetPrefix: !singleDataset });
}

/** Collect the facts of every admitted version of the KB. */
export function collectRunFacts(
  kb: KB, bundleDir: string, opts: { runKey: string },
): RunFacts {
  const trace = readTrace(bundleDir);
  const datasets: DatasetFacts[] = kb.listDatasets().map((d) => ({
    id: d.id,
    description: d.description ?? null,
    fieldNames: d.fieldNames ?? [],
    deadEnds: d.deadEnds ?? [],
  }));
  const sims = kb.listSimulations();
  const datasetIds = new Set(sims.map((s) => s.datasetId));
  for (const row of trace) if (row.datasetId) datasetIds.add(row.datasetId);
  const single = datasetIds.size <= 1;
  const analyses = new Map(kb.listAnalyses().filter((a) => a.producedSimulationId).map((a) => [a.producedSimulationId!, a]));
  const calibrations = kb.listCalibrations();
  const admittedRow = new Map<string, TraceRow>();
  for (const row of trace) {
    if (row.simulationId && row.decision?.admitted === true) admittedRow.set(row.simulationId, row);
  }
  const versions: VersionFacts[] = sims.map((s) => {
    const row = admittedRow.get(s.id);
    const analysis = analyses.get(s.id);
    const metrics = Object.fromEntries(
      Object.entries(s.metrics ?? {}).filter(([k, v]) => finite(v) && agentVisibleMetric(k)),
    ) as Record<string, number>;
    const objective = finite(metrics.objectiveScore) ? metrics.objectiveScore : finite(metrics.valRmse) ? metrics.valRmse : null;
    const calibrationText = calibrations
      .filter((c) => (c.simulationIds ?? []).includes(s.id))
      .map((c) => c.findings).filter(Boolean).join("\n");
    return {
      id: s.id,
      label: shortLabel(s.id, single),
      datasetId: s.datasetId,
      language: s.language,
      source: s.runCode,
      parentId: kb.parentsOf(s.id)[0] ?? null,
      parentLabel: null,
      createdAt: s.createdAt,
      status: "active",
      iteration: typeof row?.iteration === "number" ? row.iteration : null,
      attemptId: row?.attemptId ?? null,
      metrics,
      objective,
      summary: s.notes ?? "",
      change: str(row?.proposal?.change) || str(analysis?.proposedChange),
      hypothesis: str(row?.proposal?.hypothesis) || str(analysis?.hypothesis),
      fit: {
        parameters: flattenFitParameters(row?.eval?.fitParameters),
        text: str(row?.eval?.fitReturn) || calibrationText,
      },
    };
  });
  const labels = new Map(versions.map((v) => [v.id, v.label]));
  for (const v of versions) {
    if (v.parentId) v.parentLabel = labels.get(v.parentId) ?? shortLabel(v.parentId, single);
  }
  const rejected: RejectedFacts[] = trace
    .filter((row) => row.decision?.admitted === false && row.simulationId)
    .map((row) => {
      const datasetId = row.datasetId ?? "";
      return {
        simulationId: row.simulationId!,
        label: shortLabel(row.simulationId!, single),
        datasetId,
        iteration: typeof row.iteration === "number" ? row.iteration : null,
        parentIds: row.proposal?.parentSimulationIds ?? row.declaredParents ?? [],
        tier: str(row.decision?.tier),
        message: str(row.eval?.message),
        summary: str(row.summary?.text),
      };
    });
  const objectiveKey = versions.some((v) => finite(v.metrics.objectiveScore)) ? "objectiveScore" : "valRmse";
  return { runKey: opts.runKey, datasets, versions, rejected, objectiveKey };
}

/** Versions ordered so that every parent comes before its children (creation order otherwise), so
 *  a child's call can be given its parent's mapping. */
export function lineageOrder(versions: readonly VersionFacts[]): VersionFacts[] {
  const byId = new Map(versions.map((v) => [v.id, v]));
  const done = new Set<string>();
  const out: VersionFacts[] = [];
  const visit = (v: VersionFacts, depth: number): void => {
    if (done.has(v.id) || depth > versions.length) return;
    const parent = v.parentId ? byId.get(v.parentId) : undefined;
    if (parent) visit(parent, depth + 1);
    if (!done.has(v.id)) { done.add(v.id); out.push(v); }
  };
  for (const v of versions) visit(v, 0);
  return out;
}
