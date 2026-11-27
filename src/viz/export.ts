import {
  copyFileSync,
  existsSync,
  mkdtempSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  renameSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, extname, join, posix, relative, resolve } from "node:path";

import { cleanSummary } from "../analysis/summaryPrompt.js";
import { KB } from "../kb/store.js";
import { parseRunViewV1, type MediaViewV1, type RunViewV1 } from "../protocol/runView.js";
import { buildExperimentGraph } from "./graph.js";
import { collectRunMeta } from "./meta.js";
import { resolveExperiment, type Experiment } from "./experiment.js";
import { packageInfo } from "../util/pythonPlane.js";

const MIME: Record<string, MediaViewV1["mime"] | undefined> = {
  ".mp4": "video/mp4",
  ".webm": "video/webm",
  ".gif": "image/gif",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
};

function readJson(path: string): Record<string, any> {
  try {
    return JSON.parse(readFileSync(path, "utf8")) as Record<string, any>;
  } catch {
    return {};
  }
}

function walkMedia(root: string): string[] {
  if (!existsSync(root)) return [];
  const out: string[] = [];
  const walk = (dir: string) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) walk(path);
      else if (entry.isFile() && MIME[extname(entry.name).toLowerCase()]) out.push(path);
    }
  };
  walk(root);
  return out.sort();
}

function mediaFor(exp: Experiment, simulationIds: string[]): MediaViewV1[] {
  const ids = [...simulationIds].sort((a, b) => b.length - a.length);
  const recognized: Omit<MediaViewV1, "id">[] = [];
  for (const file of walkMedia(exp.vizDir)) {
    const rel = relative(exp.dir, file).split("\\").join("/");
    const name = basename(file);
    const simulationId = ids.find((id) => name === `${id}${extname(name)}` || name.startsWith(`${id}.`));
    if (!simulationId) continue;
    recognized.push({
      kind: extname(name).toLowerCase() === ".mp4" || extname(name).toLowerCase() === ".webm" ? "animation" : "image",
      path: posix.normalize(rel),
      mime: MIME[extname(name).toLowerCase()]!,
      simulationId,
    });
  }
  // Replay renders write one clip per validation trajectory as `<id>.<i>.<ext>`.
  const trajectories = new Map<string, number>();
  for (const item of recognized) {
    if (/\.\d+\.[a-z0-9]+$/i.test(basename(item.path))) {
      trajectories.set(item.simulationId, (trajectories.get(item.simulationId) ?? 0) + 1);
    }
  }
  return recognized.map((item, index) => {
    const match = /\.(\d+)\.[a-z0-9]+$/i.exec(basename(item.path));
    const total = trajectories.get(item.simulationId) ?? 0;
    const caption = match && total > 0 ? `Validation trajectory ${Number(match[1]) + 1} of ${total}` : undefined;
    return { id: `media-${String(index + 1).padStart(4, "0")}`, ...item, ...(caption ? { caption } : {}) };
  });
}

/** Raw evaluation-call replies by simulation id, from `attempts/<id>/{event.json,reply_summary.md}`.
 *  Read only to undo the loop's display cap: the trace stores the reply cut to SUMMARY_MAX_CHARS with a
 *  trailing "…", and the attempt directory keeps the reply as the agent wrote it. */
function summaryRepliesFromAttempts(dir: string): Map<string, string> {
  const out = new Map<string, string>();
  const root = join(dir, "attempts");
  if (!existsSync(root)) return out;
  for (const entry of readdirSync(root, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const event = readJson(join(root, entry.name, "event.json"));
    const reply = join(root, entry.name, "reply_summary.md");
    if (typeof event.simulationId !== "string" || !existsSync(reply)) continue;
    try {
      out.set(event.simulationId, readFileSync(reply, "utf8"));
    } catch {
      // unreadable reply: the trace text stands
    }
  }
  return out;
}

/** The full write-up when `stored` is the loop's capped form of `reply`, else `stored` unchanged.
 *  The reply gets the same cleaning as `cleanSummary` minus the cap, and is used only when it starts
 *  with the stored text, so a reply that differs (for example before de-aliasing) is never shown. */
export function uncappedSummary(stored: string, reply: string | undefined): string {
  if (reply === undefined || !stored.endsWith("…")) return stored;
  const cleaned = cleanSummary(reply, Number.POSITIVE_INFINITY);
  const stem = stored.slice(0, -1).trimEnd();
  return cleaned.length > stem.length && cleaned.startsWith(stem) ? cleaned : stored;
}

/** Evaluation-call write-ups by simulation id, read from `trace.jsonl`. The loop records each
 *  admitted candidate's summary as `summary: {text, target: "simulation"}` on that iteration's
 *  event, which is how a write-up from the evaluation call is told apart from other `notes`. */
function evaluationsFromTrace(dir: string): Map<string, { text: string; author: string | null; createdAt: string | null }> {
  const out = new Map<string, { text: string; author: string | null; createdAt: string | null }>();
  let raw = "";
  try {
    raw = readFileSync(join(dir, "trace.jsonl"), "utf8");
  } catch {
    return out;
  }
  let replies: Map<string, string> | undefined;
  for (const line of raw.split("\n")) {
    if (!line.includes('"summary"')) continue;
    let event: Record<string, any>;
    try {
      event = JSON.parse(line) as Record<string, any>;
    } catch {
      continue;
    }
    const summary = event.summary;
    if (typeof event.simulationId !== "string" || summary?.target !== "simulation") continue;
    if (typeof summary.text !== "string" || !summary.text.trim()) continue;
    let text: string = summary.text;
    if (text.endsWith("…")) {
      replies ??= summaryRepliesFromAttempts(dir);
      text = uncappedSummary(text, replies.get(event.simulationId));
    }
    out.set(event.simulationId, {
      text,
      author: typeof event.agent === "string" ? event.agent : null,
      createdAt: typeof event.ts === "string" ? event.ts : null,
    });
  }
  return out;
}

/** Headline validation metrics in display order. Per-channel RMSE follows the dataset's field order.
 *  Keys absent from `metrics` are skipped, so older bundles export a shorter list. */
const VALIDATION_METRICS: { key: string; label: string; description: string }[] = [
  { key: "valRmse", label: "Validation RMSE", description: "RMSE over the validation rollouts, all fields" },
  { key: "trainRmse", label: "Train RMSE", description: "RMSE over the training rollouts, all fields" },
  { key: "valSpectralPenalty", label: "Spectral penalty", description: "Mismatch of the spatial energy spectrum on validation rollouts" },
  { key: "valVariancePenalty", label: "Variance penalty", description: "Mismatch of the temporal variance on validation rollouts" },
  { key: "valDynamicsPenalty", label: "Dynamics penalty", description: "Mismatch of the temporal dynamics on validation rollouts" },
];

function validationMetricsFor(metrics: Record<string, number>, fieldNames: string[]): {
  key: string; label: string; value: number | null; better: "lower"; description: string; field?: string;
}[] {
  const out: ReturnType<typeof validationMetricsFor> = [];
  const push = (key: string, label: string, description: string, field?: string) => {
    if (!(key in metrics)) return;
    const value = metrics[key];
    out.push({ key, label, value: typeof value === "number" && Number.isFinite(value) ? value : null,
      better: "lower", description, ...(field !== undefined ? { field } : {}) });
  };
  const [head, ...rest] = VALIDATION_METRICS;
  push(head!.key, head!.label, head!.description);
  for (const field of fieldNames) {
    push(`valRmsePerChannel::${field}`, `Validation RMSE, ${field}`, `RMSE of the ${field} field over the validation rollouts`, field);
  }
  for (const m of rest) push(m.key, m.label, m.description);
  return out;
}

/** Display names of application datasets (`ProblemSpec.display_name`, docs/applications.md), from
 *  the seed the run bundle carries (`seed.json` beside the KB, else the path `run.json` records).
 *  Empty when the run used no application or the seed is gone. */
function applicationDisplayNames(dir: string): Record<string, string> {
  const candidates = [join(dir, "seed.json")];
  try {
    const run = JSON.parse(readFileSync(join(dir, "run.json"), "utf8")) as { seed?: { path?: unknown } };
    if (typeof run.seed?.path === "string") candidates.push(resolve(dir, run.seed.path));
  } catch { /* no run contract: only the bundle copy can name the datasets */ }
  for (const path of candidates) {
    if (!existsSync(path)) continue;
    try {
      const seed = JSON.parse(readFileSync(path, "utf8")) as { applications?: { displayNames?: unknown }[] };
      const names: Record<string, string> = {};
      for (const app of seed.applications ?? []) {
        for (const [id, name] of Object.entries((app.displayNames ?? {}) as Record<string, unknown>)) {
          if (typeof name === "string" && name) names[id] = name;
        }
      }
      return names;
    } catch {
      return {};
    }
  }
  return {};
}

/**
 * Open an isolated copy through the existing compatibility reader. This deliberately copies
 * SQLite's WAL/SHM companions when present, so committed WAL state is visible while every pragma,
 * migration, checkpoint, and sidecar creation happens only in the temporary directory.
 */
export function withIsolatedKb<T>(sourcePath: string, fn: (kb: KB) => T): T {
  const tempDir = mkdtempSync(join(tmpdir(), "autosim-run-view-"));
  const tempPath = join(tempDir, "kb.sqlite");
  try {
    const suffixes = ["", "-wal", "-shm"] as const;
    const state = () => suffixes.flatMap((suffix) => {
      const path = `${sourcePath}${suffix}`;
      if (!existsSync(path)) return [];
      const info = statSync(path, { bigint: true });
      return [[suffix, info.size.toString(), info.mtimeNs.toString()]];
    });
    let copied = false;
    for (let attempt = 0; attempt < 3 && !copied; attempt += 1) {
      const before = state();
      try {
        for (const suffix of suffixes) {
          rmSync(`${tempPath}${suffix}`, { force: true });
          if (before.some(([present]) => present === suffix)) copyFileSync(`${sourcePath}${suffix}`, `${tempPath}${suffix}`);
        }
      } catch {
        continue;
      }
      copied = JSON.stringify(state()) === JSON.stringify(before);
    }
    if (!copied) {
      throw new Error(
        `kb.sqlite changed while creating the read-only export snapshot: ${sourcePath}; ` +
        "export a completed/checkpointed bundle copy instead",
      );
    }
    const kb = new KB(tempPath);
    try {
      return fn(kb);
    } finally {
      kb.close();
    }
  } finally {
    rmSync(tempDir, { recursive: true, force: true });
  }
}

interface ExportRunViewOptions {
  includeCode?: boolean;
  generatedAt?: string;
}

export function exportRunView(pathArg: string, options: ExportRunViewOptions = {}): RunViewV1 {
  const exp = resolveExperiment(pathArg);
  const runJson = readJson(join(exp.dir, "run.json"));
  const metricsJson = readJson(join(exp.dir, "metrics.json"));
  const includeCode = options.includeCode !== false;

  return withIsolatedKb(exp.kbPath, (kb) => {
    const graph = buildExperimentGraph(kb);
    const rawSimulations = kb.listSimulations();
    const rawAnalyses = kb.listAnalyses();
    const rawCalibrations = kb.listCalibrations();
    const media = mediaFor(exp, rawSimulations.map((m) => m.id));
    const mediaBySimulation = new Map<string, string[]>();
    for (const item of media) {
      if (!item.simulationId) continue;
      const list = mediaBySimulation.get(item.simulationId) ?? [];
      list.push(item.id);
      mediaBySimulation.set(item.simulationId, list);
    }
    const graphByDataset = new Map(graph.datasets.map((d) => [d.id, d]));
    const analysesById = new Map(rawAnalyses.map((a) => [a.id, a]));
    const evaluations = evaluationsFromTrace(exp.dir);
    const fieldNamesByDataset = new Map(kb.listDatasets().map((d) => [d.id, d.fieldNames ?? []]));
    const appNames = applicationDisplayNames(exp.dir);
    const displayNames: Record<string, string> = appNames;
    const datasets = kb.listDatasets().map((d) => {
      const g = graphByDataset.get(d.id)!;
      const progress = new Map(kb.listSimulations({ datasetId: d.id }).map((m) => [m.id, m]));
      return {
        id: d.id,
        ...(displayNames[d.id] ? { displayName: displayNames[d.id] } : {}),
        description: d.description,
        // The development journal rendered as text (oldest first, one line per entry); a KB written
        // before the journal shows its free-form log as the first entry.
        notes: kb.journalText(d.id),
        tags: d.tags,
        fieldNames: d.fieldNames,
        staticFieldNames: d.staticFieldNames,
        deadEnds: d.deadEnds,
        discovered: d.discovered,
        simulationCount: g.simulations.length,
        hasDescription: g.hasDescription,
        simulations: g.simulations.map((node) => {
          const m = progress.get(node.id)!;
          return {
            ...node,
            hasAnimation: (mediaBySimulation.get(node.id) ?? []).length > 0,
            val: m.metrics.valRmse ?? null,
            train: m.metrics.trainRmse ?? null,
            test: m.metrics.testRmse ?? null,
            ood: m.metrics.oodRmse ?? null,
            varPen: m.metrics.valVariancePenalty ?? null,
            dynPen: m.metrics.valDynamicsPenalty ?? null,
            specPen: m.metrics.valSpectralPenalty ?? null,
            implementationKind: m.implementationKind,
            capabilityHash: m.capabilityBundle?.capabilityHash ?? null,
            capabilityInstanceHash: m.capabilityBundle?.instanceHash ?? null,
          };
        }),
        analysisCount: g.analysisCount,
        bestId: g.bestId,
        bestValRmse: g.bestValRmse,
        dynamicsGateBound: g.dynamicsGateBound,
      };
    });
    const generatedAt = options.generatedAt ?? new Date().toISOString();
    const experimentId = String(runJson.runId ?? basename(exp.dir));
    const view: RunViewV1 = {
      schema: "autosim.run-view/v1",
      generatedAt,
      producer: {
        version: packageInfo().version,
        ...(typeof runJson.git?.sha === "string" ? { gitSha: runJson.git.sha } : {}),
        experimentId,
        contractRevision: 3,
      },
      experiment: { name: basename(exp.dir) },
      run: {
        status: Object.keys(metricsJson).length ? "completed" : "incomplete",
        ...(typeof runJson.startedAt === "string" ? { startedAt: runJson.startedAt } : {}),
        framework: "autosim",
        datasetCount: datasets.length,
        simulationCount: rawSimulations.length,
        meta: collectRunMeta(exp.dir),
      },
      datasets,
      simulations: rawSimulations.map((m) => {
        const analysis = m.createdByAnalysisId ? analysesById.get(m.createdByAnalysisId) : undefined;
        const evaluation = evaluations.get(m.id);
        return {
          id: m.id,
          datasetId: m.datasetId,
          mcTier: m.mcTier,
          metrics: m.metrics,
          tags: m.tags,
          notes: m.notes,
          language: m.language,
          implementationKind: m.implementationKind,
          capabilityHash: m.capabilityBundle?.capabilityHash ?? null,
          capabilityInstanceHash: m.capabilityBundle?.instanceHash ?? null,
          capabilityBaseHash: m.baseCapabilityHash,
          analysisId: m.createdByAnalysisId,
          findings: analysis?.findings ?? "",
          diagnostics: analysis?.diagnostics ?? "",
          errorTrace: analysis?.errorTrace ?? {},
          ...(includeCode ? { runCode: m.runCode } : {}),
          parents: kb.parentsOf(m.id),
          mediaIds: mediaBySimulation.get(m.id) ?? [],
          ...(evaluation
            ? { evaluation: { text: evaluation.text, format: "markdown" as const, author: evaluation.author,
                createdAt: evaluation.createdAt, source: "evaluation-call" } }
            : {}),
          validationMetrics: validationMetricsFor(m.metrics, fieldNamesByDataset.get(m.datasetId) ?? []),
        };
      }),
      analyses: rawAnalyses.map((a) => ({
        id: a.id,
        datasetId: a.datasetId,
        producedSimulationId: a.producedSimulationId,
        comparedSimulationIds: a.comparedSimulationIds,
        findings: a.findings,
        diagnostics: a.diagnostics,
        errorTrace: a.errorTrace,
        failureMode: a.failureMode,
        recommendedOperator: a.recommendedOperator,
      })),
      calibrations: rawCalibrations.map((c) => ({
        id: c.id,
        datasetId: c.datasetId,
        simulationIds: c.simulationIds,
        findings: c.findings,
        code: c.code,
      })),
      facts: datasets.flatMap((d) => d.discovered.map((value) => ({ datasetId: d.id, value }))),
      media,
    };
    return parseRunViewV1(view);
  });
}

export function writeRunViewAtomic(view: RunViewV1, outputPath: string): void {
  const target = resolve(outputPath);
  mkdirSync(dirname(target), { recursive: true });
  const temp = join(dirname(target), `.${basename(target)}.${process.pid}.${Date.now()}.tmp`);
  try {
    writeFileSync(temp, `${JSON.stringify(parseRunViewV1(view), null, 2)}\n`, { flag: "wx" });
    renameSync(temp, target);
  } finally {
    if (existsSync(temp)) rmSync(temp, { force: true });
  }
}
