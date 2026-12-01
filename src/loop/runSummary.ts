// The head of a run's result: for each dataset, the reported version with the paths of its program
// and write-up in the bundle, its validation and test RMSE beside the persistence control (per scored
// channel when the dataset has more than one), the values its `fit()` found, the first lines of its
// write-up and of the newest dataset description, and why the dataset's iterations ended.
// `summary.md` starts with it and `autosim run` prints it at the end of the run.

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

import type { KB } from "../kb/store.js";
import { formatHeldOutTest, readHeldOutTest, type HeldOutTestStatus } from "./heldOutTest.js";
import type { DiscoveryResult, IterationLog } from "./types.js";

/** What the head says about one dataset. Paths are relative to the run directory. */
export interface DatasetHead {
  datasetId: string;
  simulationId: string | null;
  program: string | null;
  writeup: string | null;
  writeupText: string | null;
  valRmse: number | null;
  testRmse: number | null;
  testStatus?: HeldOutTestStatus;
  testReason?: string | null;
  testFitFallback?: boolean;
  persistenceValRmse: number | null;
  /** Validation RMSE per scored channel of the reported version, and of the persistence control.
   *  Empty when the dataset has one scored channel (the pooled value is then the channel's). */
  valRmsePerChannel: Array<{ channel: string; valRmse: number; persistence: number | null }>;
  /** The attempt record of the reported version (`attempts/<id>/event.json`), which holds the whole
   *  fitted value. */
  event: string | null;
  /** The values the reported version's `fit(train)` found: its `parameters()` result, else the
   *  `fit()` return text. Null when the version has no fit or the bundle does not record it. */
  fitted: Fitted | null;
  /** The newest dataset description written by a selection call, and the reply file that holds it. */
  description: { text: string; file: string | null; iteration: number } | null;
  iterationsUsed: number;
  iterationsBudget: number;
  solved: boolean;
}

/** The fitted values of a version, as one text, and where the whole value is recorded. */
export interface Fitted {
  /** Which of the two hooks gave the text: the `parameters()` result or the `fit()` return. */
  source: "parameters()" | "fit() return";
  text: string;
  /** True when `text` was shortened. */
  cut: boolean;
}

/** The characters of the write-up the head prints; the file holds the whole text. */
const WRITEUP_CHARS = 600;
/** The characters of the fitted values the head prints; `event.json` holds the whole value. */
const FITTED_CHARS = 800;
/** The characters of the dataset description the head prints; the reply file holds the whole text. */
const DESCRIPTION_CHARS = 400;

/** `text` cut to `max` characters at the last sentence or word end, with " ..." when it was cut. */
function shorten(text: string, max: number): { text: string; cut: boolean } {
  const flat = text.trim();
  if (flat.length <= max) return { text: flat, cut: false };
  const head = flat.slice(0, max);
  const sentence = head.lastIndexOf(". ");
  const end = sentence >= max / 2 ? sentence + 1 : head.lastIndexOf(" ") > max / 2 ? head.lastIndexOf(" ") : max;
  return { text: `${head.slice(0, end).trimEnd()} ...`, cut: true };
}

/** The fitted values of an eval record (`trace.jsonl` or `event.json` `eval`): the `parameters()`
 *  result when the candidate defines one, else the `fit()` return text. Null when neither is set. */
export function fittedOf(ev: { fitParameters?: unknown; fitReturn?: unknown } | undefined): Fitted | null {
  if (!ev) return null;
  const params = ev.fitParameters;
  if (params !== null && params !== undefined && !(typeof params === "object" && Object.keys(params).length === 0)) {
    const flat = typeof params === "object" && !Array.isArray(params)
      && Object.values(params).every((v) => v === null || typeof v !== "object");
    const text = flat
      ? Object.entries(params as Record<string, unknown>).map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`).join(", ")
      : typeof params === "string" ? params : JSON.stringify(params);
    return { source: "parameters()", ...shorten(text.replace(/\s+/g, " "), FITTED_CHARS) };
  }
  if (typeof ev.fitReturn === "string" && ev.fitReturn.trim() && ev.fitReturn.trim() !== "None") {
    return { source: "fit() return", ...shorten(ev.fitReturn.replace(/\s+/g, " "), FITTED_CHARS) };
  }
  return null;
}

/** The per-channel validation RMSE of a version beside the persistence control's, in field order of
 *  `values`. Empty for fewer than two channels. */
export function perChannel(
  values: Record<string, number> | null | undefined, persistence: Record<string, number> | null | undefined,
): DatasetHead["valRmsePerChannel"] {
  const entries = Object.entries(values ?? {}).filter(([, v]) => typeof v === "number");
  if (entries.length < 2) return [];
  return entries.map(([channel, valRmse]) => ({
    channel, valRmse, persistence: typeof persistence?.[channel] === "number" ? persistence[channel]! : null,
  }));
}

/** The per-channel values as one line: `density 19.09 (persistence 19.09), pressure 0.03189 (...)`. */
export function perChannelText(rows: DatasetHead["valRmsePerChannel"]): string {
  return rows.map((r) => `${r.channel} ${num(r.valRmse)}` +
    (r.persistence !== null ? ` (persistence ${num(r.persistence)})` : "")).join(", ");
}

/** The validation part of a progress line: pooled val RMSE beside persistence, and per channel when
 *  the dataset has more than one. Empty when the iteration has no val RMSE. */
export function iterationRmseText(l: Pick<IterationLog,
  "valRmse" | "valRmsePerChannel" | "persistenceValRmse" | "persistenceValRmsePerChannel">): string {
  if (l.valRmse === null || !Number.isFinite(l.valRmse)) return "";
  const pooled = `val RMSE ${num(l.valRmse)}` +
    (typeof l.persistenceValRmse === "number" ? ` (persistence ${num(l.persistenceValRmse)})` : "");
  const rows = perChannel(l.valRmsePerChannel, l.persistenceValRmsePerChannel);
  return rows.length ? `${pooled}; per channel: ${perChannelText(rows)}` : pooled;
}

interface DatasetTraceFacts {
  persistence?: number;
  persistencePerChannel?: Record<string, number>;
  attemptOf: Map<string, string>;
  fittedOf: Map<string, Fitted>;
}

/** The persistence control's validation RMSE (pooled and per channel), and the attempt directory and
 *  fitted values of each admitted simulation, per dataset, from the bundle's `trace.jsonl`.
 *  Unreadable lines are skipped. */
function traceFacts(dir: string): Map<string, DatasetTraceFacts> {
  const facts = new Map<string, DatasetTraceFacts>();
  const trace = join(dir, "trace.jsonl");
  if (!existsSync(trace)) return facts;
  for (const line of readFileSync(trace, "utf8").split("\n")) {
    if (!line.trim()) continue;
    let e: {
      datasetId?: unknown; simulationId?: unknown; attemptId?: unknown;
      eval?: {
        controlPersistenceValRmse?: unknown; controlPersistenceValRmsePerChannel?: unknown;
        fitParameters?: unknown; fitReturn?: unknown;
      };
      decision?: { admitted?: unknown };
    };
    try { e = JSON.parse(line); } catch { continue; }
    if (typeof e.datasetId !== "string") continue;
    const f = facts.get(e.datasetId) ?? { attemptOf: new Map<string, string>(), fittedOf: new Map<string, Fitted>() };
    facts.set(e.datasetId, f);
    const p = e.eval?.controlPersistenceValRmse;
    if (typeof p === "number" && Number.isFinite(p)) f.persistence = p;
    const pc = e.eval?.controlPersistenceValRmsePerChannel;
    if (pc && typeof pc === "object") f.persistencePerChannel = pc as Record<string, number>;
    if (e.decision?.admitted === true && typeof e.simulationId === "string" && typeof e.attemptId === "string") {
      f.attemptOf.set(e.simulationId, e.attemptId);
      const fitted = fittedOf(e.eval);
      if (fitted) f.fittedOf.set(e.simulationId, fitted);
    }
  }
  return facts;
}

/** The validation RMSE per channel of a KB simulation, from its `valRmsePerChannel::<field>` metrics. */
function metricsPerChannel(metrics: Record<string, unknown> | undefined): Record<string, number> {
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(metrics ?? {})) {
    if (k.startsWith("valRmsePerChannel::") && typeof v === "number") out[k.slice("valRmsePerChannel::".length)] = v;
  }
  return out;
}

/** The newest dataset description a selection call wrote, from the KB journal. */
function latestDescription(dir: string, kb: KB, datasetId: string): DatasetHead["description"] {
  const entry = kb.listJournal({ datasetId }).filter((e) => e.kind === "selection" && e.description?.trim()).pop();
  if (!entry?.description) return null;
  const file = entry.attemptId && existsSync(join(dir, "attempts", entry.attemptId, "reply_selection.md"))
    ? `attempts/${entry.attemptId}/reply_selection.md` : null;
  return { text: shorten(entry.description, DESCRIPTION_CHARS).text, file, iteration: entry.datasetIteration + 1 };
}

/** The head of every dataset of the run, in the order the KB lists them. */
export function datasetHeads(
  dir: string, kb: KB, result: DiscoveryResult, solvedIds: ReadonlySet<string>, iterationsBudget: number,
): DatasetHead[] {
  const facts = traceFacts(dir);
  const notRunReason = result.status && result.status !== "ok"
    ? `run stopped (${result.status}) before held-out test`
    : "held-out test not run";
  return kb.listDatasets().map((d) => {
    const best = kb.bestSimulation(d.id);
    const heldOut = readHeldOutTest(best, { notRunReason });
    const f = facts.get(d.id);
    const attempt = best ? f?.attemptOf.get(best.id) : undefined;
    const ext = best?.language === "julia" ? "jl" : "py";
    const program = attempt && existsSync(join(dir, "attempts", attempt, `candidate.${ext}`))
      ? `attempts/${attempt}/candidate.${ext}` : null;
    const writeup = attempt && existsSync(join(dir, "attempts", attempt, "reply_summary.md"))
      ? `attempts/${attempt}/reply_summary.md` : null;
    const event = attempt && existsSync(join(dir, "attempts", attempt, "event.json"))
      ? `attempts/${attempt}/event.json` : null;
    const notes = best?.notes?.trim() || null;
    return {
      datasetId: d.id,
      simulationId: best?.id ?? null,
      program,
      writeup,
      writeupText: notes && notes.length > WRITEUP_CHARS ? `${notes.slice(0, WRITEUP_CHARS).trimEnd()} ...` : notes,
      valRmse: typeof best?.metrics.valRmse === "number" ? best.metrics.valRmse : null,
      testRmse: heldOut.testRmse,
      testStatus: heldOut.status,
      testReason: heldOut.reason,
      testFitFallback: heldOut.fitFallback,
      persistenceValRmse: f?.persistence ?? null,
      valRmsePerChannel: perChannel(metricsPerChannel(best?.metrics), f?.persistencePerChannel),
      event,
      fitted: best ? f?.fittedOf.get(best.id) ?? null : null,
      description: latestDescription(dir, kb, d.id),
      iterationsUsed: result.iterations.filter((l) => l.datasetId === d.id).length,
      iterationsBudget,
      solved: solvedIds.has(d.id),
    };
  });
}

/** A metric value with four significant digits, exponent form below 1e-3 and from 1e4. */
function num(v: number | null): string {
  if (v === null || !Number.isFinite(v)) return "n/a";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e4)) return v.toExponential(3);
  return String(Number(v.toPrecision(4)));
}

/** Why the run ended, in one line. */
export function stopLine(result: Pick<DiscoveryResult, "status" | "statusDetail">): string {
  const status = result.status ?? "ok";
  if (status === "ok") return "completed";
  return `stopped (${status})${result.statusDetail ? `: ${result.statusDetail}` : ""}`;
}

/** Why one dataset's iterations ended. */
function datasetEnd(h: DatasetHead): string {
  if (h.solved) return `stopped early: solved at iteration ${h.iterationsUsed} of ${h.iterationsBudget}`;
  return `${h.iterationsUsed} of ${h.iterationsBudget} iterations`;
}

function headTestText(h: DatasetHead): string {
  if (h.testStatus) {
    return formatHeldOutTest(
      { status: h.testStatus, testRmse: h.testRmse, fitFallback: Boolean(h.testFitFallback), reason: h.testReason ?? null },
      num,
    );
  }
  return num(h.testRmse);
}

/** The head as Markdown, the first section of `summary.md`. */
export function headMarkdown(runId: string, result: DiscoveryResult, heads: readonly DatasetHead[]): string[] {
  const lines = [`# Run ${runId}`, "", `Result: ${stopLine(result)}.`, "",
    "Iterations are counted from 1 within each dataset, here and in the run log; `trace.jsonl` and the " +
    "KB count from 0.", ""];
  for (const h of heads) {
    lines.push(`## ${h.datasetId}`, "");
    lines.push(`- iterations: ${datasetEnd(h)}`);
    if (!h.simulationId) {
      lines.push("- reported version: none (no version was admitted)", "");
      continue;
    }
    lines.push(`- reported version: ${h.simulationId}`);
    lines.push(`- val RMSE ${num(h.valRmse)} (persistence ${num(h.persistenceValRmse)}), test RMSE ${headTestText(h)}`);
    if (h.valRmsePerChannel.length) lines.push(`- val RMSE per channel: ${perChannelText(h.valRmsePerChannel)}`);
    if (h.fitted) {
      lines.push(`- fitted values (${h.fitted.source}): ${h.fitted.text}` + (h.fitted.cut && h.event
        ? ` (whole value: \`eval.${h.fitted.source === "fit() return" ? "fitReturn" : "fitParameters"}\` in [${h.event}](${h.event}))` : ""));
    }
    if (h.program) lines.push(`- program: [${h.program}](${h.program})`);
    if (h.writeup) lines.push(`- write-up: [${h.writeup}](${h.writeup})`);
    if (h.writeupText) lines.push("", ...h.writeupText.split("\n").map((l) => `> ${l}`.trimEnd()));
    if (h.description) {
      lines.push("", `Latest dataset description, written by the selection call of iteration ${h.description.iteration}` +
        (h.description.file ? ` (full text: [${h.description.file}](${h.description.file}))` : "") + ":", "",
        ...h.description.text.split("\n").map((l) => `> ${l}`.trimEnd()));
    }
    lines.push("");
  }
  return lines;
}

/** The head as plain text, printed by `autosim run` at the end of the run. */
export function headText(dir: string, result: DiscoveryResult, heads: readonly DatasetHead[]): string {
  const lines = [`run ${stopLine(result)}; bundle ${dir}`];
  for (const h of heads) {
    lines.push(`${h.datasetId}: ${datasetEnd(h)}`);
    if (!h.simulationId) {
      lines.push("  reported version: none (no version was admitted)");
      continue;
    }
    lines.push(`  reported version: ${h.simulationId}, val RMSE ${num(h.valRmse)} (persistence ` +
      `${num(h.persistenceValRmse)}), test RMSE ${headTestText(h)}`);
    if (h.valRmsePerChannel.length) lines.push(`  val RMSE per channel: ${perChannelText(h.valRmsePerChannel)}`);
    if (h.fitted) lines.push(`  fitted values (${h.fitted.source}): ${h.fitted.text}`);
    if (h.program) lines.push(`  program:  ${join(dir, h.program)}`);
    if (h.writeup) lines.push(`  write-up: ${join(dir, h.writeup)}`);
    if (h.description?.file) lines.push(`  latest dataset description: ${join(dir, h.description.file)}`);
  }
  lines.push(`summary: ${join(dir, "summary.md")}`);
  return lines.join("\n") + "\n";
}
