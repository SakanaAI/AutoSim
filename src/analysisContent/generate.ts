// Generation of the analysis content of a run: the math-to-code mapping and the significant
// parameters of every admitted version that lacks them, the parameter and term tracking of the run,
// and the text of its discoveries with a plain-language summary of the search, both from one reply. One function serves both entries: `autosim analyze --kb` on an
// existing knowledge base, and the run loop after each iteration (enabled by default; disable with
// `--no-analysis-content`).
//
// The generation never changes the search: it reads the KB and the trace, writes only under
// `<bundle>/analysis-content/` (hidden from the search's agent calls by the sandbox), and returns
// normally whatever the agent replies. A reply that fails its checks is repaired once
// (`runAuxCall`'s bounded repair round); a version whose generation failed twice is recorded and
// not tried again by the loop (`autosim analyze --retry-failed` tries it again).
//
// In-run options control when and how the sections are collected:
//   `fromWriteup` (`writeup.ts`): an admitted version's mapping comes from its write-up reply,
//     passes the same checks, and is stored in the same files.
//   `discoveriesWhen: "best-change"`: the discoveries text is rewritten when the best version
//     changes, after every `DISCOVERIES_EVERY_ADMITTED` new admitted versions, and at the end of a
//     dataset (`final`).
//   `calls: false` (default in-run merged mode): the run makes no separate content call. The
//     mapping comes from the write-up reply or is recorded as failed; the discoveries text comes
//     from the write-up reply (`discoveriesFromWriteup`) when that call was given the task.

import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import type { KB } from "../kb/store.js";
import {
  CALLS_FILE, CALL_RECORDS_DIR, CATEGORIES, CONTENT_DIR, DISCOVERIES_FILE, DISCOVERIES_MAX_LINES,
  DISCOVERIES_MAX_SENTENCES, DISCOVERIES_MAX_WORDS, DISCOVERIES_MIN_WORDS, MAPPINGS_DIR, MAPPING_MAX_ENTRIES,
  MAPPING_MAX_EQUATION_CHARS, MAPPING_MAX_RANGES, MAPPING_MAX_TEXT_WORDS, PLAIN_SUMMARY_FILE,
  PLAIN_SUMMARY_MAX_SENTENCES, PLAIN_SUMMARY_MAX_WORDS, PLAIN_SUMMARY_MIN_WORDS, PROVENANCE_FILE, PROVENANCE_SCHEMA,
  TRACKING_FILE, TRACKING_SCHEMA, checkMapping, checkPlainSummary, checkStoredMapping, extractJsonObject,
  sentenceCount, sha256Text, wordCount,
  type DiscoveriesWhen, type Mapping, type MappingCheck, type MappingMeasures, type TrackedValue, type Tracking,
  type TrackingParameter, type TrackingVersion,
} from "./format.js";
import { collectRunFacts, lineageOrder, type RunFacts, type VersionFacts } from "./facts.js";
import {
  buildDiscoveriesPrompt, buildDiscoveriesRepairPrompt, buildMappingPrompt, buildMappingRepairPrompt,
} from "./prompts.js";
import type { ContentCaller, ContentKind, ContentReply } from "./caller.js";
import type { ContentCallRecord } from "./usage.js";
import { splitPlainSummarySection, type WriteupDiscoveriesOutcome, type WriteupMappingOutcome } from "./writeup.js";
import { PLAIN_SUMMARY_HEADING } from "./prompts.js";
import { versionLabel, versionLabelNumbers, versionNumber } from "../util/versionIds.js";

export { analysisContentUsage, type ContentCallRecord } from "./usage.js";

/** Tracked parameters shown as axes of the parallel coordinates plot. */
const MAX_TRACKED = 8;
/** Parameters kept per version in the tracking file. */
const MAX_PER_VERSION = 12;
const STATE_FILE = "state.json";
/** Under `discoveriesWhen: "best-change"`: new admitted versions after which the text is rewritten
 *  even when the best version stayed. */
export const DISCOVERIES_EVERY_ADMITTED = 3;

export interface ContentOptions {
  kb: KB;
  bundleDir: string;
  /** The run's name in the tracking and provenance files (the run directory's name). */
  runKey: string;
  caller: ContentCaller;
  /** Map only these version ids (default: every admitted version without a valid mapping). */
  versions?: readonly string[];
  /** Try again the versions whose generation failed before. */
  retryFailed?: boolean;
  /** Write the discoveries text (default true). */
  discoveries?: boolean;
  /** The run's iteration counter (from 0, as the trace), recorded with each call; the text of
   *  `discoveries.md` names it counted from 1. */
  iteration?: number;
  /** Mapping sections extracted from write-up replies since the last pass, by version id. A
   *  version with a usable section is mapped without a separate call. */
  fromWriteup?: ReadonlyMap<string, WriteupMappingOutcome>;
  /** When the discoveries text is rewritten (default `every`: whenever its facts changed). */
  discoveriesWhen?: DiscoveriesWhen;
  /** The pass at the end of a dataset: under `best-change` the text is rewritten when its facts
   *  changed since it was written. */
  final?: boolean;
  /** When false (merged write-up mode): no separate mapping or discoveries call; only the
   *  write-up's sections are checked and stored. Default true. */
  calls?: boolean;
  /** Merged write-up mode: the discoveries section of the last write-up reply that was given the
   *  task, null or absent when none was. */
  discoveriesFromWriteup?: WriteupDiscoveriesOutcome | null;
  log?: (line: string) => void;
  now?: () => Date;
}

export interface ContentReport {
  mapped: string[];
  /** The versions of `mapped` whose mapping came from the write-up reply (no call). Absent when
   *  none did. */
  fromWriteup?: string[];
  kept: string[];
  failed: Array<{ versionId: string; problems: string[] }>;
  skipped: string[];
  /** `deferred`: the facts changed, and `best-change` keeps the text until the best version
   *  changes, more versions are admitted, or the dataset ends. */
  discoveries: "written" | "unchanged" | "deferred" | "failed" | "skipped";
  /** The plain summary, written from the same reply as the discoveries text: `written`, `failed`
   *  (missing or failed a check), or `skipped` when no discoveries reply was made. */
  plainSummary: "written" | "failed" | "skipped";
  calls: number;
  inputTokens: number;
  outputTokens: number;
  durationMs: number;
}

interface ContentState {
  /** Version id to the number of failed generations (each includes its repair round). */
  failed: Record<string, number>;
  discoveriesDigest?: string;
  callSeq: number;
  /** Producer, model and date of each mapping written by a run or `autosim analyze`; `origin:
   *  writeup` for a mapping taken from the write-up reply. */
  versions: Record<string, { generatedBy: string; model: string; date: string; origin?: "writeup" }>;
  discoveries?: {
    generatedBy: string; model: string; date: string; words: number; inputs: string[];
    /** `best-change`: the schedule and the iteration after which the text was written. */
    when?: "best-change"; iteration?: number;
    /** `writeup`: written by the write-up call (merged mode). */
    origin?: "writeup";
  };
  /** `best-change`: the versions and the best ids the written text describes. */
  discoveriesAt?: { versions: string[]; best: string[] };
  /** Producer, model, date and words of the plain summary; the iteration after which it was written. */
  plainSummary?: { generatedBy: string; model: string; date: string; words: number; iteration?: number; origin?: "writeup" };
}

/** ISO time with the local offset, minute precision (`2026-11-15T12:10+09:00`). */
export function isoLocal(date: Date): string {
  const offset = -date.getTimezoneOffset();
  const sign = offset >= 0 ? "+" : "-";
  const abs = Math.abs(offset);
  const local = new Date(date.getTime() + offset * 60_000).toISOString().slice(0, 16);
  return `${local}${sign}${String(Math.floor(abs / 60)).padStart(2, "0")}:${String(abs % 60).padStart(2, "0")}`;
}

function readJson<T>(path: string): T | null {
  try { return existsSync(path) ? (JSON.parse(readFileSync(path, "utf8")) as T) : null; } catch { return null; }
}

/** Write through a temporary file and a rename, so a reader never sees half a file. */
function writeAtomic(path: string, text: string): void {
  const tmp = `${path}.tmp-${process.pid}`;
  writeFileSync(tmp, text);
  renameSync(tmp, path);
}

/** Numeric tokens of a text whose value equals `value` within a relative 1e-4; the first such token
 *  as written in the text, or null. Used to take a fitted value from the recorded fit text. */
export function recordedNumber(value: number, text: string): number | null {
  for (const match of text.matchAll(/[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g)) {
    const token = Number(match[0]);
    if (Number.isFinite(token) && Math.abs(token - value) <= 1e-4 * Math.max(Math.abs(value), 1e-12)) return token;
  }
  return null;
}

/** The parameters of one version for the tracking file. Fitted values come from the run's fit
 *  record: `parameters()` output first, then a number of the recorded fit text equal to the
 *  agent's value. A fitted parameter without a recorded value keeps the program's starting value
 *  and is marked `valueKind: "initial"`. Recorded parameters the reply did not name are added. */
export function trackedParameters(reply: unknown, v: VersionFacts): Record<string, TrackedValue> {
  const out: Record<string, TrackedValue> = {};
  const list = Array.isArray(reply) ? reply : [];
  for (const raw of list) {
    if (!raw || typeof raw !== "object") continue;
    const p = raw as Record<string, unknown>;
    const name = typeof p.name === "string" ? p.name.trim() : "";
    const value = typeof p.value === "number" ? p.value : typeof p.value === "string" ? Number(p.value) : NaN;
    if (!name || out[name]) continue;
    const unit = typeof p.unit === "string" && p.unit.trim() ? p.unit.trim() : "unknown";
    const description = typeof p.description === "string" ? p.description.trim() : "";
    const record = v.fit.parameters[name];
    const extra = description ? { description } : {};
    if (record) {
      out[name] = { value: record.value, unit: record.unit ?? unit, fitted: true, valueKind: "recorded", ...extra };
      continue;
    }
    if (!Number.isFinite(value)) continue;
    if (p.fitted === true) {
      const fromText = v.fit.text ? recordedNumber(value, v.fit.text) : null;
      out[name] = fromText !== null
        ? { value: fromText, unit, fitted: true, valueKind: "recorded", ...extra }
        : { value, unit, fitted: true, valueKind: "initial", ...extra };
    } else {
      out[name] = { value, unit, fitted: false, ...extra };
    }
  }
  for (const [name, record] of Object.entries(v.fit.parameters)) {
    if (out[name] || Object.keys(out).length >= MAX_PER_VERSION) continue;
    out[name] = {
      value: record.value, unit: record.unit ?? "unknown", fitted: true, valueKind: "recorded",
      ...(record.description ? { description: record.description } : {}),
    };
  }
  return Object.fromEntries(Object.entries(out).slice(0, MAX_PER_VERSION));
}

/** Rebuild the run-level parts of the tracking (axes, categories, term categories) from the
 *  per-version rows and the mappings. */
export function buildTracking(runKey: string, rows: TrackingVersion[], mappings: Map<string, Mapping>, order: string[]): Tracking {
  const index = new Map(order.map((id, i) => [id, i]));
  const versions = [...rows].sort((a, b) => (index.get(a.versionId) ?? 1e9) - (index.get(b.versionId) ?? 1e9));
  const stats = new Map<string, { count: number; fitted: number; units: Map<string, number>; description: string }>();
  for (const row of versions) {
    for (const [name, p] of Object.entries(row.parameters)) {
      const s = stats.get(name) ?? { count: 0, fitted: 0, units: new Map(), description: "" };
      s.count += 1;
      if (p.fitted) s.fitted += 1;
      s.units.set(p.unit, (s.units.get(p.unit) ?? 0) + 1);
      if (!s.description && p.description) s.description = p.description;
      stats.set(name, s);
    }
  }
  const parameters: TrackingParameter[] = [...stats.entries()]
    .sort((a, b) => b[1].count - a[1].count || b[1].fitted - a[1].fitted || a[0].localeCompare(b[0]))
    .slice(0, MAX_TRACKED)
    .map(([name, s]) => ({
      name,
      unit: [...s.units.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? "unknown",
      description: s.description,
    }));
  const present = new Set(versions.flatMap((r) => r.categories));
  const termCategories: Record<string, string> = {};
  for (const id of order) {
    for (const e of mappings.get(id)?.entries ?? []) if (!(e.term in termCategories)) termCategories[e.term] = e.category;
  }
  return {
    schema: TRACKING_SCHEMA,
    runKey,
    parameters,
    categories: CATEGORIES.filter((c) => present.has(c)),
    termCategories,
    versions,
  };
}

/** The limits every discoveries text respects. */
export function discoveriesLimits(facts: RunFacts): string[] {
  return [
    "All scores in the table are on the validation split, which the search saw during selection; claim no test result.",
    ...(facts.datasets.some((d) => !d.description) ? ["The problem description was not available to the writer; do not name the physical system beyond the equations."] : []),
  ];
}

/** Read the content state of a bundle (`analysis-content/state.json`); empty when absent. */
export function readContentState(bundleDir: string): { discoveriesAt?: { versions: string[]; best: string[] } } {
  return readJson<ContentState>(join(bundleDir, CONTENT_DIR, STATE_FILE)) ?? {};
}

const escapeRegExp = (t: string): string => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** A number in a text, not part of a word or of another number (so `V3` holds none). */
const NUMBER = String.raw`(?<![\p{L}\p{N}_.])[-+]?(?:\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)`;
/** A number with a decimal part or an exponent (`0.0721`, `7.5e-6`). */
const DECIMAL = String.raw`(?<![\p{L}\p{N}_.])[-+]?(?:\d+\.\d+(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)`;
/** A score change: two numbers joined by an arrow (`0.0721 -> 0.0709`, `→`, `=>`), or two decimals
 *  joined by `to` (`0.9 to 0.4`). */
const SCORE_CHANGE = new RegExp(String.raw`${NUMBER}\s*(?:-+>|→|⟶|=>|⇒)\s*${NUMBER}|${DECIMAL}\s+to\s+${DECIMAL}`, "u");
/** Names of scores: the metric keys of the facts table and the words the table and the text use for
 *  them. Other metric keys are left out: the writer is not given their values, and a custom metric
 *  can carry the name of a physical quantity. */
const SCORE_NAMES = ["valRmse", "trainRmse", "objectiveScore", "RMSE", "score", "objective"];
/** A list line of the discoveries text: `- `, `* `, `+ ` or `1. ` at its start. */
const LIST_LINE = /^[ \t]*(?:[-*+]|\d+[.)])[ \t]+\S/;

/** Problems of a discoveries reply; empty when it can be written. The text has no heading; it opens
 *  with one or two sentences (the best version and its main mechanism), then lists at most
 *  `DISCOVERIES_MAX_LINES` lines, one version change per line with the changed mechanism in bold,
 *  and nothing after the list. It holds no score change (two numbers joined by an arrow, two decimals
 *  joined by `to`) and no number next to a score name (`SCORE_NAMES`); other numbers, such as a
 *  physical parameter value, are allowed. Versions are named
 *  `V<n>` as in the facts table; a `V<n>` that no version or rejected attempt of the run has, or a
 *  name in the earlier `s<nnn>` form, is a problem. */
export function checkDiscoveries(text: string, facts: RunFacts, bestIds: readonly string[]): string[] {
  const problems: string[] = [];
  const body = text.trim();
  if (!body) return ["the reply is empty"];
  if (body.includes("```")) problems.push("the text holds a code block; write sentences and a list only");
  // Structure: opening sentences, then the list; an indented line after a list line continues it.
  const opening: string[] = [];
  const items: string[] = [];
  let after = false;
  let heading = false;
  let table = false;
  for (const line of body.split(/\r?\n/)) {
    if (!line.trim()) continue;
    if (/^[ \t]*#{1,6}(?:[ \t]|$)/.test(line)) { heading = true; continue; }
    if (/^[ \t]*\|/.test(line)) { table = true; continue; }
    if (LIST_LINE.test(line)) { items.push(line.trim()); continue; }
    if (items.length && /^[ \t]+\S/.test(line)) { items[items.length - 1] += ` ${line.trim()}`; continue; }
    if (items.length) after = true;
    else opening.push(line.trim());
  }
  if (heading) problems.push("the text holds a heading; write no heading");
  if (table) problems.push("the text holds a table; write sentences and a list only");
  const sentences = sentenceCount(opening.join(" "));
  if (sentences === 0) problems.push("the text does not open with sentences; start with one or two sentences on the best version and its main mechanism");
  if (sentences > DISCOVERIES_MAX_SENTENCES) problems.push(`the opening has ${sentences} sentences before the list; write one or two`);
  if (items.length === 0) problems.push("the text has no list; after the opening, write one line per version change, each starting with `- `");
  if (items.length > DISCOVERIES_MAX_LINES) problems.push(`the list has ${items.length} lines; write at most ${DISCOVERIES_MAX_LINES}, one line covering consecutive steps where needed`);
  if (after) problems.push("the text goes on after the list; end the text with the list");
  const labels = [...facts.versions.map((v) => v.label), ...facts.rejected.map((r) => r.label)]
    .filter((l) => l && !/^V\d+$/.test(l)).map(escapeRegExp);
  const id = `(?:${[...labels, String.raw`V\d+`].join("|")})\\b`;
  const joined = new RegExp(String.raw`;\s*(?:\*\*|__)?${id}`);
  const onlyId = new RegExp(`^${id}$`);
  items.forEach((item, i) => {
    if (joined.test(item)) problems.push(`list line ${i + 1} joins two version changes with a semicolon; write one change per line`);
    const bold = [...item.matchAll(/\*\*([^*]+)\*\*|__([^_]+)__/g)].map((m) => (m[1] ?? m[2] ?? "").trim());
    if (!bold.some((b) => b && !onlyId.test(b))) problems.push(`list line ${i + 1} has no mechanism in bold; put the added or changed mechanism in **bold**`);
  });
  const change = SCORE_CHANGE.exec(body);
  if (change) problems.push(`the text holds a score change (${change[0]}); write no score values and no score arrows`);
  const named = `(?:${SCORE_NAMES.join("|")})`;
  const value = new RegExp(String.raw`\b${named}\b[^.\n\d]{0,25}?${NUMBER}|${NUMBER}\s*${named}\b`, "iu").exec(body);
  if (value) problems.push(`the text gives a score value (${value[0].trim()}); write no score values`);
  const words = wordCount(body);
  if (words > DISCOVERIES_MAX_WORDS) problems.push(`the text has ${words} words; write at most 200`);
  if (words < DISCOVERIES_MIN_WORDS) problems.push(`the text has ${words} words; write one or two sentences and a list of the version changes`);
  const byId = new Map(facts.versions.map((v) => [v.id, v]));
  for (const bestId of bestIds) {
    const label = byId.get(bestId)?.label ?? versionLabel(bestId);
    const n = versionNumber(bestId);
    // On a run with several datasets the label is `<dataset> V<n>`; `V<n>` alone also names it.
    const isNamed = new RegExp(`\\b${escapeRegExp(label)}\\b`).test(body) || (n !== null && new RegExp(`\\bV${n}\\b`).test(body));
    if (!isNamed) problems.push(`the text does not name the best version ${label}`);
  }
  const known = new Set([...facts.versions.map((v) => v.id), ...facts.rejected.map((r) => r.simulationId)]
    .map(versionNumber).filter((n): n is number => n !== null));
  const unknown = [...new Set(versionLabelNumbers(body).filter((n) => !known.has(n)).map((n) => `V${n}`))];
  if (unknown.length) problems.push(`the text names versions that the run does not have: ${unknown.join(", ")}`);
  const earlier = [...new Set([...body.matchAll(/\bs\d{3,}\b/g)].map((m) => m[0]))];
  if (earlier.length) problems.push(`the text names versions as ${earlier.join(", ")}; write them as in the table (V1, V2, ...)`);
  return problems;
}

/** Generate the missing analysis content of a run. Never throws for an agent-side problem. */
export async function generateAnalysisContent(opts: ContentOptions): Promise<ContentReport> {
  const now = opts.now ?? (() => new Date());
  const log = opts.log ?? (() => {});
  const dir = join(opts.bundleDir, CONTENT_DIR);
  mkdirSync(join(dir, MAPPINGS_DIR), { recursive: true });
  mkdirSync(join(dir, CALL_RECORDS_DIR), { recursive: true });
  const statePath = join(dir, STATE_FILE);
  const state: ContentState = { failed: {}, callSeq: 0, versions: {}, ...readJson<ContentState>(statePath) };
  const report: ContentReport = {
    mapped: [], kept: [], failed: [], skipped: [], discoveries: "skipped", plainSummary: "skipped",
    calls: 0, inputTokens: 0, outputTokens: 0, durationMs: 0,
  };
  const facts = collectRunFacts(opts.kb, opts.bundleDir, { runKey: opts.runKey });
  const order = lineageOrder(facts.versions);
  const mappings = new Map<string, Mapping>();
  const replies = new Map<string, unknown>();

  const record = (
    kind: ContentKind, reply: ContentReply, ok: boolean, problems: string[], versionId?: string,
    extra?: Pick<ContentCallRecord, "plainSummary" | "measures">,
  ): void => {
    state.callSeq += 1;
    const seq = state.callSeq;
    const name = `${String(seq).padStart(4, "0")}-${kind}${versionId ? `-${versionId}` : ""}`;
    writeFileSync(join(dir, CALL_RECORDS_DIR, `${name}.prompt.md`), reply.prompt);
    if (reply.repairPrompt) writeFileSync(join(dir, CALL_RECORDS_DIR, `${name}.repair.md`), reply.repairPrompt);
    writeFileSync(join(dir, CALL_RECORDS_DIR, `${name}.reply.md`), reply.text);
    const line: ContentCallRecord = {
      seq, date: isoLocal(now()), kind, ...(versionId ? { versionId } : {}),
      ...(opts.iteration !== undefined ? { iteration: opts.iteration } : {}),
      ok, failure: reply.failure, problems, attempts: reply.attempts, replySource: reply.replySource,
      inputTokens: reply.tokens?.inputTokens ?? null, outputTokens: reply.tokens?.outputTokens ?? null,
      totalTokens: reply.tokens?.totalTokens ?? null, durationMs: reply.durationMs, ...extra,
    };
    appendFileSync(join(dir, CALLS_FILE), JSON.stringify(line) + "\n");
    report.calls += 1;
    report.inputTokens += line.inputTokens ?? 0;
    report.outputTokens += line.outputTokens ?? 0;
    report.durationMs += reply.durationMs;
  };
  /** The record of a mapping taken from a write-up reply: the same files as a call's, the line
   *  marked `origin: writeup`, no tokens (the write-up call counts them), no call counted. */
  const recordWriteup = (
    handed: WriteupMappingOutcome, ok: boolean, problems: string[], versionId: string, measures?: MappingMeasures,
  ): void => {
    state.callSeq += 1;
    const seq = state.callSeq;
    const name = `${String(seq).padStart(4, "0")}-mapping-${versionId}`;
    writeFileSync(join(dir, CALL_RECORDS_DIR, `${name}.prompt.md`), handed.prompt);
    writeFileSync(join(dir, CALL_RECORDS_DIR, `${name}.reply.md`), handed.text ?? "");
    const line: ContentCallRecord = {
      seq, date: isoLocal(now()), kind: "mapping", versionId, iteration: handed.iteration,
      ok, failure: handed.text === null ? (handed.failure ?? "the write-up reply had no mapping section") : null, problems,
      attempts: handed.attempts, replySource: "writeup",
      inputTokens: null, outputTokens: null, totalTokens: null, durationMs: 0,
      origin: "writeup", attemptId: handed.attemptId, ...(measures ? { measures } : {}),
    };
    appendFileSync(join(dir, CALLS_FILE), JSON.stringify(line) + "\n");
  };

  // 1. Mappings: keep every valid file, generate the missing ones parent first.
  const wanted = opts.versions ? new Set(opts.versions) : null;
  for (const v of order) {
    const path = join(dir, MAPPINGS_DIR, `${v.id}.json`);
    const stored = readJson<Mapping>(path);
    if (stored && checkStoredMapping(stored, v.source).length === 0) {
      mappings.set(v.id, stored);
      report.kept.push(v.id);
      continue;
    }
    if (wanted && !wanted.has(v.id)) continue;
    if ((state.failed[v.id] ?? 0) > 0 && !opts.retryFailed) {
      report.skipped.push(v.id);
      continue;
    }
    // Merged write-up mode: check the write-up reply's mapping section with the same validator.
    const handed = opts.fromWriteup?.get(v.id);
    if (handed) {
      const data = handed.text !== null ? extractJsonObject(handed.text) : null;
      const result: MappingCheck = handed.text !== null
        ? checkMapping(data, { versionId: v.id, language: v.language, source: v.source })
        : { mapping: null, problems: [handed.failure ?? "the write-up reply had no mapping section"] };
      recordWriteup(handed, result.mapping !== null, result.problems, v.id, result.measures);
      if (result.mapping) {
        writeAtomic(path, JSON.stringify(result.mapping, null, 1) + "\n");
        mappings.set(v.id, result.mapping);
        replies.set(v.id, data?.parameters);
        delete state.failed[v.id];
        state.versions[v.id] = { generatedBy: opts.caller.generatedBy, model: opts.caller.model, date: isoLocal(now()), origin: "writeup" };
        report.mapped.push(v.id);
        (report.fromWriteup ??= []).push(v.id);
        continue;
      }
      if (opts.calls === false) {
        state.failed[v.id] = (state.failed[v.id] ?? 0) + 1;
        report.failed.push({ versionId: v.id, problems: result.problems });
        log(`[content] the write-up's mapping of ${v.label} was not used (${result.problems.slice(0, 3).join("; ")}); \`autosim analyze\` can write it`);
        continue;
      }
      log(`[content] the write-up's mapping of ${v.label} was not used (${result.problems.slice(0, 3).join("; ")}); the mapping call runs`);
    }
    if (opts.calls === false) {
      report.skipped.push(v.id);
      continue;
    }
    const parent = v.parentId ? facts.versions.find((p) => p.id === v.parentId) ?? null : null;
    const prompt = buildMappingPrompt({ facts, version: v, parent, parentMapping: parent ? mappings.get(parent.id) ?? null : null });
    const check = (text: string) => checkMapping(extractJsonObject(text), {
      versionId: v.id, language: v.language, source: v.source,
    });
    const reply = await opts.caller.call({
      kind: "mapping", prompt,
      usable: (text) => check(text).problems.length === 0,
      repairPrompt: (text) => buildMappingRepairPrompt(prompt, check(text).problems),
      context: { facts, version: v }, ...(opts.iteration !== undefined ? { iteration: opts.iteration } : {}),
    });
    const result: MappingCheck = reply.failure ? { mapping: null, problems: [reply.failure] } : check(reply.text);
    record("mapping", reply, result.mapping !== null, result.problems, v.id, result.measures ? { measures: result.measures } : undefined);
    if (!result.mapping) {
      state.failed[v.id] = (state.failed[v.id] ?? 0) + 1;
      report.failed.push({ versionId: v.id, problems: result.problems });
      log(`[content] mapping of ${v.label} not written: ${result.problems.slice(0, 3).join("; ")}`);
      continue;
    }
    writeAtomic(path, JSON.stringify(result.mapping, null, 1) + "\n");
    mappings.set(v.id, result.mapping);
    replies.set(v.id, extractJsonObject(reply.text)?.parameters);
    delete state.failed[v.id];
    state.versions[v.id] = { generatedBy: opts.caller.generatedBy, model: opts.caller.model, date: isoLocal(now()) };
    report.mapped.push(v.id);
  }

  // 2. Tracking: one row per mapped version; rows of earlier passes are kept.
  const trackingPath = join(dir, TRACKING_FILE);
  const previous = readJson<Tracking>(trackingPath);
  const rows = new Map<string, TrackingVersion>();
  for (const row of previous?.versions ?? []) if (mappings.has(row.versionId)) rows.set(row.versionId, row);
  for (const v of order) {
    const mapping = mappings.get(v.id);
    if (!mapping || (rows.has(v.id) && !replies.has(v.id))) continue;
    rows.set(v.id, {
      versionId: v.id,
      parameters: trackedParameters(replies.get(v.id), v),
      categories: CATEGORIES.filter((c) => mapping.entries.some((e) => e.category === c)),
      terms: mapping.entries.map((e) => e.term),
    });
  }
  if (rows.size > 0) {
    const tracking = buildTracking(opts.runKey, [...rows.values()], mappings, order.map((v) => v.id));
    writeAtomic(trackingPath, JSON.stringify(tracking, null, 1) + "\n");
  }

  /** Write the plain summary taken from a discoveries reply when it passed its checks. */
  const writePlainSummary = (text: string | null, problems: string[], at: { iteration?: number; origin?: "writeup" }): void => {
    if (text === null || problems.length > 0) {
      report.plainSummary = "failed";
      log(`[content] plain summary not written: ${problems.slice(0, 3).join("; ")}`);
      return;
    }
    const body = text.trim();
    writeAtomic(join(dir, PLAIN_SUMMARY_FILE), body + "\n");
    state.plainSummary = {
      generatedBy: opts.caller.generatedBy, model: opts.caller.model, date: isoLocal(now()), words: wordCount(body), ...at,
    };
    report.plainSummary = "written";
  };

  // 3. Discoveries: rewritten when the facts it rests on changed. The plain summary comes from the
  // same reply.
  const bestIds = facts.datasets
    .map((d) => opts.kb.bestSimulation(d.id)?.id)
    .filter((id): id is string => typeof id === "string" && facts.versions.some((v) => v.id === id));
  if (opts.discoveries !== false && facts.versions.length > 0) {
    const digest = sha256Text(JSON.stringify({
      versions: facts.versions.map((v) => [v.id, v.objective, v.parentId]),
      rejected: facts.rejected.map((r) => [r.simulationId, r.iteration]),
      best: bestIds, mapped: bestIds.filter((id) => mappings.has(id)),
    }));
    const discoveriesPath = join(dir, DISCOVERIES_FILE);
    const bestChange = opts.discoveriesWhen === "best-change";
    // `best-change`: written once there is a version, then when the best version changes, after
    // `DISCOVERIES_EVERY_ADMITTED` new admitted versions, and in the pass at the end of a dataset.
    const due = (): boolean => {
      if (!bestChange || opts.final || !existsSync(discoveriesPath) || !state.discoveriesAt) return true;
      const at = state.discoveriesAt;
      if (JSON.stringify(at.best) !== JSON.stringify(bestIds)) return true;
      const described = new Set(at.versions);
      return facts.versions.filter((v) => !described.has(v.id)).length >= DISCOVERIES_EVERY_ADMITTED;
    };
    const handed = opts.discoveriesFromWriteup ?? null;
    if (opts.calls === false) {
      // Merged write-up mode: take the discoveries section of the write-up reply when tasked.
      if (!handed) {
        report.discoveries = digest === state.discoveriesDigest && existsSync(discoveriesPath) ? "unchanged" : "skipped";
      } else {
        const text = handed.text !== null ? handed.text.trim() : null;
        const problems = text === null ? [handed.failure ?? "the write-up reply had no discoveries section"] : checkDiscoveries(text, facts, bestIds);
        const plain = handed.plainSummary ? handed.plainSummary.trim() : null;
        const plainProblems = plain === null
          ? [handed.failure ?? "the write-up reply had no plain summary section"] : checkPlainSummary(plain);
        state.callSeq += 1;
        const name = `${String(state.callSeq).padStart(4, "0")}-discoveries`;
        writeFileSync(join(dir, CALL_RECORDS_DIR, `${name}.prompt.md`), handed.prompt);
        writeFileSync(join(dir, CALL_RECORDS_DIR, `${name}.reply.md`),
          (handed.text ?? "") + (plain !== null ? `\n\n${PLAIN_SUMMARY_HEADING}\n\n${plain}\n` : ""));
        const line: ContentCallRecord = {
          seq: state.callSeq, date: isoLocal(now()), kind: "discoveries", iteration: handed.iteration,
          ok: problems.length === 0, failure: text === null ? problems[0]! : null, problems,
          attempts: handed.attempts, replySource: "writeup",
          inputTokens: null, outputTokens: null, totalTokens: null, durationMs: 0,
          origin: "writeup", attemptId: handed.attemptId,
          plainSummary: { ok: plainProblems.length === 0, problems: plainProblems },
        };
        appendFileSync(join(dir, CALLS_FILE), JSON.stringify(line) + "\n");
        writePlainSummary(plain, plainProblems, { iteration: handed.iteration, origin: "writeup" });
        if (text !== null && problems.length === 0) {
          const asOf = bestChange ? `\n_Written after iteration ${handed.iteration + 1} of the run._\n` : "";
          writeAtomic(discoveriesPath, `${text}\n${asOf}`);
          state.discoveriesDigest = digest;
          state.discoveries = {
            generatedBy: opts.caller.generatedBy, model: opts.caller.model, date: isoLocal(now()), words: wordCount(text),
            inputs: [...facts.versions.map((v) => v.id), "kb.sqlite (simulations, lineage, analyses, datasets)", "trace.jsonl (proposal, decision, eval message)", "analysis-content/mappings"],
            origin: "writeup", iteration: handed.iteration,
            ...(bestChange ? { when: "best-change" as const } : {}),
          };
          if (bestChange) state.discoveriesAt = { versions: facts.versions.map((v) => v.id), best: bestIds };
          report.discoveries = "written";
        } else {
          report.discoveries = "failed";
          log(`[content] discoveries of the write-up not written: ${problems.slice(0, 3).join("; ")}`);
        }
      }
    } else if (digest === state.discoveriesDigest && existsSync(discoveriesPath)) {
      report.discoveries = "unchanged";
    } else if (!due()) {
      report.discoveries = "deferred";
    } else {
      const limits = discoveriesLimits(facts);
      const prompt = buildDiscoveriesPrompt({ facts, bestIds, mappings, limits, ...(bestChange ? { schedule: "best-change" as const } : {}) });
      // One reply holds the discoveries text and, after it, the plain summary section.
      const check = (text: string) => checkDiscoveries(splitPlainSummarySection(text).rest, facts, bestIds);
      const checkPlain = (text: string): string[] => {
        const plain = splitPlainSummarySection(text).plainSummary;
        return plain === null ? [`the reply has no \`${PLAIN_SUMMARY_HEADING}\` section`] : checkPlainSummary(plain);
      };
      const reply = await opts.caller.call({
        kind: "discoveries", prompt,
        usable: (text) => check(text).length === 0 && checkPlain(text).length === 0,
        repairPrompt: (text) => {
          const problems = check(text);
          const plainProblems = checkPlain(text);
          const keep = problems.length === 0 ? "summary" : plainProblems.length === 0 ? "plain" : null;
          return buildDiscoveriesRepairPrompt(prompt, [...problems, ...plainProblems], keep);
        },
        context: { facts, bestIds }, ...(opts.iteration !== undefined ? { iteration: opts.iteration } : {}),
      });
      const problems = reply.failure ? [reply.failure] : check(reply.text);
      const plainProblems = reply.failure ? [reply.failure] : checkPlain(reply.text);
      record("discoveries", reply, problems.length === 0, problems, undefined,
        { plainSummary: { ok: plainProblems.length === 0, problems: plainProblems } });
      writePlainSummary(reply.failure ? null : splitPlainSummarySection(reply.text).plainSummary, plainProblems,
        opts.iteration !== undefined ? { iteration: opts.iteration } : {});
      if (problems.length === 0) {
        const text = splitPlainSummarySection(reply.text).rest.trim() + "\n";
        // `best-change`: the text can lag the run, so the file says after which iteration it was written.
        const asOf = bestChange && opts.iteration !== undefined ? `\n_Written after iteration ${opts.iteration + 1} of the run._\n` : "";
        writeAtomic(discoveriesPath, text + asOf);
        state.discoveriesDigest = digest;
        state.discoveries = {
          generatedBy: opts.caller.generatedBy, model: opts.caller.model, date: isoLocal(now()), words: wordCount(text),
          inputs: [...facts.versions.map((v) => v.id), "kb.sqlite (simulations, lineage, analyses, datasets)", "trace.jsonl (proposal, decision, eval message)", "analysis-content/mappings"],
          ...(bestChange ? { when: "best-change" as const, ...(opts.iteration !== undefined ? { iteration: opts.iteration } : {}) } : {}),
        };
        if (bestChange) state.discoveriesAt = { versions: facts.versions.map((v) => v.id), best: bestIds };
        report.discoveries = "written";
      } else {
        report.discoveries = "failed";
        log(`[content] discoveries not written: ${problems.slice(0, 3).join("; ")}`);
      }
    }
  }

  // 4. Provenance and state.
  const mapped = order.map((v) => v.id).filter((id) => mappings.has(id));
  const producers = [...new Set(mapped.map((id) => state.versions[id]?.generatedBy ?? "an earlier producer"))];
  const models = [...new Set(mapped.map((id) => state.versions[id]?.model).filter(Boolean))];
  const provenance = {
    schema: PROVENANCE_SCHEMA,
    generatedBy: producers.length === 1 ? producers[0] : producers.join(", "),
    harness: "autosim analysis-content",
    model: models.length ? models.join(", ") : opts.caller.model,
    date: isoLocal(now()),
    run: opts.runKey,
    mappedVersions: mapped,
    trackedVersions: [...rows.keys()],
    sourceSha256: Object.fromEntries(mapped.map((id) => [id, mappings.get(id)!.sourceSha256])),
    versions: Object.fromEntries(mapped.filter((id) => state.versions[id]).map((id) => [id, state.versions[id]])),
    method: "During a run, the write-up call of each admitted attempt writes the version's mapping as a section of its reply, and the run makes no separate call; `autosim analyze` makes one agent call per admitted version that has no valid mapping. Both are given the version's numbered source, the problem statement, its parent's mapping, its recorded change text and its fit record; the reply gives the entries and the significant parameters. Fitted values in parameters.json come from the run's fit record (`parameters()` output, else a number of the recorded fit text); a fitted parameter without a recorded value carries valueKind initial.",
    ...(Object.values(state.versions).some((x) => x.origin === "writeup") ? {
      methodWriteup:
        "During a run, the write-up call of an admitted attempt writes the math-to-code mapping as a section of its reply, with the version's numbered source, the problem statement, its parent's mapping and the fit record; the versions marked origin writeup have that mapping. A missing or failing section is recorded in calls.jsonl, and `autosim analyze` writes the mapping later.",
    } : {}),
    checks: `Before writing: the reply parses as JSON; it has 1 to ${MAPPING_MAX_ENTRIES} entries; every entry has a term, a category of the documented list, an equation without $ delimiters of at most ${MAPPING_MAX_EQUATION_CHARS} characters whose \\text{...} groups hold at most ${MAPPING_MAX_TEXT_WORDS} words, a description and 1 to ${MAPPING_MAX_RANGES} line ranges inside the version's source; term names are unique; sourceSha256 is the SHA-256 of the source given to the call. A failed check of a separate call triggers one repair round; a second failure, or a failed mapping section of a write-up reply, is recorded in calls.jsonl and nothing is written.`,
    ...(state.discoveries ? {
      discoveries: {
        file: DISCOVERIES_FILE, ...state.discoveries,
        checks: `No heading, table or code block; 1 to ${DISCOVERIES_MAX_SENTENCES} opening sentences, then 1 to ${DISCOVERIES_MAX_LINES} list lines and nothing after them; each list line has a mechanism in bold and joins no two version changes with a semicolon; no score change (two numbers joined by an arrow, or two decimals joined by "to") and no number next to a score name; ${DISCOVERIES_MIN_WORDS} to ${DISCOVERIES_MAX_WORDS} words; names the best version and no version the run does not have. Other numbers are not checked automatically.`,
      },
    } : {}),
    ...(state.plainSummary ? {
      plainSummary: {
        file: PLAIN_SUMMARY_FILE, ...state.plainSummary,
        checks: `At most ${PLAIN_SUMMARY_MAX_SENTENCES} sentences in one paragraph, no heading, list or table, no digit (so no number and no version name), none of the characters $ \\ \` ^ _ { } = * # |, and ${PLAIN_SUMMARY_MIN_WORDS} to ${PLAIN_SUMMARY_MAX_WORDS} words. Written from the same reply as the discoveries text.`,
      },
    } : {}),
  };
  writeAtomic(join(dir, PROVENANCE_FILE), JSON.stringify(provenance, null, 1) + "\n");
  writeAtomic(statePath, JSON.stringify(state, null, 1) + "\n");
  return report;
}
