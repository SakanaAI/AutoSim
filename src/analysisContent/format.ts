// Formats of the analysis content a run writes into `<bundle>/analysis-content/`, and the checks a
// generated file passes before it is written. The formats are the ones the analysis notebook reads
// (`docs/analysis-content.md`):
//
//   analysis-content/mappings/<version id>.json   schema autosim.math-code-mapping/v1
//   analysis-content/parameters.json              schema autosim.parameter-tracking/v1
//   analysis-content/discoveries.md               Markdown: 1 or 2 sentences, then at most 10 list lines
//   analysis-content/plain-summary.md             at most 2 plain sentences, about 15 to 65 words
//   analysis-content/provenance.json              schema autosim.analysis-content-provenance/v1
//
// `checkMapping` holds the notebook reader's own checks (ranges inside the source, entries with
// lines, the source hash) plus the stricter ones a generated file must pass (documented category,
// non-empty equation and description, the version id the framework asked for, the entry count, and
// the length checks of `mappingLengthProblems`). A file already on disk is checked only against the
// reader's checks (`checkStoredMapping`), so a valid file written before the length checks is kept.

import { createHash } from "node:crypto";

export const CONTENT_DIR = "analysis-content";
export const MAPPINGS_DIR = "mappings";
export const TRACKING_FILE = "parameters.json";
export const DISCOVERIES_FILE = "discoveries.md";
/** At most two plain sentences about the search, written in the same call as `discoveries.md`. */
export const PLAIN_SUMMARY_FILE = "plain-summary.md";
export const PROVENANCE_FILE = "provenance.json";
/** One line per generation call: kind, version, outcome, tokens, duration. */
export const CALLS_FILE = "calls.jsonl";
/** Prompts and replies of the generation calls, for audit. */
export const CALL_RECORDS_DIR = "calls";

export const MAPPING_SCHEMA = "autosim.math-code-mapping/v1";
export const TRACKING_SCHEMA = "autosim.parameter-tracking/v1";
export const PROVENANCE_SCHEMA = "autosim.analysis-content-provenance/v1";

/** When the discoveries narrative is rewritten during a run. */
export type DiscoveriesWhen = "every" | "best-change";

/** The term categories of the mapping format. A generated entry must use one of these. */
export const CATEGORIES = [
  "advection",
  "diffusion",
  "reaction",
  "forcing",
  "closure",
  "boundary condition",
  "initial condition",
  "numerical scheme",
  "fitted parameter",
  "constraint",
  "other",
] as const;
export type Category = typeof CATEGORIES[number];

/** Word bounds of the discoveries text: the format asks for at most 200 words; a reply inside
 *  these bounds is accepted, any other is repaired once and otherwise not written. */
export const DISCOVERIES_MIN_WORDS = 15;
export const DISCOVERIES_MAX_WORDS = 250;
/** List lines of the discoveries text after its opening sentences: one version change per line. */
export const DISCOVERIES_MAX_LINES = 10;
/** Sentences of the opening of the discoveries text, and of the plain summary. */
export const DISCOVERIES_MAX_SENTENCES = 2;
export const PLAIN_SUMMARY_MAX_SENTENCES = 2;
/** Word bounds of the plain summary: the format asks for 20 to 50 words in at most two sentences;
 *  a reply inside these bounds is accepted. */
export const PLAIN_SUMMARY_MIN_WORDS = 15;
export const PLAIN_SUMMARY_MAX_WORDS = 65;
/** Upper bound on entries of one mapping (the instructions ask for 3 to 12). */
export const MAPPING_MAX_ENTRIES = 14;
/** What the mapping instructions ask for: at most this many characters of LaTeX per equation, and
 *  at most this many line ranges per entry. */
export const MAPPING_ASK_EQUATION_CHARS = 300;
export const MAPPING_ASK_RANGES = 3;
/** Bounds of the length checks of a mapping, set above what the instructions ask for: an equation
 *  of at most this many characters, at most this many line ranges per entry, and at most this many
 *  words in all `\text{...}` groups of one equation. */
export const MAPPING_MAX_EQUATION_CHARS = 600;
export const MAPPING_MAX_RANGES = 4;
export const MAPPING_MAX_TEXT_WORDS = 4;

export interface MappingEntry {
  term: string;
  category: Category;
  equation: string;
  description: string;
  lines: Array<[number, number]>;
  parameters?: string[];
}

export interface MappingSymbol {
  symbol: string;
  meaning: string;
  unit?: string;
}

export interface Mapping {
  schema: typeof MAPPING_SCHEMA;
  versionId: string;
  language: string;
  sourceSha256: string;
  overview: string;
  symbols?: MappingSymbol[];
  entries: MappingEntry[];
}

export interface TrackedValue {
  value: number;
  unit: string;
  fitted: boolean;
  /** `recorded`: the run's fit record holds the value. `initial`: a fitted parameter whose fitted
   *  value the run did not record; the value is the program's starting value. Absent on a fixed
   *  value read from the source. */
  valueKind?: "recorded" | "initial";
  description?: string;
}

export interface TrackingVersion {
  versionId: string;
  parameters: Record<string, TrackedValue>;
  categories: string[];
  terms: string[];
}

export interface TrackingParameter {
  name: string;
  unit: string;
  description: string;
}

export interface Tracking {
  schema: typeof TRACKING_SCHEMA;
  runKey: string;
  parameters: TrackingParameter[];
  categories: string[];
  termCategories: Record<string, string>;
  versions: TrackingVersion[];
}

export function sha256Text(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

/** Number of lines as Python's `str.splitlines()` counts them for program text (the notebook
 *  reader counts with it): a final line break does not start a new line. */
export function lineCount(source: string): number {
  if (source.length === 0) return 0;
  const parts = source.split(/\r\n|\r|\n/);
  return /(\r\n|\r|\n)$/.test(source) ? parts.length - 1 : parts.length;
}

/** The source with 1-based line numbers, as the generation prompt shows it. */
export function numberedSource(source: string): string {
  const lines = source.split(/\r\n|\r|\n/).slice(0, lineCount(source));
  const width = String(lines.length).length;
  return lines.map((line, i) => `${String(i + 1).padStart(width)}| ${line}`).join("\n");
}

/** The JSON object of a reply: the reply itself, or the first fenced block, or the text from the
 *  first `{` to the last `}`. Null when none of these parses to an object. */
export function extractJsonObject(text: string): Record<string, unknown> | null {
  const candidates: string[] = [text.trim()];
  const fence = /```(?:json)?\s*\n([\s\S]*?)```/i.exec(text);
  if (fence) candidates.push(fence[1]!.trim());
  const first = text.indexOf("{");
  const last = text.lastIndexOf("}");
  if (first >= 0 && last > first) candidates.push(text.slice(first, last + 1));
  for (const candidate of candidates) {
    try {
      const value: unknown = JSON.parse(candidate);
      if (value && typeof value === "object" && !Array.isArray(value)) return value as Record<string, unknown>;
    } catch { /* try the next form */ }
  }
  // LaTeX in the equation strings often carries a backslash that is no JSON escape (`\ `, `\alpha`,
  // `\mathrm`): read such a backslash as a literal one. Valid escapes are left as written.
  for (const candidate of candidates) {
    const repaired = candidate.replace(/\\(\\|["\/bfnrt]|u[0-9a-fA-F]{4})|\\/g, (m, valid: string | undefined) => (valid ? m : "\\\\"));
    if (repaired === candidate) continue;
    try {
      const value: unknown = JSON.parse(repaired);
      if (value && typeof value === "object" && !Array.isArray(value)) return value as Record<string, unknown>;
    } catch { /* try the next form */ }
  }
  return null;
}

const isCategory = (value: unknown): value is Category =>
  typeof value === "string" && (CATEGORIES as readonly string[]).includes(value);

function toRanges(value: unknown, where: string, problems: string[]): Array<[number, number]> {
  const out: Array<[number, number]> = [];
  if (!Array.isArray(value)) {
    problems.push(`${where}: lines must be a list of [start, end]`);
    return out;
  }
  for (const item of value) {
    const pair = Number.isInteger(item) ? [item, item] : item;
    if (!Array.isArray(pair) || pair.length !== 2 || !pair.every((n) => Number.isInteger(n))) {
      problems.push(`${where}: line range ${JSON.stringify(item)} is not [start, end]`);
      continue;
    }
    const [start, end] = pair as [number, number];
    if (start < 1 || end < start) {
      problems.push(`${where}: line range [${start}, ${end}] is empty or starts before line 1`);
      continue;
    }
    out.push([start, end]);
  }
  return out;
}

const text = (value: unknown): string => (typeof value === "string" ? value.trim() : "");

/** A `\text{...}` group of LaTeX (also `\textrm`, `\textit`, `\textbf`, `\mbox`), without nested braces. */
const TEXT_GROUP = /\\(?:text|textrm|textit|textbf|mbox)\s*\{([^{}]*)\}/g;

/** Words in all `\text{...}` groups of an equation. */
export function textWords(equation: string): number {
  let words = 0;
  for (const group of equation.matchAll(TEXT_GROUP)) {
    words += group[1]!.split(/\s+|~|\\[,;:! ]/).filter((w) => /\p{L}/u.test(w)).length;
  }
  return words;
}

/** A number of a text: digits with an optional decimal part and exponent, not after a letter, `_`
 *  or a backslash (so `x_2`, `\log10` and `V3` hold none). */
const NUMBER_TOKEN = /(?<![A-Za-z_\\])(\d+\.\d+(?:[eE][-+]?\d+)?|\d+(?:[eE][-+]?\d+)?)/g;
/** Numbers too common to say where a constant comes from. */
const COMMON_NUMBERS = new Set([0, 1, 2, 0.5]);

function numbersOf(text: string): Set<number> {
  const out = new Set<number>();
  for (const m of text.matchAll(NUMBER_TOKEN)) {
    const value = Number(Number(m[1]).toFixed(10));
    if (Number.isFinite(value) && !COMMON_NUMBERS.has(value)) out.add(value);
  }
  return out;
}

/** Measures of the entries of a mapping reply, recorded with each mapping in `calls.jsonl`. */
export interface MappingMeasures {
  entries: number;
  /** Characters of the longest equation. */
  maxEquationChars: number;
  /** Entries whose equation is longer than `MAPPING_MAX_EQUATION_CHARS`. */
  longEquations: number;
  /** Entries with more than `MAPPING_MAX_RANGES` line ranges. */
  manyRanges: number;
  /** Entries whose `\text{...}` groups hold more than `MAPPING_MAX_TEXT_WORDS` words. */
  proseEquations: number;
  /** Entries whose equation holds a number that their mapped lines do not hold (0, 1, 2 and 0.5
   *  not counted). A count only: a constant can come from a parameter table elsewhere. */
  numbersOutsideLines: number;
}

/** The measures of a mapping's entries against the version's source. */
export function measureMapping(entries: readonly MappingEntry[], source: string): MappingMeasures {
  const lines = source.split(/\r\n|\r|\n/);
  return {
    entries: entries.length,
    maxEquationChars: Math.max(0, ...entries.map((e) => e.equation.length)),
    longEquations: entries.filter((e) => e.equation.length > MAPPING_MAX_EQUATION_CHARS).length,
    manyRanges: entries.filter((e) => e.lines.length > MAPPING_MAX_RANGES).length,
    proseEquations: entries.filter((e) => textWords(e.equation) > MAPPING_MAX_TEXT_WORDS).length,
    numbersOutsideLines: entries.filter((e) => {
      const mapped = numbersOf(e.lines.map(([a, b]) => lines.slice(a - 1, b).join("\n")).join("\n"));
      return [...numbersOf(e.equation)].some((x) => !mapped.has(x));
    }).length,
  };
}

/** Problems of the length checks: an equation over `MAPPING_MAX_EQUATION_CHARS` characters, an
 *  entry with more than `MAPPING_MAX_RANGES` line ranges, `\text{...}` groups with more than
 *  `MAPPING_MAX_TEXT_WORDS` words in one equation. */
export function mappingLengthProblems(entries: readonly MappingEntry[]): string[] {
  const problems: string[] = [];
  entries.forEach((e, i) => {
    const label = `entry ${i + 1}${e.term ? ` (${e.term})` : ""}`;
    if (e.equation.length > MAPPING_MAX_EQUATION_CHARS) {
      problems.push(`${label}: the equation has ${e.equation.length} characters; write at most ${MAPPING_ASK_EQUATION_CHARS}, split the block into two entries, and leave out guards, fallbacks and constants from other lines`);
    }
    if (e.lines.length > MAPPING_MAX_RANGES) {
      problems.push(`${label}: the entry maps ${e.lines.length} line ranges; map at most ${MAPPING_ASK_RANGES}, each inside one function, or split the entry`);
    }
    const words = textWords(e.equation);
    if (words > MAPPING_MAX_TEXT_WORDS) {
      problems.push(`${label}: the \\text{...} groups of the equation hold ${words} words; use \\text only for a word or two and put the explanation in the description`);
    }
  });
  return problems;
}

export interface MappingCheck {
  mapping: Mapping | null;
  problems: string[];
  /** The measures of the reply's entries; absent when the reply holds no JSON object. */
  measures?: MappingMeasures;
}

/** Build and check the mapping of one version from the decoded reply. The framework sets
 *  `schema`, `versionId`, `language` and `sourceSha256` from what it knows; the reply supplies the
 *  overview, symbols and entries. `problems` is empty when the mapping can be written; it includes
 *  the length checks (`mappingLengthProblems`). */
export function checkMapping(
  data: Record<string, unknown> | null,
  version: { versionId: string; language: string; source: string },
): MappingCheck {
  const problems: string[] = [];
  if (data === null) return { mapping: null, problems: ["the reply holds no JSON object"] };
  const replyId = text(data.versionId);
  if (replyId && replyId !== version.versionId && !version.versionId.endsWith(`-${replyId}`)) {
    problems.push(`versionId is ${JSON.stringify(replyId)}, expected ${JSON.stringify(version.versionId)}`);
  }
  const n = lineCount(version.source);
  const rawEntries = Array.isArray(data.entries) ? data.entries : [];
  if (rawEntries.length === 0) problems.push("the mapping has no entries");
  if (rawEntries.length > MAPPING_MAX_ENTRIES) {
    problems.push(`the mapping has ${rawEntries.length} entries; at most ${MAPPING_MAX_ENTRIES} are allowed`);
  }
  const entries: MappingEntry[] = [];
  const seen = new Set<string>();
  rawEntries.forEach((raw, i) => {
    const where = `entry ${i + 1}`;
    if (!raw || typeof raw !== "object") {
      problems.push(`${where} is not an object`);
      return;
    }
    const r = raw as Record<string, unknown>;
    const term = text(r.term);
    const equation = text(r.equation);
    const description = text(r.description);
    const label = term ? `${where} (${term})` : where;
    if (!term) problems.push(`${where} has no term`);
    if (term && seen.has(term)) problems.push(`${label}: the term name is used twice`);
    seen.add(term);
    if (!equation) problems.push(`${label} has no equation`);
    if (equation.includes("$")) problems.push(`${label}: the equation must be LaTeX without $ delimiters`);
    if (!description) problems.push(`${label} has no description`);
    if (!isCategory(r.category)) {
      problems.push(`${label}: category ${JSON.stringify(r.category)} is not one of: ${CATEGORIES.join(", ")}`);
    }
    const lines = toRanges(r.lines, label, problems);
    if (lines.length === 0) problems.push(`${label} maps to no lines`);
    for (const [start, end] of lines) {
      if (end > n) problems.push(`${label}: lines ${start} to ${end} end after the last line (${n})`);
    }
    const parameters = Array.isArray(r.parameters)
      ? r.parameters.filter((p): p is string => typeof p === "string" && p.trim().length > 0).map((p) => p.trim())
      : [];
    entries.push({
      term, category: (isCategory(r.category) ? r.category : "other"), equation, description, lines,
      ...(parameters.length ? { parameters } : {}),
    });
  });
  const symbols: MappingSymbol[] = (Array.isArray(data.symbols) ? data.symbols : [])
    .filter((s): s is Record<string, unknown> => Boolean(s) && typeof s === "object")
    .map((s) => ({ symbol: text(s.symbol), meaning: text(s.meaning), ...(text(s.unit) ? { unit: text(s.unit) } : {}) }))
    .filter((s) => s.symbol && s.meaning);
  const mapping: Mapping = {
    schema: MAPPING_SCHEMA,
    versionId: version.versionId,
    language: version.language,
    sourceSha256: sha256Text(version.source),
    overview: text(data.overview),
    ...(symbols.length ? { symbols } : {}),
    entries,
  };
  if (!mapping.overview) problems.push("the mapping has no overview");
  problems.push(...mappingLengthProblems(entries));
  return { mapping: problems.length ? null : mapping, problems, measures: measureMapping(entries, version.source) };
}

/** Problems of a mapping file already on disk against the version's current source: the checks of
 *  the notebook reader (`check_mapping`). Empty means the file is valid for this source. */
export function checkStoredMapping(data: unknown, source: string): string[] {
  if (!data || typeof data !== "object") return ["the file does not hold a JSON object"];
  const m = data as Record<string, unknown>;
  const problems: string[] = [];
  if (m.schema !== MAPPING_SCHEMA) problems.push(`schema is ${JSON.stringify(m.schema)}, expected ${MAPPING_SCHEMA}`);
  if (typeof m.sourceSha256 === "string" && m.sourceSha256 && m.sourceSha256 !== sha256Text(source)) {
    problems.push("the source differs from the one the mapping was written for");
  }
  const n = lineCount(source);
  const entries = Array.isArray(m.entries) ? m.entries : [];
  if (entries.length === 0) problems.push("the mapping has no entries");
  entries.forEach((raw, i) => {
    const e = (raw ?? {}) as Record<string, unknown>;
    const local: string[] = [];
    const lines = toRanges(e.lines ?? [], `entry ${i + 1}`, local);
    problems.push(...local);
    if (!text(e.term) || !text(e.equation)) problems.push(`entry ${i + 1} needs a term and an equation`);
    if (lines.length === 0) problems.push(`entry ${i + 1} maps to no lines`);
    for (const [start, end] of lines) {
      if (end > n) problems.push(`entry ${i + 1}: lines ${start} to ${end} end after the last line (${n})`);
    }
  });
  return problems;
}

/** Words of a Markdown text, counted as whitespace-separated tokens outside Markdown markers. */
export function wordCount(markdown: string): number {
  return markdown.replace(/[#*_`>|-]+/g, " ").split(/\s+/).filter((w) => /[\p{L}\p{N}]/u.test(w)).length;
}

/** Abbreviations whose final period does not end a sentence before a capital letter (compared in
 *  lower case, without the final period). A word with an inner period (`e.g.`, `i.e.`, `U.S.`) and
 *  a single letter (an initial) are treated the same way without being listed. `etc.` is not listed:
 *  it often ends a sentence, and before a lower-case word it ends none anyway. */
const ABBREVIATIONS = new Set([
  "al", "approx", "cf", "dr", "eq", "eqs", "fig", "figs", "mr", "mrs", "ms", "prof", "resp", "st", "vs",
]);

/** Closing quotes or brackets after a sentence mark, and opening ones (or Markdown emphasis) before
 *  the first letter of a word. */
const SENTENCE_END = /([.!?]+)["'\u2019\u201d)\]*_]*$/;
const SENTENCE_START = /^[*_"'\u2018\u201c(\[]*[\p{Lu}\p{N}]/u;

/** Number of sentences of a text. A sentence ends at a word that ends with `.`, `!` or `?` (closing
 *  quotes or brackets after the mark allowed) when the text ends there or the next word starts with
 *  a capital letter or a digit. A period after an abbreviation (`e.g.`, `et al.`, `approx.`, a
 *  single initial) ends a sentence only at the end of the text, so `e.g. Rayleigh damping` and
 *  `approx. two` stay in one sentence. Words after the last sentence mark count as one sentence. */
export function sentenceCount(text: string): number {
  const words = text.trim().split(/\s+/).filter((w) => w.length > 0);
  if (words.length === 0) return 0;
  let count = 0;
  words.forEach((word, i) => {
    const mark = SENTENCE_END.exec(word);
    const next = words[i + 1];
    if (!mark) return;
    if (next !== undefined) {
      if (!SENTENCE_START.test(next)) return;
      const stem = word.slice(0, mark.index).replace(/^[*_"'\u2018\u201c(\[]+/, "");
      if (mark[1] === "." && (ABBREVIATIONS.has(stem.toLowerCase()) || stem.includes(".") || /^\p{L}$/u.test(stem))) return;
    }
    count += 1;
  });
  if (!SENTENCE_END.test(words[words.length - 1]!)) count += 1;
  return count;
}

/** Problems of a plain summary; empty when it can be written. The text is at most two plain
 *  sentences for a reader who is not a specialist: no heading, list or table, no digit (so no
 *  number and no version name such as `V3`), and none of the characters that mathematics, code or
 *  Markdown emphasis need. Variable names are not detected beyond those characters. */
export function checkPlainSummary(text: string): string[] {
  const body = text.trim();
  if (!body) return ["the plain summary is empty"];
  const problems: string[] = [];
  if (/\n[ \t]*\n/.test(body)) problems.push("the plain summary has more than one paragraph; write one or two sentences in one paragraph");
  if (/^[ \t]*(?:#|[-*+>|]\s|\d+[.)]\s)/m.test(body)) problems.push("the plain summary holds a heading, a list or a table; write one or two plain sentences");
  if (/\d/.test(body)) problems.push("the plain summary holds digits; write no numbers and no version names");
  const symbols = [...new Set(body.match(/[$\\`^_{}=*#|]/g) ?? [])];
  if (symbols.length) problems.push(`the plain summary holds the characters ${symbols.join(" ")}; write no mathematics, code, variable names or Markdown`);
  const sentences = sentenceCount(body);
  if (sentences > PLAIN_SUMMARY_MAX_SENTENCES) problems.push(`the plain summary has ${sentences} sentences; write at most ${PLAIN_SUMMARY_MAX_SENTENCES}`);
  const words = wordCount(body);
  if (words < PLAIN_SUMMARY_MIN_WORDS) problems.push(`the plain summary has ${words} words; write 20 to 50`);
  if (words > PLAIN_SUMMARY_MAX_WORDS) problems.push(`the plain summary has ${words} words; write at most 50`);
  return problems;
}
