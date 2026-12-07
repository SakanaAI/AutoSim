// Prompts of the two analysis-content calls: the math-to-code mapping of one program version (with
// its significant parameters), and the run summary (the discoveries of the run so far: one or two
// sentences and a list of the version changes) followed by a plain-language summary of the search. Each prompt is self-contained: the agent reads only what it
// is given and writes one reply file.
//
// The blocks of the mapping prompt (problem, parent mapping, fit record, reply format and rules) are
// shared with the write-up call of an admitted attempt (`writeupMappingLines`), which asks for the
// same mapping as an additional section of its reply.

import { AUX_REPLY_FILE } from "../analysis/auxCall.js";
import {
  CATEGORIES, DISCOVERIES_MAX_LINES, DISCOVERIES_MAX_WORDS, MAPPING_ASK_EQUATION_CHARS, MAPPING_ASK_RANGES,
  numberedSource, lineCount, type Mapping,
} from "./format.js";
import type { DatasetFacts, FitValue, RejectedFacts, RunFacts, VersionFacts } from "./facts.js";

/** Three significant digits; exponent notation below 1e-3 and from 1e5 (`7.51e-6`). */
export const fmt = (x: number | null | undefined): string => {
  if (x === null || x === undefined || !Number.isFinite(x)) return "not recorded";
  const a = Math.abs(x);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return x.toExponential(2).replace("e+", "e").replace(/\.?0+e/, "e");
  return Number(x.toPrecision(3)).toString();
};

const clip = (text: string, max: number): string => {
  const t = text.replace(/\s+/g, " ").trim();
  return t.length <= max ? t : `${t.slice(0, max - 3)}...`;
};

const FENCE = { julia: "julia", python: "python" } as Record<string, string>;

/** `## The problem`: the problem statement (when recorded), the channel names and the
 *  program contract in one sentence. */
export function problemBlock(dataset: Pick<DatasetFacts, "description" | "fieldNames"> | undefined, language: string): string[] {
  const out = ["## The problem", ""];
  if (dataset?.description) out.push(dataset.description.trim(), "");
  else out.push("The problem description is not given for this run.", "");
  if (dataset && dataset.fieldNames.length) out.push(`Predicted channels: ${dataset.fieldNames.join(", ")}.`);
  out.push(`The programs are written in ${language}. Each defines \`rollout\`, which advances the state from an input window, and may define \`fit(train)\`, which sets coefficients from the training split before the rollout.`, "");
  return out;
}

/** The terms of a mapping as a child's call sees them: names, categories and equations, no lines. */
export function parentMappingTerms(mapping: Mapping): Array<{ term: string; category: string; equation: string }> {
  return mapping.entries.map((e) => ({ term: e.term, category: e.category, equation: e.equation }));
}

const REUSE_RULE = `Reuse rule: for a term that this version implements as the parent does, use the parent's term name and copy its equation string exactly, character for character. Use a new term name only for a term the parent does not have. Write a different equation for a parent term only when this version's code computes something different, and then write it again from the code under the rules below; do not append the change to the parent's equation. A parent equation longer than ${MAPPING_ASK_EQUATION_CHARS} characters is rewritten under these rules even when the code is unchanged.`;

/** The parent's mapping as the child's call sees it: names, categories and equations, no lines. */
export function parentMappingBlock(parent: { label: string } | null, mapping: Mapping | null): string[] {
  if (!parent) return ["## Parent", "", "This version has no parent: it is the first version of its line.", ""];
  if (!mapping) {
    return ["## Parent", "", `The parent is \`${parent.label}\`. No mapping of the parent exists yet; choose short term names that a later version can reuse.`, ""];
  }
  return [
    `## The mapping of the parent \`${parent.label}\``,
    "",
    REUSE_RULE,
    "",
    "```json", JSON.stringify(parentMappingTerms(mapping), null, 1), "```",
    "",
  ];
}

/** `## The run's fit record of this version`: the `parameters()` values and the `fit()` text. */
export function fitBlock(fit: { parameters: Record<string, FitValue>; text: string }): string[] {
  const out = ["## The run's fit record of this version", ""];
  const names = Object.keys(fit.parameters);
  if (names.length) {
    out.push("Values the program's `parameters()` returned after `fit(train)`, as the evaluator recorded them:", "", "```json",
      JSON.stringify(fit.parameters, null, 1), "```", "");
  }
  if (fit.text.trim()) out.push("Text the program's `fit()` returned:", "", "```text", clip(fit.text, 2000), "```", "");
  if (!names.length && !fit.text.trim()) out.push("The run recorded no fit for this version.", "");
  return out;
}

/** The JSON object a mapping reply holds, as the prompts show it. */
const MAPPING_TEMPLATE = JSON.stringify({
  overview: "One or two sentences: what the program models and how it advances the state.",
  symbols: [{ symbol: "u", meaning: "first predicted channel", unit: "1" }],
  entries: [{
    term: "short name in plain words, for example fit of inflow and decay",
    category: "one of the categories listed below",
    equation: "LaTeX without dollar signs, for example u^{n+1} = u^n + \\Delta t\\, D\\, \\Delta_h u^n",
    description: "One sentence for a scientist who does not program.",
    lines: [[12, 20], [31, 31]],
    parameters: ["D"],
  }],
  parameters: [{ name: "D", value: 0.001, unit: "m^2/s", fitted: false, description: "diffusivity" }],
}, null, 1);

/** The rules of a mapping reply. `linesOf` names what the line numbers refer to, `n` is the
 *  program's line count, and `fitRecord` names where the fitted values are. */
function mappingRules(linesOf: string, n: number, fitRecord: string): string[] {
  return [
    "Rules for `entries`:",
    "",
    "- One entry per block of code that computes one quantity the forecast uses: `rollout` and the functions it calls. 3 to 12 entries; a simple program may need fewer. A longer program gets more entries, and each equation stays short. When there are more blocks than entries, map the ones that change the forecast most.",
    `- \`category\` is exactly one of: ${CATEGORIES.join(", ")}.`,
    `- \`lines\` are 1-based inclusive ranges [start, end] of ${linesOf}, between 1 and ${n}. Map the lines that compute the term, not its comments. At most ${MAPPING_ASK_RANGES} ranges per entry, each inside one function.`,
    "- The equation states what the mapped lines compute, in the order the code computes it. A formula in a comment or docstring that the code does not compute is left out. When the code takes discrete steps, write the discrete update (for example `u^{n+1} = u^n + \\Delta t\\, D\\, \\Delta_h u^n`). Write a derivative or an integral only when the code evaluates that operator; name the discretization in the description.",
    "- `fit(train)` gets one entry that names the fitted quantities and the objective, for example `\\hat\\theta = \\arg\\min_\\theta \\sum_n \\lVert \\hat y_n(\\theta) - y_n \\rVert^2`. Leave out bounds, starting values, step limits, time budgets, tie-breaks and fallbacks.",
    "- Code that only prints, logs, checks inputs or computes diagnostics gets no entry.",
    "- Leave out of the equation: interpolation and padding details, clipping bounds and small numbers that only guard against overflow or division by zero, fallback branches, array shapes and loop indices. Mention one of them in the description only when it changes the result.",
    "- Write a constant as a number only when the number appears in the mapped lines; otherwise use the name the program gives it. Do not restate a quantity that another entry defines: use its symbol.",
    `- At most ${MAPPING_ASK_EQUATION_CHARS} characters of LaTeX per equation, and no sentences inside it (\`\\text{...}\` only for a word or two). A block that needs more is two entries.`,
    "- `term` is a short name in plain words, as the card title for a reader who does not program (for example `upward advection` or `fit of inflow and decay`): words separated by spaces, no underscores and no code identifiers. Each `term` name is used once in this mapping.",
    "",
    "Rules for `parameters` (at most 8, the ones a domain scientist would recognize and that change the result):",
    "",
    "- `name` is the identifier the source uses for the value (for example `D_A` or `cfl`), plain text without LaTeX, and the same name in every version that has the parameter. Use it also in the entries' `parameters`.",
    "- `fitted` is true when `fit(train)` sets the value, false for a constant the program fixes.",
    `- For a fitted parameter, copy \`value\` from ${fitRecord} when it holds it, under the same \`name\`. When the record does not hold it, give the program's starting value.`,
    "- For a fixed parameter, `value` is the constant in the source.",
    "- `unit`: the physical unit when the problem description or the code states it, `1` for a dimensionless value, `unknown` otherwise.",
  ];
}

export function buildMappingPrompt(input: {
  facts: RunFacts; version: VersionFacts; parent: VersionFacts | null; parentMapping: Mapping | null;
}): string {
  const { facts, version: v, parent, parentMapping } = input;
  const dataset = facts.datasets.find((d) => d.id === v.datasetId);
  const lang = FENCE[v.language] ?? "";
  const n = lineCount(v.source);
  return [
    `# Math-to-code mapping of program version \`${v.label}\``,
    "",
    "You write the math-to-code mapping of one program found by an automated simulation search. A scientist who does not program reads it beside the code: for each block of code that computes one quantity of the forecast, the equation those lines compute, one sentence on what it does, and the line numbers. The equation is a reading aid for the code: it says what the lines compute and nothing more. You do not run, change or evaluate the program. Use only what this prompt gives you; do not open other files.",
    "",
    ...problemBlock(dataset, v.language),
    `## The program \`${v.label}\` (${n} lines, numbered from 1)`,
    "",
    "```" + lang,
    numberedSource(v.source),
    "```",
    "",
    ...(v.change || v.hypothesis ? ["## What its author said the change was", "", clip(v.change || v.hypothesis, 1500), ""] : []),
    ...parentMappingBlock(parent, parentMapping),
    ...fitBlock(v.fit),
    "## What to write",
    "",
    `Write the file \`${AUX_REPLY_FILE}\` in your working directory. It holds one JSON object and nothing else (no prose, no code fence):`,
    "",
    "```json",
    MAPPING_TEMPLATE,
    "```",
    "",
    ...mappingRules("the numbered listing above", n, "the fit record above"),
    "",
    "Plain technical English. Do not mention providers, file paths or the search process.",
  ].join("\n");
}

/** The heading of the mapping section of a write-up reply. */
export const WRITEUP_MAPPING_HEADING = "### MATH-TO-CODE MAPPING";

/** What the write-up call of an admitted attempt is given to write the version's mapping in its
 *  reply. */
export interface WriteupMappingTask {
  /** The version's label as the separate mapping call names it (`V4`; `<dataset> V4` on a run with
   *  several datasets).
   *  Read by the stub write-up only; the prompt names the version by its id. */
  versionLabel: string;
  language: string;
  /** The problem statement and the predicted channels. */
  dataset: { description: string | null; fieldNames: string[] };
  /** The lineage parent and its mapping, null when it has none yet. Null for a root. */
  parent: { label: string; mapping: Mapping | null } | null;
  /** The change its author declared, when the write-up prompt does not already state it. */
  change: string;
  /** The recorded fit parameters and text. */
  fit: { parameters: Record<string, FitValue>; text: string };
}

/** Where the material of a write-up mapping section is. */
export interface WriteupMappingPlace {
  /** The program's line count. */
  lines: number;
}

/** The mapping part of a write-up prompt: the problem, the parent's mapping, the fit record, then
 *  the reply section `### MATH-TO-CODE MAPPING` with the format and rules of the separate mapping
 *  call. */
export function writeupMappingLines(task: WriteupMappingTask, place: WriteupMappingPlace): string[] {
  const linesOf = "the numbered listing in `## The candidate`";
  return [
    "## Math-to-code mapping of this version",
    "",
    "Also write the math-to-code mapping of this program. A scientist who does not program reads it beside the code: for each block of code that computes one quantity of the forecast, the equation those lines compute, one sentence on what it does, and the line numbers. The equation is a reading aid for the code: it says what the lines compute and nothing more. The framework checks it and stores it apart from the write-up.",
    "",
    ...problemBlock(task.dataset, task.language),
    ...(task.change ? ["## What its author said the change was", "", clip(task.change, 1500), ""] : []),
    ...parentMappingBlock(task.parent, task.parent?.mapping ?? null),
    ...fitBlock(task.fit),
    WRITEUP_MAPPING_HEADING,
    "",
    `Write this section after the write-up: the heading \`${WRITEUP_MAPPING_HEADING}\`, then one JSON object in a code fence marked \`json\`, and nothing else in the section:`,
    "",
    "```json",
    MAPPING_TEMPLATE,
    "```",
    "",
    ...mappingRules(linesOf, place.lines, "the fit record above"),
    "",
    "Plain technical English in the mapping. Do not mention providers, file paths or the search process in it.",
    "",
  ];
}

export function buildMappingRepairPrompt(prompt: string, problems: string[]): string {
  return [
    prompt,
    "",
    "## Correction",
    "",
    `A first reply was checked and could not be used. Write \`${AUX_REPLY_FILE}\` again, with one JSON object that fixes these problems:`,
    "",
    ...problems.slice(0, 20).map((p) => `- ${p}`),
  ].join("\n");
}

function versionRow(v: VersionFacts, objectiveKey: string): string {
  const parts = [
    `\`${v.label}\``,
    v.parentId ? `\`${v.parentLabel ?? v.parentId}\`` : "none",
    fmt(v.objective),
    ...(objectiveKey !== "valRmse" ? [fmt(v.metrics.valRmse)] : []),
    fmt(v.metrics.trainRmse),
    clip(v.change || v.hypothesis || v.summary, 260) || "not recorded",
  ];
  return `| ${parts.join(" | ")} |`;
}

function rejectedRow(r: RejectedFacts, labelOf: (id: string) => string): string {
  const parents = r.parentIds.length ? r.parentIds.map((p) => `\`${labelOf(p)}\``).join(", ") : "none";
  return `| \`${r.label}\` attempt (iteration ${r.iteration ?? "?"}) | ${parents} | ${r.tier || "rejected"} | ${clip(r.summary || r.message, 220) || "not recorded"} |`;
}

export interface DiscoveriesInput {
  facts: RunFacts;
  bestIds: string[];
  mappings: Map<string, Mapping>;
  /** Run-level notes the text must respect (for example: no test score during the run). */
  limits: string[];
  /** `best-change`: the prompt states that rewrite schedule. Absent: standalone generation. */
  schedule?: "best-change";
  /** Analysis call only: the reply also has the mapping section, written before this one. */
  withMapping?: boolean;
}

/** The facts part of the discoveries task: the problem, the version table, the best versions, the
 *  rejected attempts, the equations of the best version and its parent, and the limits. Shared by
 *  the separate discoveries call and the analysis call (`writeupDiscoveriesLines`). */
function discoveriesFactLines(input: DiscoveriesInput, problem = true): string[] {
  const { facts, bestIds, mappings, limits } = input;
  const byId = new Map(facts.versions.map((v) => [v.id, v]));
  const labelOf = (id: string): string => byId.get(id)?.label ?? id;
  const objectiveName = facts.objectiveKey === "objectiveScore" ? "selection objective (objectiveScore)" : "validation RMSE (valRmse)";
  const header = facts.objectiveKey !== "valRmse"
    ? "| version | parent | objective | valRmse | trainRmse | recorded change |\n|---|---|---|---|---|---|"
    : "| version | parent | valRmse | trainRmse | recorded change |\n|---|---|---|---|---|";
  const mapped = bestIds.flatMap((id) => {
    const v = byId.get(id);
    const ids = [id, ...(v?.parentId ? [v.parentId] : [])];
    return ids.filter((x) => mappings.has(x));
  });
  const mappingLines = [...new Set(mapped)].flatMap((id) => {
    const m = mappings.get(id)!;
    return [
      `### \`${labelOf(id)}\``,
      "",
      m.overview,
      "",
      ...m.entries.map((e) => `- ${e.term} (${e.category}): \`${e.equation}\``),
      "",
    ];
  });
  const datasetsText = facts.datasets.length > 1
    ? [`The run searched ${facts.datasets.length} problems in turn: ${facts.datasets.map((d) => `\`${d.id}\``).join(", ")}.`, ""] : [];
  return [
    ...(problem ? problemBlock(facts.datasets[0], facts.versions[0]?.language ?? "the run's language") : []),
    ...datasetsText,
    `## Versions, in the order they were found (lower ${objectiveName} is better)`,
    "",
    header,
    ...facts.versions.map((v) => versionRow(v, facts.objectiveKey)),
    "",
    `Best version${bestIds.length > 1 ? "s" : ""} by the run's selection: ${bestIds.map((id) => `\`${labelOf(id)}\``).join(", ") || "none yet"}.`,
    "",
    "## Rejected attempts",
    "",
    ...(facts.rejected.length
      ? ["| attempt | parent | gate tier | what was tried and why it failed |", "|---|---|---|---|", ...facts.rejected.map((r) => rejectedRow(r, labelOf))]
      : ["The run recorded no rejected attempt."]),
    "",
    ...(mappingLines.length ? ["## Equations of the best version and its parent", "", ...mappingLines] : []),
    "## Limits to respect",
    "",
    ...limits.map((l) => `- ${l}`),
    "",
  ];
}

const DISCOVERIES_ORDER = [
  "1. One or two plain sentences: the best version, named as in the table (for example `V4`), and the main mechanism that sets it apart. No score values.",
  `2. A list of at most ${DISCOVERIES_MAX_LINES} lines, each starting with \`- \`, one version change per line in the order the versions were found, for example \`- V5 (from V3): **advection by a fitted velocity** replaces the fixed drift\`. Put the added or changed mechanism of each line in bold. Never join two version changes on one line, with a semicolon or otherwise. When the run has more versions than ${DISCOVERIES_MAX_LINES} lines allow, let one line cover consecutive steps (for example \`- V6 to V9 (from V5): ...\`). A short note on a dead end (rejected attempts, or versions worse than their parent) may take one of the lines; do not end with a list of the versions that scored worse than their parent.`,
];

const DISCOVERIES_RULES = "Rules: name versions as in the table (for example `V4`), and only versions of the table or of the rejected attempts. Compare a version only with its parent. Write no score values and no score changes (no `0.0721 -> 0.0709`, no `0.9 to 0.4`); say in words whether a change improved on its parent. State only what the table, the recorded changes and the equations support; do not explain why a change worked unless a recorded text says so. No heading, no table, no code blocks, no file paths, no provider names, and nothing after the list. Plain technical English.";

/** The heading of the plain summary section, in the write-up reply and in the reply of the
 *  separate discoveries call. */
export const PLAIN_SUMMARY_HEADING = "### PLAIN SUMMARY OF THE SEARCH";

/** What the plain summary is, after its heading has been named. */
const PLAIN_SUMMARY_TASK = "then one or two plain sentences, 20 to 50 words in all, for a reader who is not a specialist: what the search looks for, in the words of the problem, and what it has found so far. No mathematics, no numbers, no variable or parameter names, no version names, no Markdown and no list.";

export function buildDiscoveriesPrompt(input: DiscoveriesInput): string {
  const rewritten = input.schedule === "best-change"
    ? "It is rewritten when the best version changes, after every third new version and at the end of each problem, from the facts below."
    : "Write it from the facts below.";
  return [
    "# What the run has found so far",
    "",
    `You write the short description of the discoveries of an automated simulation search, for a scientist who reads it first. ${rewritten} Use only these facts; do not open other files.`,
    "",
    ...discoveriesFactLines(input),
    "## What to write",
    "",
    `Write the file \`${AUX_REPLY_FILE}\` with Markdown only, without a heading: at most 200 words in all (never more than ${DISCOVERIES_MAX_WORDS}), in this order:`,
    "",
    ...DISCOVERIES_ORDER,
    "",
    DISCOVERIES_RULES,
    "",
    `After this text, in the same file: the heading \`${PLAIN_SUMMARY_HEADING}\`, ${PLAIN_SUMMARY_TASK}`,
  ].join("\n");
}

/** The heading of the discoveries section of a merged write-up reply. The file
 *  `discoveries.md` has no heading. */
export const WRITEUP_DISCOVERIES_HEADING = "### DISCOVERIES OF THE RUN";

/** The discoveries part of a merged write-up prompt (when the text is due): the facts of the run
 *  including this attempt, then the reply section `### DISCOVERIES OF THE RUN` with the order and
 *  rules of the separate discoveries call, and the reply section `### PLAIN SUMMARY OF THE SEARCH`. */
export function writeupDiscoveriesLines(input: DiscoveriesInput): string[] {
  return [
    "## Discoveries of the run so far",
    "",
    "Also write the short description of the discoveries of this search, for a scientist who reads it first. It covers the whole run, this attempt included, and the facts below already hold this attempt. Use only these facts for it.",
    "",
    // One heading level below the section; the problem statement is shown once, in the mapping part.
    ...discoveriesFactLines(input, !input.withMapping).map((line) => (line.startsWith("##") ? `#${line}` : line)),
    WRITEUP_DISCOVERIES_HEADING,
    "",
    `Write this section after the write-up${input.withMapping ? " and the mapping" : ""}: the heading \`${WRITEUP_DISCOVERIES_HEADING}\`, then at most 200 words of Markdown (never more than ${DISCOVERIES_MAX_WORDS}), with no heading inside the section, in this order:`,
    "",
    ...DISCOVERIES_ORDER,
    "",
    DISCOVERIES_RULES,
    "",
    PLAIN_SUMMARY_HEADING,
    "",
    `Write this section last: the heading \`${PLAIN_SUMMARY_HEADING}\`, ${PLAIN_SUMMARY_TASK}`,
    "",
  ];
}

/** The repair prompt of the discoveries call. `keep` names the part of the first reply that passed
 *  its checks (the run summary, or the plain summary section), which the agent copies unchanged. */
export function buildDiscoveriesRepairPrompt(prompt: string, problems: string[], keep: "summary" | "plain" | null = null): string {
  const kept = keep === "summary" ? "The run summary before the plain summary section passed its checks: copy it unchanged and rewrite the plain summary section."
    : keep === "plain" ? `The \`${PLAIN_SUMMARY_HEADING}\` section passed its checks: copy it unchanged and rewrite the run summary before it.` : null;
  return [
    prompt,
    "",
    "## Correction",
    "",
    `A first reply was checked and could not be used. Write \`${AUX_REPLY_FILE}\` again and fix these problems:`,
    "",
    ...problems.map((p) => `- ${p}`),
    ...(kept ? ["", kept] : []),
  ].join("\n");
}
