// ═══════════════════════════════════════════════════════════════════════════════════════════════
// PROMPT TEMPLATE 1 of 3 — THE SELECTION CALL
// ═══════════════════════════════════════════════════════════════════════════════════════════════
//
// The first agent call of an iteration. It is the only call that sees the WHOLE knowledge base for
// this dataset at once, and it has two jobs:
//
//   1. CURATE the shared understanding — rewrite the dataset's one-paragraph description of what the
//      problem IS (an overwrite), and add one entry to the development journal saying why this
//      parent was chosen and what the next change should test. Journal entries are never rewritten:
//      the journal is the chronological record a human reads to understand a run without reading
//      thirty candidates' source.
//   2. CHOOSE the parent the next call will build on, from the whole tree — including going BACK to
//      an ancestor that a later branch abandoned.
//
// It is deliberately NOT given a scalar to optimise. Metrics are surfaced as reference points, and
// the prompt says so, because a scalar the search can see is a scalar the search will satisfy
// without solving the problem. Choosing the highest-scoring node every time is a legal answer and a
// bad one; the prompt asks for judgement instead.
//
// Skipped on a dataset's first iteration (there is no tree to choose from and nothing to log yet),
// except in a `--previous-kb` continuation whose KB already holds versions of the dataset.
//
// The two other templates are `src/analysis/prompt.ts` (call 2, MODIFICATION — candidate generation)
// and `src/analysis/summaryPrompt.ts` (call 3, EVALUATION — the per-candidate write-up).

import { AUX_REPLY_FILE } from "./auxCall.js";
import { forecastSkillFacet, forecastSkillLegend } from "./forecastSkill.js";
import type { TreeNode } from "./method.js";
import { goalMetricFacet, goalSectionLines, type GoalPromptView } from "../goal/prompt.js";

export interface SelectionPromptContext {
  /** The dataset id. */
  datasetId: string;
  /** The dataset's current description. Null before one is written. */
  description: string | null;
  /** The dataset's development journal rendered for the prompt (`KB.journalText`): one line per
   *  entry, oldest first. Null before anything was recorded. */
  journal: string | null;
  /** The whole ACTIVE tree for this dataset — every selectable parent. */
  tree: TreeNode[];
  /** Framework-authored exhausted directions. */
  deadEnds: string[];
  /** Facts the search has established about this dataset. */
  discovered: string[];
  /** Per-metric leaders. REFERENCE POINTS. Never a fitness function. */
  metricBests: { metric: string; simulationId: string; value: number }[];
  /** Recent diagnoses, most recent last. */
  analyses: { id: string; findings: string; diagnostics?: string; failureMode?: string }[];
  /** A `predict` problem with refit splits: the refit tables of recent versions (fitted parameters
   *  per declared training subset), pre-rendered by `predictContract.refitTableLines`. */
  refitTables?: string[];
  /** Zero-dynamics reference readings, when the run computed them. */
  referenceControls?: {
    persistence: { trainRmse?: number | null; valRmse: number | null };
    homogenizer: { trainRmse?: number | null; valRmse: number | null };
  };
  /** The candidate language, so the log's prose does not assume Python. */
  language: string;
  /** Per-dataset iteration index (0-based). Always > 0 here — iteration 0 skips this call. */
  iteration: number;
  /** The channel names. */
  fieldNames?: string[];
  /** The run's scientific goal. Absent without one. */
  goal?: GoalPromptView;
  /** When `"minimal"`, withhold specialized fluid-dynamics/spectral/variance/correlation metrics. */
  metricsFeedback?: "full" | "minimal";
  /** When `"video"`, surface each node's video-based write-up summary in the tree. */
  analysisMedia?: "none" | "video";
}

const num = (v: number | null | undefined): string =>
  typeof v === "number" && Number.isFinite(v) ? v.toPrecision(4) : "—";

function renderTree(
  tree: readonly TreeNode[],
  goal?: GoalPromptView,
  opts: { minimalMetrics?: boolean; showSummary?: boolean } = {},
): string[] {
  const lines: string[] = [];
  for (const node of tree) {
    const facets: string[] = [];
    if (node.trainRmse !== undefined && node.trainRmse !== null) facets.push(`trainRMSE ${num(node.trainRmse)}`);
    if (node.valRmse !== undefined && node.valRmse !== null) facets.push(`valRMSE ${num(node.valRmse)}`);
    if (!opts.minimalMetrics) {
      if (node.dyn !== undefined && node.dyn !== null) facets.push(`dyn ${num(node.dyn)}`);
      if (node.spectral !== undefined && node.spectral !== null) facets.push(`spectral ${num(node.spectral)}`);
      if (node.stateCorr !== undefined && node.stateCorr !== null) facets.push(`corr ${num(node.stateCorr)}`);
      // Application metrics, validation only; no facet on other datasets.
      const skill = forecastSkillFacet(node.forecastSkill);
      if (skill) facets.push(skill);
      const goalFacet = goalMetricFacet(goal, node.goalMetrics);
      if (goalFacet) facets.push(goalFacet);
    }
    const parents = node.parents.length > 0 ? ` ← ${node.parents.join(", ")}` : " (root)";
    const tags = node.tags.length > 0 ? ` [${node.tags.join(", ")}]` : "";
    const mode = !opts.minimalMetrics && node.failureMode && node.failureMode !== "unknown" ? ` {${node.failureMode}}` : "";
    // The framework's own change-level judgement for this node, shown as DATA: a field on the row
    // for the reviewer to weigh. The generation prompt does not carry it as guidance.
    const op = !opts.minimalMetrics && node.recommendedOperator && node.recommendedOperator !== "unknown"
      ? ` operator-judged=${node.recommendedOperator}` : "";
    const flags = node.isCheat ? "NOT SELECTABLE (flagged as a shortcut)" : "";
    lines.push(`- ${node.id}${parents}${tags}${mode}${op}` +
      `${facets.length ? ` — ${facets.join(", ")}` : ""}${flags ? ` — ${flags}` : ""}`);
    if (opts.showSummary && node.summary?.trim()) {
      lines.push(`    summary: ${node.summary.replace(/\s+/g, " ").trim()}`);
    }
  }
  return lines;
}

const COUNT_WORDS = ["zero", "one", "two", "three", "four", "five", "six"];

/** The reply's section headings, in order. */
const REPLY_HEADINGS = ["DESCRIPTION", "SELECTION", "PARENT"];

/** Render the selection prompt. Pure: every fact it renders is passed in. */
export function buildSelectionPrompt(
  ctx: SelectionPromptContext,
  opts: { trainDataAvailable?: boolean } = {},
): string {
  const lines: string[] = [];
  const selectable = ctx.tree.filter((n) => !n.isCheat);
  const headings = REPLY_HEADINGS;
  const count = COUNT_WORDS[headings.length] ?? String(headings.length);

  lines.push(`# Review the work so far on \`${ctx.datasetId}\`, then choose what to build on`);
  lines.push("");
  lines.push(
    "You are the reviewing step of an automated search for simulation code. One iteration of that " +
    "search has three steps, and this is the first: you read everything the search knows about this " +
    "problem, write down what is understood and what has been tried, and pick the ONE existing " +
    "simulation the next step will modify.",
  );
  lines.push("");
  lines.push(
    "**Take your time and use your tools before you answer.** This is a turn, not a single-shot " +
    "reply: think it through, run as many read commands as you find useful, and only then write the " +
    `${count} sections at the end. A considered answer that took ten tool calls is worth far more here ` +
    "than a fast one — you are the only step in the iteration that sees the whole picture.",
  );
  lines.push("");
  lines.push("You do not write simulation code here. You write two short documents and one choice.");
  lines.push("");

  // ── what is known ─────────────────────────────────────────────────────────────────────────────
  lines.push("## The problem, as currently understood");
  lines.push("");
  if (ctx.description) {
    lines.push(ctx.description);
  } else {
    lines.push("*No statement of this problem has been written yet.*");
  }
  lines.push("");
  if (ctx.fieldNames && ctx.fieldNames.length > 0) {
    lines.push(`Predicted channels, in order: ${ctx.fieldNames.join(", ")}. Language: ${ctx.language}.`);
    lines.push("");
  }
  lines.push(...goalSectionLines(ctx.goal, "selection"));

  lines.push("## The development journal so far");
  lines.push("");
  lines.push(
    "One entry per line, oldest first: why each parent was chosen (`selection`) and what each " +
    "rejected attempt tried (`tried`). Entries are never rewritten.",
  );
  lines.push("");
  lines.push(ctx.journal ?? "*Empty — nothing has been recorded about this problem yet.*");
  lines.push("");

  if (ctx.discovered.length > 0) {
    lines.push("## What the search has established about the data");
    for (const d of ctx.discovered) lines.push(`- ${d}`);
    lines.push("");
  }
  if (ctx.deadEnds.length > 0) {
    lines.push("## Directions already recorded as exhausted");
    for (const d of ctx.deadEnds) lines.push(`- ${d}`);
    lines.push("");
  }
  const minimal = ctx.metricsFeedback === "minimal";
  const showVideoSummaries = ctx.analysisMedia === "video";
  if (ctx.analyses.length > 0) {
    lines.push("## Recent diagnoses");
    for (const a of ctx.analyses) {
      const mode = !minimal && a.failureMode && a.failureMode !== "unknown" ? ` [${a.failureMode}]` : "";
      lines.push(`- ${a.id}${mode}: ${a.findings}`);
      if (!minimal && a.diagnostics) lines.push(`    ${a.diagnostics}`);
    }
    lines.push("");
  }

  // ── the tree ──────────────────────────────────────────────────────────────────────────────────
  lines.push("## Every simulation built for this problem so far");
  lines.push("");
  if (ctx.tree.length === 0) {
    lines.push(
      "*None yet* — every attempt so far failed the minimum criteria and was not kept. The next step " +
      "will start a fresh line of work; your job this turn is the write-up, not the choice.",
    );
  } else {
    lines.push(
      minimal
        ? "Each line is `id ← parents [tags] — measurements`."
        : "Each line is `id ← parents [tags] {failure mode} operator-judged=<what the framework's own " +
          "diagnosis called for> — measurements`. The `operator-judged` field is a recorded reading, not " +
          "an instruction: weigh it like any other measurement.",
    );
    const skillLegend = minimal ? null : forecastSkillLegend(ctx.tree.map((n) => n.forecastSkill));
    if (skillLegend) {
      lines.push("");
      lines.push(skillLegend);
    }
    lines.push("");
    lines.push(...renderTree(ctx.tree, ctx.goal, { minimalMetrics: minimal, showSummary: showVideoSummaries }));
  }
  lines.push("");
  lines.push("### Read before you choose — the `autosim` tools are available to you now");
  lines.push("");
  lines.push(
    "The summaries above are compressed. The actual source, metrics and lineage are one command " +
    "away, and reading two or three candidates in full is normally what separates a good parent " +
    "choice from a plausible one:",
  );
  lines.push("");
  lines.push("- `autosim simulation show <id>` — a candidate's FULL source, its lineage and every metric it carries");
  lines.push("- `autosim simulation ls --dataset <id> --status active` — the active set, listable and filterable");
  lines.push("- `autosim analysis ls --dataset <id>` — the diagnoses behind the summaries above");
  lines.push("- `autosim calibration ls --dataset <id>` / `calibration show <id>` — reusable fitting code");
  lines.push("- `autosim kb query \"<text>\"` — search the whole KB by relevance, including other datasets");
  lines.push("");
  lines.push(
    "Run them. Reading the code of the two or three candidates you are actually weighing is the " +
    "single highest-value thing you can do with this turn — a node's summary can say \"adds " +
    "diffusion\" while its source says something quite different about how.",
  );
  lines.push("");

  // ── measurements, explicitly not an objective ─────────────────────────────────────────────────
  if (ctx.metricBests.length > 0 || ctx.referenceControls) {
    lines.push("## Measurements, as reference points");
    lines.push("");
    lines.push(
      "⚠️ These are NOT a score to maximise, and there is no scalar objective in this search. They " +
      "tell you where the current work stands on several independent axes, which is information; " +
      "treating any one of them as the target is how a search ends up with a program that scores " +
      "well and simulates nothing. A lower error on a frozen field is not progress.",
    );
    lines.push("");
    for (const b of ctx.metricBests) {
      lines.push(`- best ${b.metric}: ${b.simulationId} at ${num(b.value)}`);
    }
    if (ctx.referenceControls) {
      const pTrain = ctx.referenceControls.persistence.trainRmse != null
        ? `trainRMSE ${num(ctx.referenceControls.persistence.trainRmse)}, ` : "";
      const hTrain = ctx.referenceControls.homogenizer.trainRmse != null
        ? `trainRMSE ${num(ctx.referenceControls.homogenizer.trainRmse)}, ` : "";
      lines.push(
        `- trivial baselines (these do NOT simulate anything): repeating the last input frame scores ` +
        `${pTrain}valRMSE ${num(ctx.referenceControls.persistence.valRmse)}; a spatially uniform field scores ` +
        `${hTrain}valRMSE ${num(ctx.referenceControls.homogenizer.valRmse)}. A candidate that does not clearly beat ` +
        "both has not resolved the dynamics, whatever else its numbers say.",
      );
    }
    lines.push("");
  }

  if (ctx.refitTables?.length) {
    lines.push("## Fits on the declared training subsets");
    lines.push("");
    lines.push(
      "Each version below was fitted once on each training subset the problem declares (`fit`, then " +
      "`parameters()`), and scored on validation. A parameter that differs between subsets is evidence " +
      "about the problem's question; the spread over the declared half-subsets shows how much of a " +
      "difference noise explains.",
    );
    lines.push("");
    for (const l of ctx.refitTables) lines.push(l);
    lines.push("");
  }

  if (opts.trainDataAvailable) {
    lines.push("## Training data workspace");
    lines.push("");
    lines.push(
      "Read-only training split data is mounted at `./train_data/` (`metadata.json`, `train_samples.npz`, " +
      "`load_train.py`, `eval_train.py`). Use it if helpful to separate training underfit from " +
      "validation generalization gaps; validation and test data remain held out.",
    );
    lines.push("");
  }

  // ── the task ──────────────────────────────────────────────────────────────────────────────────
  lines.push("## What to produce");
  lines.push("");
  // ⚠️ THE DELIVERY CONTRACT. Without it this call produces nothing.
  // The agent wrappers this framework invokes redirect the provider's own output to their working
  // log and print only a solution file on stdout, so a reply that exists solely as the turn's final
  // MESSAGE never reaches the framework. Writing a FILE is the channel the generation call has
  // always used, and it is the one that works. Stated first, in the imperative, and repeated at the
  // end of the section — an instruction the turn has to still be following twenty tool calls later
  // cannot be a subordinate clause in the middle of a paragraph.
  lines.push(
    `**Write your answer into a file called \`${AUX_REPLY_FILE}\` in your working directory.** That ` +
    "file is the ONLY thing the framework reads from this turn: not your final message, not your " +
    "tool output, not anything you printed along the way. A turn that ends without writing " +
    `\`${AUX_REPLY_FILE}\` is discarded whole — the reasoning, the reading and the choice all go ` +
    "with it — and the search continues as if you had never been asked.",
  );
  lines.push("");
  lines.push(`\`${AUX_REPLY_FILE}\` must contain EXACTLY these ${
    count} sections, in this order, and nothing else:`);
  lines.push("");
  lines.push("### DESCRIPTION");
  lines.push(
    "One paragraph: what this problem is, in physical terms, as best the evidence supports. State " +
    "the governing behaviour you believe is at work and how confident that is. If the evidence has " +
    "changed your mind since the statement above, say the new thing — this replaces it.",
  );
  lines.push("");
  lines.push("### SELECTION");
  lines.push(
    "At most 400 characters of plain text: why you chose this parent, and what the next change " +
    "should test. It is added to the journal as this iteration's entry. The earlier entries stay as " +
    "they are, so do not repeat them; put the most informative statement first.",
  );
  lines.push("");
  lines.push("### PARENT");
  if (ctx.tree.length === 0) {
    lines.push("Write `none` — there is nothing to build on yet.");
  } else {
    lines.push(
      "A single simulation id from the list above, on its own line, and one sentence after it saying " +
      "why. This is the program the next step will modify.",
    );
    lines.push("");
    lines.push("Choose it on judgement, not on rank. Some things worth weighing:");
    lines.push(
      "- The most promising line is often not the best-scoring one. A structurally honest attempt " +
      "that scores badly can be a better starting point than a well-scoring one that cheats the " +
      "metric by staying still.",
    );
    lines.push(
      "- Going BACK is allowed and often right. If a branch has been refined three times without " +
      "changing what is actually wrong, its ancestor is the better parent.",
    );
    lines.push(
      "- Variety has value. If every recent node is a variation on one idea, the log above will say " +
      "so — that is a reason to pick a parent from a different part of the tree.",
    );
    lines.push(
      "- Read the failure modes. A node marked as frozen or diverged is telling you what its whole " +
      "family will keep doing.",
    );
    lines.push("");
    lines.push(`Selectable ids: ${selectable.map((n) => n.id).join(", ") || "none"}.`);
    if (selectable.length < ctx.tree.length) {
      lines.push(
        "(Nodes flagged as shortcuts are shown for context but cannot be chosen — they reproduce the " +
        "data without modelling it.)",
      );
    }
  }
  lines.push("");
  lines.push("---");
  lines.push("");
  const headingList = headings.map((h) => `\`### ${h}\``).join(", ");
  lines.push(
    `Before you finish: the ${count} sections above must be IN \`${AUX_REPLY_FILE}\`, each opened by its ` +
    `own heading line — ${headingList} — at the start of a line. Write ` +
    "the file as the last thing you do, and write nothing else in it. You may also print it as your " +
    "final message, but the file is what counts.",
  );
  lines.push("");
  return lines.join("\n");
}

/** The repair round's prompt: the same task, re-asked once, with the failure named.
 *
 *  It carries the WHOLE original prompt because the wrapper starts a fresh provider session — there
 *  is no conversation to continue, and a bare "try again" would arrive with no task attached. */
export function buildSelectionRepairPrompt(prompt: string, reason: string): string {
  // The section count the original prompt states ("EXACTLY these three sections"), so the repair
  // text names the same number.
  const count = /must contain EXACTLY these (\w+) sections/.exec(prompt)?.[1] ?? "three";
  return [
    `# Your previous attempt at this task produced no usable answer (${reason})`,
    "",
    `The framework read your working directory and found no \`${AUX_REPLY_FILE}\` with the ${count} ` +
    "required sections in it. Whatever you worked out last time did not reach the search, and this " +
    "is the second and LAST attempt — if this one also produces nothing, the iteration proceeds " +
    "with no curation and no parent choice.",
    "",
    "Do it differently this time: spend the turn on the answer rather than on exploration. Reading " +
    "one or two candidates is enough; you have the summaries below already.",
    "",
    `**Write \`${AUX_REPLY_FILE}\` FIRST**, with your best answer from the information in this ` +
    "prompt alone, and only then use tools to check and improve it — rewriting the file as you " +
    "learn more. That way the turn cannot end with an empty hand.",
    "",
    "The original task follows, unchanged.",
    "",
    "---",
    "",
    prompt,
  ].join("\n");
}

interface ParsedSelection {
  /** The chosen parent id EXACTLY as written by the agent. */
  parentId: string | null;
  description: string | null;
  /** The journal entry of this iteration (why this parent, what to test next). */
  selection: string | null;
}

/** Split the selection call's reply into its three sections.
 *
 *  Tolerant of the usual drift (`### PARENT`, `## PARENT`, `PARENT:`, surrounding prose) because a
 *  strict parse turns a usable answer into a lost iteration. Every field is independently optional:
 *  a reply that gets the selection entry right and the parent wrong should still keep the entry.
 *  `NOTES` (the section of the former free-form log) still ends a section, and is not used. */
const SECTION_HEADING = /^\s*#{0,4}\s*(DESCRIPTION|SELECTION|PARENT)\s*:?\s*$/gim;

/** How many of the three required section headings the reply actually opens.
 *
 *  The usability test for the repair round, and deliberately structural: a reply can be long,
 *  fluent and completely unusable (thousands of output tokens and zero sections). Zero here
 *  means the turn produced nothing the framework can act on, which is exactly the case worth one more ask. */
export function countSelectionSections(text: string): number {
  SECTION_HEADING.lastIndex = 0;
  return new Set([...text.matchAll(SECTION_HEADING)].map((m) => m[1]!.toUpperCase())).size;
}

export function parseSelection(text: string, selectableIds: readonly string[]): ParsedSelection {
  const section = (name: string): string | null => {
    // Anchored at a line start so the word appearing in prose cannot open a section.
    const re = new RegExp(`^\\s*#{0,4}\\s*${name}\\s*:?\\s*$`, "im");
    const m = re.exec(text);
    if (!m) return null;
    const from = m.index + m[0].length;
    const rest = text.slice(from);
    const next = /^\s*#{0,4}\s*(DESCRIPTION|SELECTION|NOTES|PARENT)\s*:?\s*$/im.exec(rest);
    const body = (next ? rest.slice(0, next.index) : rest).trim();
    return body.length > 0 ? body : null;
  };

  const parentBody = section("PARENT");
  let parentId: string | null = null;
  if (parentBody) {
    // The id must be one that was actually OFFERED. A free-invented or hallucinated id is not a
    // choice the framework can honour, and silently accepting one would put a dangling parent in
    // the lineage. Longest-first so `ds-v1` cannot match inside `ds-v12`.
    const byLength = [...selectableIds].sort((a, b) => b.length - a.length);
    parentId = byLength.find((id) =>
      new RegExp(`(?<![A-Za-z0-9_-])${id.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?![A-Za-z0-9_-])`)
        .test(parentBody)) ?? null;
  }

  return {
    parentId,
    description: section("DESCRIPTION"),
    selection: section("SELECTION"),
  };
}
