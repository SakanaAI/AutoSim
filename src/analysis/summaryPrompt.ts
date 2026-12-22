// ═══════════════════════════════════════════════════════════════════════════════════════════════
// PROMPT TEMPLATE 3 of 3 — THE EVALUATION CALL
// ═══════════════════════════════════════════════════════════════════════════════════════════════
//
// The last agent call of an iteration, after the candidate has been evaluated and gated. It writes
// the human-readable account of what was just tried. Its shape is CONDITIONAL on the gate verdict,
// because the two outcomes have different homes in the knowledge base:
//
//   ADMITTED → a ≤600-character markdown summary stored on `simulations.notes`. Someone reading the
//              run gets an explanation of the program's logic — the physics in LaTeX, the rest in
//              plain prose — plus what it actually did, before they read a line of source.
//
//   REJECTED → a what-was-tried entry APPENDED to the dataset's development log. A rejected
//              candidate has no Simulation row at all (the loop returns before `addSimulation`), so
//              the dataset log is the only place the attempt is recorded. Losing it means the next
//              selection call re-proposes the same thing.
//
// The two other templates are `src/analysis/selectionPrompt.ts` (call 1, SELECTION) and
// `src/analysis/prompt.ts` (call 2, MODIFICATION — candidate generation).

import { goalSectionLines, type GoalPromptView } from "../goal/prompt.js";
import { lineCount, numberedSource } from "../analysisContent/format.js";
import {
  PLAIN_SUMMARY_HEADING, WRITEUP_DISCOVERIES_HEADING, WRITEUP_MAPPING_HEADING,
  writeupDiscoveriesLines, writeupMappingLines, type WriteupMappingTask,
} from "../analysisContent/prompts.js";
import type { WriteupDiscoveriesTask } from "../analysisContent/writeup.js";
import { analysisMediaLines, type AnalysisMediaInput } from "./analysisMedia.js";
import { AUX_REPLY_FILE } from "./auxCall.js";

/** Hard cap on the admitted-candidate summary, in characters. The user's specification: the point
 *  is a paragraph a person will actually read next to thirty siblings, not a second document. */
export const SUMMARY_MAX_CHARS = 600;
/** Expanded summary cap when video analysis media is supplied so visual diagnoses fit without truncation. */
export const SUMMARY_MEDIA_MAX_CHARS = 1200;

export interface SummaryPromptContext {
  /** The dataset id. */
  datasetId: string;
  /** Agent-facing simulation id. Undefined on a rejected candidate — it has no id in the KB. */
  simulationId?: string;
  /** Did the candidate meet the run's minimal criteria? Selects which of the two forms is asked for. */
  admitted: boolean;
  /** The gate tier reached, for the rejection account. */
  tier: string;
  /** The candidate's source, verbatim. */
  runCode: string;
  /** The language the source is written in — the summary must not assume Python. */
  language: string;
  /** A `predict` problem: the candidate's entry function (examples of inputs to outputs, no time
   *  axis). Absent for a rollout problem, whose prompt text is unchanged. */
  entryFunction?: string;
  /** The parent this candidate was built on, if any. */
  parentId?: string | null;
  /** The PARENT's headline metrics, so the write-up can diff against what it was built on. Same
   *  labels as `metrics`. Empty/absent on a root, where there is nothing to diff against. */
  parentMetrics?: { label: string; value: number | null }[];
  /** The generation call's stated intent: the framework's one-line record of the call (`<agent>
   *  proposed a simulation built on <ids>`). Rendered under "What its author said they were doing". */
  intent?: string;
  /** Free-text evaluation diagnostics. */
  diagnostics?: string;
  /** The headline numbers. Nulls render as "—" rather than being dropped. */
  metrics: { label: string; value: number | null }[];
  /** Why it was rejected, when the evaluator said. */
  rejectionMessage?: string;
  /** The dataset's current development log — shown ONLY on the REJECT branch, where this call is
   *  about to APPEND to it. Seeing what is already logged is what stops a run accumulating five
   *  near-identical `tried: explicit euler blew up` entries. On the ADMIT branch the write goes to
   *  `simulations.notes`, a different field entirely, so the log would be pure prompt cost there and
   *  is deliberately not sent. */
  datasetNotes?: string | null;
  /** The run's scientific goal. Absent without one, which renders the prompt as before. */
  goal?: GoalPromptView;
  /** Analysis content (default on): when present on an admitted attempt, asks for the math-to-code
   *  mapping as a `### MATH-TO-CODE MAPPING` section of the reply. */
  mapping?: WriteupMappingTask;
  /** Analysis content (default on): when due, asks for the run discoveries narrative as a
   *  `### DISCOVERIES OF THE RUN` section of the reply, followed by the plain summary of the search
   *  as a `### PLAIN SUMMARY OF THE SEARCH` section. */
  discoveries?: WriteupDiscoveriesTask;
  /** Rendered comparison videos (`Data` vs `Simulation` vs `|error|`) staged in the workdir. */
  analysisMedia?: AnalysisMediaInput;
  /** When `"minimal"`, withhold specialized fluid-dynamics metrics and rely on video + RMSE. */
  metricsFeedback?: "full" | "minimal";
}

/** The write-up prompt. */
interface BuiltSummaryPrompt {
  text: string;
}

const num = (v: number | null | undefined): string =>
  typeof v === "number" && Number.isFinite(v) ? v.toPrecision(4) : "—";

/** Render the evaluation prompt. Pure. */
export function buildSummaryPrompt(
  ctx: SummaryPromptContext,
  opts: { trainDataAvailable?: boolean } = {},
): string {
  return buildSummaryPromptDetailed(ctx, opts).text;
}

/** Render the evaluation prompt. Pure. */
export function buildSummaryPromptDetailed(
  ctx: SummaryPromptContext,
  opts: { trainDataAvailable?: boolean } = {},
): BuiltSummaryPrompt {
  const lines: string[] = [];

  lines.push(ctx.admitted
    ? `# Write the summary for \`${ctx.simulationId ?? "this candidate"}\``
    : `# Record what was tried on \`${ctx.datasetId}\` and why it failed`);
  lines.push("");
  lines.push(
    "You are the write-up step of an automated search for simulation code. A candidate program has " +
    "just been generated and evaluated. You do not change it and you do not propose a new one — you " +
    "explain it, for the people and the later steps that will read this instead of the source.",
  );
  lines.push("");
  lines.push(...goalSectionLines(ctx.goal, "evaluation"));

  lines.push("## The candidate");
  lines.push("");
  if (ctx.parentId) lines.push(`Built on \`${ctx.parentId}\`.`);
  if (ctx.intent) {
    lines.push("");
    lines.push("What its author said they were doing:");
    lines.push("");
    lines.push(`> ${ctx.intent.split("\n").join("\n> ")}`);
  }
  const withMapping = ctx.admitted && ctx.mapping !== undefined;
  const withDiscoveries = ctx.discoveries !== undefined;
  const extraSections = [
    ...(withMapping ? [`\`${WRITEUP_MAPPING_HEADING}\``] : []),
    ...(withDiscoveries ? [`\`${WRITEUP_DISCOVERIES_HEADING}\``, `\`${PLAIN_SUMMARY_HEADING}\``] : []),
  ];
  const sectionList = extraSections.length > 2
    ? `${extraSections.slice(0, -1).join(", ")} and ${extraSections[extraSections.length - 1]}`
    : extraSections.join(" and ");
  lines.push("");
  if (withMapping) lines.push(`The candidate source (${lineCount(ctx.runCode)} lines, numbered from 1):`, "");
  lines.push(`\`\`\`${ctx.language}`);
  lines.push(withMapping ? numberedSource(ctx.runCode) : ctx.runCode);
  lines.push("```");
  lines.push("");

  lines.push("## How it scored");
  lines.push("");
  // The MC verdict is NOT stated on the ADMITTED branch. It decides WHERE this write-up goes, and
  // the framework has already made that decision by the time this call runs — restating it to the
  // author just crowds out the thing worth writing about, which is the error itself. On the REJECT
  // branch it stays, because there the tier IS the subject: the entry has to say what failed.
  if (!ctx.admitted) {
    lines.push(`Minimum criteria: **NOT met** (reached tier \`${ctx.tier}\`).`);
    lines.push("");
  }
  const minimalMetrics = ctx.metricsFeedback === "minimal";
  const visibleMetrics = minimalMetrics
    ? ctx.metrics.filter((m) => {
        const key = m.label.trim().toLowerCase();
        return key === "val rmse" || key === "train rmse";
      })
    : ctx.metrics;
  const visibleParentMetrics = minimalMetrics
    ? ctx.parentMetrics?.filter((m) => {
        const key = m.label.trim().toLowerCase();
        return key === "val rmse" || key === "train rmse";
      })
    : ctx.parentMetrics;
  const hasParentMetrics = (visibleParentMetrics?.length ?? 0) > 0;
  if (hasParentMetrics) {
    lines.push(`| measurement | this candidate | parent \`${ctx.parentId}\` |`);
    lines.push("|---|---|---|");
    const parentByLabel = new Map((visibleParentMetrics ?? []).map((m) => [m.label, m.value]));
    for (const m of visibleMetrics) {
      lines.push(`| ${m.label} | ${num(m.value)} | ${num(parentByLabel.get(m.label))} |`);
    }
  } else {
    for (const m of visibleMetrics) lines.push(`- ${m.label}: ${num(m.value)}`);
  }
  if (ctx.diagnostics && !minimalMetrics) {
    lines.push("");
    lines.push(ctx.diagnostics);
  }
  if (!ctx.admitted && ctx.rejectionMessage) {
    lines.push("");
    lines.push(`Evaluator: ${ctx.rejectionMessage}`);
  }
  lines.push(
    "",
    "Compare training RMSE against validation RMSE when both are reported so later steps see " +
    "whether the error comes from training underfit or from overfitting to the training split.",
  );
  lines.push("");
  if (ctx.analysisMedia?.files.length) {
    lines.push(...analysisMediaLines(ctx.analysisMedia, { minimalMetrics: ctx.metricsFeedback === "minimal" }));
  }

  if (opts.trainDataAvailable) {
    lines.push("## Training data workspace");
    lines.push("");
    lines.push(
      "Read-only training samples are available at `./train_data/` (`metadata.json`, `load_train.py`, " +
      "`eval_train.py`) if you need to check a training-data scale or property; validation/test splits remain held out.",
    );
    lines.push("");
  }

  lines.push("## What to produce");
  lines.push("");
  // See selectionPrompt.ts for why this is a FILE. With a stdout contract, what gets stored as the
  // candidate's write-up can be the wrapper echoing the candidate's own Julia source back.
  lines.push(
    `**Write your answer into a file called \`${AUX_REPLY_FILE}\` in your working directory.** That ` +
    "file is the ONLY thing the framework reads from this turn — not your final message, not your " +
    `tool output. Do NOT write, edit or emit a simulation program: this turn produces \`${AUX_REPLY_FILE}\` ` +
    "and nothing else, and a program in the reply would be stored as if it were the write-up.",
  );
  lines.push("");
  const summaryMaxChars = ctx.analysisMedia?.files.length ? SUMMARY_MEDIA_MAX_CHARS : SUMMARY_MAX_CHARS;
  const rejectMaxChars = ctx.analysisMedia?.files.length ? 600 : 400;
  if (ctx.admitted) {
    lines.push(
      `Its contents: a markdown summary of this simulation, **at most ${summaryMaxChars} characters**. ` +
      (extraSections.length
        ? `No preamble, no heading and no code fence around the summary; follow it with ${sectionList} below (the character limit covers the summary alone).`
        : "The summary and nothing else — no preamble, no heading, no code fence around the whole thing."),
    );
    lines.push("");
    lines.push("Cover, in this order and as compactly as you can:");
    lines.push("");
    lines.push(
      "1. **The physics.** Which equations or update rule this program actually implements. Write " +
      "these as LaTeX, inline with `$…$` or displayed with `$$…$$` — for example " +
      "$\\partial_t u = \\nu \\nabla^2 u - (u\\cdot\\nabla)u$. Say what the terms mean when it is not " +
      "obvious. If the program does not implement recognisable physics, say THAT — plainly.",
    );
    lines.push(
      "2. **Everything else, at a high level.** The discretisation, the time stepping, the boundary " +
      "handling, any library it relies on, any fitting it does. One clause each; no line-by-line " +
      "walkthrough, and no LaTeX for the parts that are just code.",
    );
    lines.push(
      ctx.analysisMedia?.files.length
        ? "3. **WHAT THE VIDEO SHOWS AND WHY it behaved this way.** Lead with concrete observations from " +
          "watching the original-data vs simulation video(s): where and when the simulated dynamics diverge " +
          "from the data (motion speed, vortex shedding phase/frequency, dissipation, boundary artifacts, " +
          "obstacle handling, instabilities), what physical mechanism is wrong or missing, and what to change next."
        : "3. **WHY it scored what it scored.** Not the number — the reason. Which property of this " +
          "program produced this error: what it resolves, what it misses, " +
          (ctx.entryFunction ? "in which outputs or which examples " : "where in the field or the rollout ") +
          "the error is concentrated, and what the measurements above say is the limiting " +
          "problem for THIS program specifically. This is the part a reader cannot reconstruct from " +
          "the code alone, so spend the characters here.",
    );
    if (hasParentMetrics) {
      lines.push(
        "4. **The DIFF against the parent.** The table above gives both sets of numbers. Say which " +
        "way each moved and, more importantly, WHY the change you made moved it — an improvement " +
        "you cannot explain is as much a warning as a regression. If a measurement got worse while " +
        "the error improved, say so plainly: that pattern is usually the interesting one.",
      );
    }
    lines.push("");
    lines.push(
      "Write it for someone deciding whether to read the source. Be concrete: \"second-order " +
      "central differences with an explicit RK2 step\" tells them something; \"a numerical scheme\" " +
      "does not. The character limit is hard — if it does not fit, cut the description of the code " +
      "before you cut the physics or the reason for the score.",
    );
  } else {
    lines.push(
      "This candidate was not kept, so there is no record of it anywhere except what you write now. " +
      `Its contents: ONE short entry for the problem's development log — **at most ${rejectMaxChars} characters** ` +
      (extraSections.length
        ? `— so the next iteration does not repeat it, followed by ${sectionList} below (the character limit covers the log entry alone).`
        : "— so the next iteration does not repeat it. The entry and nothing else."),
    );
    if (ctx.datasetNotes && ctx.datasetNotes.trim()) {
      lines.push("");
      lines.push("The log as it stands — your entry is APPENDED to this, so do not restate it:");
      lines.push("");
      lines.push(ctx.datasetNotes.trim());
      lines.push("");
      lines.push(
        "If this failure is the same one already recorded above, say so in one clause rather than " +
        "describing it again from scratch.",
      );
    }
    lines.push("");
    lines.push("It should say, in one or two sentences:");
    lines.push("");
    lines.push("- what approach was attempted (the mechanism, not the diff);");
    lines.push("- what actually went wrong, from the numbers above;");
    lines.push(
      "- whether this looks like a flaw in THIS attempt or a limit of the whole approach — those " +
      "call for different next moves, and saying which you think it is, is the useful part.",
    );
    lines.push("");
    lines.push(
      "Start it with `tried:` so the log reads as a list. Plain prose; LaTeX only if a term genuinely " +
      "needs it.",
    );
  }
  lines.push("");
  if (withMapping && ctx.mapping) {
    lines.push(...writeupMappingLines(ctx.mapping, { lines: lineCount(ctx.runCode) }));
  }
  if (withDiscoveries && ctx.discoveries) {
    lines.push(...writeupDiscoveriesLines({ ...ctx.discoveries, withMapping }));
  }
  return { text: lines.join("\n") };
}

/** Did the reply come back as a PROGRAM rather than prose about one?
 *
 *  Two shapes, both seen when stored write-ups were the candidates' own Julia source:
 *
 *   - the whole reply is one fenced block — `cleanSummary` strips the fence and stores the body, so
 *     the corruption leaves no trace at all;
 *   - a fenced block defining `rollout` appears anywhere in it — this is the wrapper's `emit_fenced`
 *     output, usually followed by its token-usage line, which is why an anchored whole-reply test
 *     alone does not catch the real thing.
 *
 *  A populated `simulations.notes` holding the source it is supposed to explain is worse than an
 *  empty one: it reads as a summary everywhere downstream, and it is rendered into every later
 *  prompt. The summary call's write-up prompt explicitly forbids emitting a program, so this is a
 *  contract check, not a heuristic about style. */
export function replyIsProgramNotProse(text: string, entry = "rollout"): boolean {
  const out = text.trim();
  if (/^```[a-zA-Z]*\n([\s\S]*?)\n?```$/.test(out)) return true;
  // `entry` is the candidate's entry function (`rollout`, or the one a `predict` problem declares; an
  // identifier, so it needs no escaping).
  if (entry !== "rollout" && !/^[A-Za-z_][A-Za-z0-9_]*$/.test(entry)) entry = "rollout";
  return new RegExp(`\`\`\`[a-zA-Z]*[ \\t]*\\r?\\n[\\s\\S]*?(?:def|function)[ \\t]+${entry}[ \\t]*\\(`).test(out);
}

/** Trim the agent's reply to a stored summary.
 *
 *  Strips a whole-reply code fence (a common shape), collapses trailing whitespace and enforces the
 *  character cap. Truncation appends an ellipsis so a cut summary cannot be misread as a complete
 *  one that simply stopped — the same reason the dataset log marks its own truncation. */
export function cleanSummary(text: string, maxChars = SUMMARY_MAX_CHARS): string {
  let out = text.trim();
  const fenced = /^```[a-zA-Z]*\n([\s\S]*?)\n?```$/.exec(out);
  if (fenced?.[1] !== undefined) out = fenced[1].trim();
  if (out.length <= maxChars) return out;
  return out.slice(0, Math.max(0, maxChars - 1)).trimEnd() + "…";
}

/** The summary call's repair round prompt — same task, re-asked once, failure named. See
 *  `buildSelectionRepairPrompt` for why it carries the whole original prompt. */
export function buildSummaryRepairPrompt(prompt: string, reason: string): string {
  return [
    `# Your previous attempt at this task produced no usable write-up (${reason})`,
    "",
    `The framework found no usable \`${AUX_REPLY_FILE}\` in your working directory. This is the ` +
    "second and LAST attempt; if it also produces nothing, this candidate goes into the knowledge " +
    "base with no explanation attached to it at all.",
    "",
    `**Write \`${AUX_REPLY_FILE}\` FIRST**, from the information in this prompt alone — it already ` +
    "contains the source, the metrics and the diagnostics — and only then improve it. Prose about " +
    "the program. Never the program.",
    "",
    "The original task follows, unchanged.",
    "",
    "---",
    "",
    prompt,
  ].join("\n");
}
