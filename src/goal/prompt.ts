// The goal in the search prompts: one section builder shared by the selection, modification and
// evaluation prompts, and the goal metric values of a version (tree facet, feedback lines, rows of
// the evaluation table). Every function returns nothing without a goal, so a run without one
// renders each prompt exactly as before.

import { applicationDisplays, type MetricDisplay } from "../config/application.js";
import type { GoalMetric, GoalRecord, GoalState } from "./goal.js";

/** The builtin entries (other than `valRmse`) of the loaded applications' display files: metrics
 *  the application's hook stores on a version without a per-case function, with their direction. */
export function applicationReportedMetrics(
  displays: readonly MetricDisplay[] = applicationDisplays(),
): Pick<GoalMetric, "name" | "title" | "description" | "unit" | "direction">[] {
  const out: Pick<GoalMetric, "name" | "title" | "description" | "unit" | "direction">[] = [];
  for (const d of displays) {
    for (const m of d.metrics) {
      if (!m.builtin || m.name === "valRmse" || out.some((o) => o.name === m.name)) continue;
      out.push({ name: m.name, title: m.title, description: m.description, unit: m.unit, direction: m.direction });
    }
  }
  return out;
}

/** What the prompts show of a goal: the record and its ENABLED metrics (name, title, description,
 *  unit, direction; never the code). */
export interface GoalPromptView {
  goal: Pick<GoalRecord, "question" | "hypothesis" | "criteria">;
  metrics: (Pick<GoalMetric, "name" | "title" | "description" | "unit" | "direction"> & {
    /** Stored by the framework or the application (a builtin entry, for example a refit
     *  comparison): shown only where a version carries a value. */
    reported?: boolean;
  })[];
  /** The goal metric values of the persistence control (the last input frame repeated), as a
   *  reference point for reading the values of the versions. */
  persistence?: Record<string, number>;
}

type GoalCall = "selection" | "modification" | "evaluation";

/** Length caps of the goal text in the search prompts (characters, criteria count). `goal.json`
 *  keeps the full text; the prompts carry it cut at a word boundary. */
export const GOAL_TEXT_CAPS = { question: 600, hypothesis: 1000, criteria: 12, criterion: 800 } as const;

/** `text` cut at a word boundary to at most `max` characters, marked with "..." when cut. */
export function capText(text: string, max: number): string {
  const t = text.trim();
  if (t.length <= max) return t;
  const cut = t.slice(0, max - 3);
  const space = cut.lastIndexOf(" ");
  return `${(space > max / 2 ? cut.slice(0, space) : cut).trimEnd()}...`;
}

export function goalPromptView(
  state: GoalState | undefined, persistence?: Record<string, number | null> | null,
  reported: readonly Pick<GoalMetric, "name" | "title" | "description" | "unit" | "direction">[] = applicationReportedMetrics(),
): GoalPromptView | undefined {
  if (!state) return undefined;
  const metrics: GoalPromptView["metrics"] = state.metrics
    .map(({ name, title, description, unit, direction, builtin }) => ({ name, title, description, unit, direction, ...(builtin ? { reported: true } : {}) }));
  // Builtin entries of the application's display files (values its hook stores, for example the
  // `refit_metrics` comparisons) join the view after the goal's own metrics.
  for (const r of reported) if (!metrics.some((m) => m.name === r.name)) metrics.push({ ...r, reported: true });
  const reference = pickGoalMetrics({ goal: state.goal, metrics }, persistence ?? undefined);
  const caps = GOAL_TEXT_CAPS;
  return {
    goal: {
      question: capText(state.goal.question, caps.question),
      hypothesis: capText(state.goal.hypothesis, caps.hypothesis),
      criteria: state.goal.criteria.slice(0, caps.criteria).map((c) => capText(c, caps.criterion)),
    },
    metrics,
    ...(reference ? { persistence: reference } : {}),
  };
}

const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const fmt = (v: unknown): string => (finite(v) ? Number(v.toPrecision(4)).toString() : "n/a");

/** ` (<direction> is better, <unit>)`, or ` (reported value, <unit>)` for a metric without a
 *  better end. */
function directionNote(m: { direction: string; unit: string }): string {
  const unit = m.unit ? `, ${m.unit}` : "";
  return m.direction === "none" ? ` (reported value${unit})` : ` (${m.direction} is better${unit})`;
}

/** `<title or name> (<direction> is better, <unit>)`. */
function goalMetricLabel(m: GoalPromptView["metrics"][number]): string {
  return `${m.title || m.name}${directionNote(m)}`;
}

const CALL_LINE: Record<GoalCall, string> = {
  selection:
    "Choose the parent and write the journal entry with this goal in view: which version is the best " +
    "starting point for answering the question, and what the next change should test about the " +
    "hypothesis. The goal metrics of each version are on its line in the list below. The problem " +
    "statement above is fixed for this run: your DESCRIPTION section is kept in the journal and " +
    "does not replace it.",
  modification:
    "Make a change that brings the program closer to answering this question. The goal metrics of the " +
    "version you build on are listed with its other measurements below.",
  evaluation:
    "State in the write-up what this version shows about the hypothesis: whether it supports it, " +
    "contradicts it, or does not test it yet, and which goal metric values say so.",
};

/** The goal section of a prompt. Zero lines without a goal. */
export function goalSectionLines(view: GoalPromptView | undefined, call: GoalCall): string[] {
  if (!view) return [];
  const l: string[] = [];
  l.push("## The scientific goal of this search");
  l.push("");
  l.push(
    "This goal was set by the user before the search started and is fixed for the run. The search is for " +
    "answering this question. RMSE measures agreement with the data and is a proxy; it is not the goal.",
  );
  l.push("");
  l.push(`- Question: ${view.goal.question}`);
  l.push(`- Hypothesis: ${view.goal.hypothesis}`);
  l.push("- A program that answers it must show:");
  for (const c of view.goal.criteria) l.push(`  - ${c}`);
  l.push("");
  const own = view.metrics.filter((m) => !m.reported);
  const reported = view.metrics.filter((m) => m.reported);
  const line = (m: GoalPromptView["metrics"][number]) =>
    `- \`${m.name}\`: ${m.description || m.title || m.name}${directionNote(m)}`;
  if (own.length) {
    l.push("Goal metrics, computed by the framework on the validation cases beside RMSE:");
    l.push("");
    for (const m of own) l.push(line(m));
    l.push("");
  }
  if (reported.length) {
    l.push("Further measurements of the problem, shown where a version has them (for example a comparison of fits on several training subsets):");
    l.push("");
    for (const m of reported) l.push(line(m));
    l.push("");
  }
  if (view.metrics.length) {
    if (view.persistence) {
      l.push(
        "For reference, repeating the last input frame (which simulates nothing) scores " +
        `${view.metrics.map((m) => `${m.name}=${fmt(view.persistence![m.name])}`).join(", ")}.`,
      );
      l.push("");
    }
  }
  l.push(CALL_LINE[call]);
  l.push("");
  return l;
}

/** The goal metric values of one version, finite values only (for a tree node). */
export function pickGoalMetrics(view: GoalPromptView | undefined, m: Record<string, unknown> | undefined | null): Record<string, number> | undefined {
  if (!view || !m || view.metrics.length === 0) return undefined;
  const out: Record<string, number> = {};
  for (const d of view.metrics) if (finite(m[d.name])) out[d.name] = m[d.name] as number;
  return Object.keys(out).length ? out : undefined;
}

/** The metrics of the view shown for one version: every goal metric, and a reported one only when
 *  the version carries its value. */
const shown = (view: GoalPromptView, m: Record<string, unknown> | undefined | null) =>
  view.metrics.filter((d) => !d.reported || (m != null && finite(m[d.name])));

/** One facet for a tree row: `goal: valGoalA=0.12, valGoalB=n/a`. Null without a goal or values. */
export function goalMetricFacet(view: GoalPromptView | undefined, values: Record<string, number> | undefined): string | null {
  if (!view || !values) return null;
  const ds = shown(view, values);
  if (ds.length === 0) return null;
  return `goal: ${ds.map((d) => `${d.name}=${fmt(values[d.name])}`).join(", ")}`;
}

/** The line under the parent's measurements in the modification prompt. */
export function goalMetricLines(view: GoalPromptView | undefined, m: Record<string, unknown> | undefined | null): string[] {
  if (!view || !m) return [];
  const ds = shown(view, m);
  if (ds.length === 0) return [];
  return [`goal metrics — ${ds.map((d) => `${d.name}=${fmt(m[d.name])}${directionNote(d)}`).join(", ")}`];
}

/** Rows of the evaluation call's measurement table. */
export function goalMetricRows(view: GoalPromptView | undefined, m: Record<string, unknown> | undefined | null): { label: string; value: number | null }[] {
  if (!view) return [];
  return shown(view, m).map((d) => ({ label: `goal: ${goalMetricLabel(d)}`, value: m && finite(m[d.name]) ? (m[d.name] as number) : null }));
}
