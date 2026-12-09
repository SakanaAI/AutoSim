// The goal in the end-of-run records: `metrics.json` `goals` and a section of `summary.md`, with the
// goal metric values of the reported version beside its RMSE. Read from the KB meta, so `autosim
// run` and every `autosim iter` report the same thing. Absent without a goal.

import type { KB } from "../kb/store.js";
import { GOAL_NOTES_META, readGoalState } from "./goal.js";

interface GoalReportEntry {
  question: string;
  hypothesis: string;
  criteria: string[];
  origin: string;
  contentSha256: string;
  /** The reported version (the run's best simulation of the dataset), or null. */
  reportedSimulationId: string | null;
  valRmse: number | null;
  metrics: {
    name: string; title: string; unit: string; direction: "lower" | "higher" | "none";
    value: number | null;
  }[];
}

const finite = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** The goal of each dataset with the goal metric values of its reported version; null without any. */
export function goalReport(
  kb: KB, reported: Record<string, { bestSimulationId: string | null }>,
): Record<string, GoalReportEntry> | null {
  const out: Record<string, GoalReportEntry> = {};
  for (const [id, r] of Object.entries(reported)) {
    const s = readGoalState((k) => kb.getMeta(k), id);
    if (!s) continue;
    const sim = r.bestSimulationId ? kb.getSimulation(r.bestSimulationId) : null;
    out[id] = {
      question: s.goal.question, hypothesis: s.goal.hypothesis, criteria: s.goal.criteria,
      origin: s.origin, contentSha256: s.contentSha256,
      reportedSimulationId: sim?.id ?? null,
      valRmse: finite(sim?.metrics.valRmse),
      metrics: s.metrics.map((m) => ({
        name: m.name, title: m.title, unit: m.unit, direction: m.direction,
        value: finite(sim?.metrics[m.name]),
      })),
    };
  }
  return Object.keys(out).length ? out : null;
}

/** The run's goal notes from the KB (datasets that asked for a goal and run without one). */
export function goalNotesOf(kb: KB): { datasetId: string; note: string }[] | null {
  const raw = kb.getMeta(GOAL_NOTES_META);
  if (!raw) return null;
  try {
    const notes = JSON.parse(raw) as { datasetId: string; note: string }[];
    return Array.isArray(notes) && notes.length ? notes : null;
  } catch { return null; }
}

/** The `summary.md` lines of the goal notes (a dataset without the goal it asked for, a user metric
 *  kept despite its check). Zero lines without one. */
export function goalNoteLines(notes: { datasetId: string; note: string }[] | null): string[] {
  if (!notes) return [];
  return ["", "## Goal notes", "", ...notes.map((n) => `- ${n.datasetId}: ${n.note}`)];
}

const num = (v: number | null): string => (v === null ? "—" : String(Number(v.toPrecision(4))));

/** The `summary.md` section of the goals. Zero lines without a goal. */
export function goalSummaryLines(report: Record<string, GoalReportEntry> | null): string[] {
  if (!report) return [];
  const l: string[] = ["", "## Scientific goal per dataset", ""];
  for (const [id, g] of Object.entries(report)) {
    l.push(`### ${id}`);
    l.push("");
    l.push(`- question: ${g.question}`);
    l.push(`- hypothesis: ${g.hypothesis}`);
    for (const c of g.criteria) l.push(`- criterion: ${c}`);
    l.push("");
    l.push(`| metric of \`${g.reportedSimulationId ?? "no reported version"}\` | value | better | unit |`);
    l.push("|---|---|---|---|");
    l.push(`| valRmse | ${num(g.valRmse)} | lower | field units |`);
    for (const m of g.metrics) {
      l.push(`| ${m.name} | ${num(m.value)} | ${m.direction} | ${m.unit || "—"} |`);
    }
    l.push("");
  }
  return l;
}
