// The goals of a run: prepared once by `autosim run` and `autosim init` (one code path), read back
// from the KB by every `autosim iter`.

import { relative } from "node:path";

import type { KB } from "../kb/store.js";
import {
  GOAL_NOTES_META, PROBLEM_ROOT_ENV, exportProblemRoot, goalMetaKey, problemDirFor, problemDirSha256, readGoalState,
  resolveGoalSource, setActiveGoals, type GoalState,
} from "./goal.js";
import { SubprocessGoalCheck, prepareGoal, type GoalCheckClient } from "./prepare.js";

interface PrepareRunGoalsOptions {
  datasets: readonly { id: string }[];
  kb: KB;
  bundleDir: string;
  /** The loaded application directories (default: `AUTOSIM_APP_DIR`). */
  appDirs?: readonly string[];
  checker?: GoalCheckClient;
  log?: (line: string) => void;
}

/** A dataset that has a goal and runs without it, or a user metric kept despite its check, and why
 *  (run.json `goalNotes`). */
interface GoalNote { datasetId: string; note: string }

/**
 * Prepare the goal of every dataset of a run whose application supplies one, store each in the KB
 * (`autosim.goal.<id>`), make them the active goals of this process and point the evaluator at the
 * problem root. Returns the states (empty without any goal: then nothing is written and nothing is
 * exported) and the notes.
 */
export async function prepareRunGoals(o: PrepareRunGoalsOptions): Promise<{ states: GoalState[]; notes: GoalNote[] }> {
  const log = o.log ?? (() => {});
  const states: GoalState[] = [];
  const notes: GoalNote[] = [];
  const skip = (datasetId: string, note: string, withoutGoal = true) => {
    notes.push({ datasetId, note });
    log(withoutGoal ? `[goal] ${datasetId}: no goal (${note}); the search runs without one\n` : `[goal] ${datasetId}: ${note}\n`);
  };
  for (const d of o.datasets) {
    const source = resolveGoalSource(d.id, o.appDirs);
    // A goal copied with `--previous-kb` whose file was removed since is not this run's goal.
    if (!source) { o.kb.deleteMeta(goalMetaKey(d.id)); continue; }
    const dataset = o.kb.getDataset(d.id);
    if (!dataset || !dataset.accessCode.trim()) { skip(d.id, "the dataset has no seeded access code at setup"); continue; }
    const state = await prepareGoal({
      datasetId: d.id, source, problemDir: problemDirFor(o.bundleDir, d.id),
      dataset: { accessCode: dataset.accessCode, protocol: dataset.protocol },
      checker: o.checker ?? new SubprocessGoalCheck(),
    });
    o.kb.setMeta(goalMetaKey(d.id), JSON.stringify(state));
    for (const m of state.metrics) {
      if (m.warning) skip(d.id, `user metric ${m.name} stays in the goal although the check found: ${m.warning}`, false);
    }
    const names = state.metrics.map((m) => m.name);
    log(`[goal] ${d.id}: goal "${state.goal.question}"; metrics: ${names.join(", ") || "none"}\n`);
    states.push(state);
  }
  setActiveGoals(states);
  if (states.length) exportProblemRoot(o.bundleDir);
  else delete process.env[PROBLEM_ROOT_ENV];
  if (notes.length) o.kb.setMeta(GOAL_NOTES_META, JSON.stringify(notes));
  return { states, notes };
}

/** `autosim iter`: read the goals `init` stored, refuse a problem directory changed since, make
 *  them active and point the evaluator at the problem root. */
export function restoreRunGoals(kb: KB, datasets: readonly { id: string }[], bundleDir: string): GoalState[] {
  const states: GoalState[] = [];
  for (const d of datasets) {
    const s = readGoalState((k) => kb.getMeta(k), d.id);
    if (!s) continue;
    const dir = problemDirFor(bundleDir, d.id);
    const sha = problemDirSha256(dir);
    if (sha !== s.contentSha256) {
      throw new Error(`the problem directory ${dir} changed since \`autosim init\` (sha256 ${sha}, recorded ${s.contentSha256}); a goal is fixed for the run`);
    }
    states.push({ ...s, problemDir: dir });
  }
  setActiveGoals(states);
  if (states.length) exportProblemRoot(bundleDir);
  else delete process.env[PROBLEM_ROOT_ENV];
  return states;
}

/** What `run.json` records of each goal (no metric code). */
export function goalRunRecords(states: readonly GoalState[], bundleDir: string): Record<string, unknown>[] {
  return states.map((s) => ({
    datasetId: s.datasetId,
    origin: s.origin,
    originPath: s.originPath,
    question: s.goal.question,
    problemDir: relative(bundleDir, s.problemDir),
    contentSha256: s.contentSha256,
    metrics: s.metrics,
  }));
}
