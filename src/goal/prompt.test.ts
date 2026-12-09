// The goal in the three search prompts. Without a goal every prompt is byte-identical to the
// prompt built from the same context without the field; with a goal each carries the goal section,
// and the tree rows, the parent feedback and the evaluation table carry the goal metric values.

import { describe, expect, it } from "vitest";
import { createHash } from "node:crypto";

import type { AnalysisContext, TreeNode } from "../analysis/method.js";
import { buildAgentPromptDetailed } from "../analysis/prompt.js";
import { buildSelectionPrompt, type SelectionPromptContext } from "../analysis/selectionPrompt.js";
import { buildSummaryPrompt, type SummaryPromptContext } from "../analysis/summaryPrompt.js";
import { GOAL_TEXT_CAPS, applicationReportedMetrics, capText, goalMetricFacet, goalMetricLines, goalMetricRows, goalPromptView, goalSectionLines, pickGoalMetrics, type GoalPromptView } from "./prompt.js";
import type { GoalState } from "./goal.js";

const VIEW: GoalPromptView = {
  goal: {
    question: "Does the spot wavelength follow the ratio of the two diffusion rates?",
    hypothesis: "The dominant wavelength scales with the square root of the diffusion ratio.",
    criteria: ["the dominant wavelength of the prediction matches the data"],
  },
  metrics: [
    { name: "valGoalWavelengthError", title: "wavelength error", description: "Relative error of the dominant wavelength", unit: "cells", direction: "lower" },
    { name: "valGoalSpotCountRatio", title: "spot count ratio", description: "Predicted over true spot count", unit: "", direction: "higher" },
  ],
};

const node = (over: Partial<TreeNode> & { id: string }): TreeNode => ({ parents: [], tags: [], failureMode: "unknown", recommendedOperator: "unknown", isCheat: false, ...over });
const TREE = [
  node({ id: "gs-s001", valRmse: 0.5, goalMetrics: { valGoalWavelengthError: 0.25, valGoalSpotCountRatio: 0.8 } }),
  node({ id: "gs-s002", parents: ["gs-s001"], valRmse: 0.2 }),
];

const sel = (over: Partial<SelectionPromptContext> = {}): SelectionPromptContext => ({
  datasetId: "gs", description: "two reacting species", journal: null, tree: TREE,
  deadEnds: [], discovered: [], metricBests: [], analyses: [], language: "julia", iteration: 2, ...over,
});
const gen = (over: Partial<AnalysisContext> = {}): AnalysisContext => ({
  datasetId: "gs", description: "two reacting species", agent: "a",
  bestSimulation: { id: "gs-s001", runCode: "function rollout() end", notes: "", metrics: { valRmse: 0.5, valGoalWavelengthError: 0.25 } } as never,
  relatedSimulations: [], crossDatasetSimulations: [], deadEnds: [], iteration: 2, language: "julia",
  ...over,
});
const sum = (over: Partial<SummaryPromptContext> = {}): SummaryPromptContext => ({
  datasetId: "gs", simulationId: "gs-s003", admitted: true, tier: "execution", runCode: "x", language: "julia",
  parentId: "gs-s001", metrics: [{ label: "val RMSE", value: 0.1 }], ...over,
});
const sha = (s: string) => createHash("sha256").update(s).digest("hex");

describe("goal section and metric helpers", () => {
  it("render nothing without a goal", () => {
    expect(goalSectionLines(undefined, "selection")).toEqual([]);
    expect(goalMetricFacet(undefined, { a: 1 })).toBeNull();
    expect(goalMetricLines(undefined, { a: 1 })).toEqual([]);
    expect(goalMetricRows(undefined, { a: 1 })).toEqual([]);
    expect(pickGoalMetrics(undefined, { valGoalWavelengthError: 1 })).toBeUndefined();
    expect(goalPromptView(undefined)).toBeUndefined();
  });

  it("a view keeps the metrics and no code", () => {
    const state = {
      datasetId: "gs", goal: { ...VIEW.goal, schema: "autosim-goal/1", metrics: [] },
      metrics: [{ ...VIEW.metrics[0]!, reason: "failed" }],
    } as unknown as GoalState;
    const v = goalPromptView(state)!;
    expect(v.metrics.map((m) => m.name)).toEqual(["valGoalWavelengthError"]);
    expect(JSON.stringify(v)).not.toMatch(/function|reason/);
  });

  it("shows the persistence control's goal metric values as a reference", () => {
    const state = { datasetId: "gs", goal: { ...VIEW.goal, schema: "autosim-goal/1", metrics: [] }, metrics: VIEW.metrics.map((m) => ({ ...m })) } as unknown as GoalState;
    const v = goalPromptView(state, { valGoalWavelengthError: 0.9, valGoalSpotCountRatio: null, valOther: 1 })!;
    expect(v.persistence).toEqual({ valGoalWavelengthError: 0.9 });
    expect(goalSectionLines(v, "modification").join("\n")).toMatch(/repeating the last input frame \(which simulates nothing\) scores valGoalWavelengthError=0\.9, valGoalSpotCountRatio=n\/a\./);
    expect(goalPromptView(state, null)!.persistence).toBeUndefined();
  });

  it("caps the goal text of the prompts and keeps the record whole", () => {
    const long = "word ".repeat(300).trim();
    const extraCriteria = [long, ...Array.from({ length: GOAL_TEXT_CAPS.criteria + 2 }, (_, i) => `c${i + 1}`)];
    const state = {
      datasetId: "gs", goal: { ...VIEW.goal, question: long, hypothesis: long, criteria: extraCriteria, schema: "autosim-goal/1", metrics: [] },
      metrics: [],
    } as unknown as GoalState;
    const v = goalPromptView(state)!;
    expect(v.goal.question.length).toBeLessThanOrEqual(GOAL_TEXT_CAPS.question);
    expect(v.goal.question.endsWith("...")).toBe(true);
    expect(v.goal.hypothesis.length).toBeLessThanOrEqual(GOAL_TEXT_CAPS.hypothesis);
    expect(v.goal.criteria).toHaveLength(GOAL_TEXT_CAPS.criteria);
    expect(v.goal.criteria[0]!.length).toBeLessThanOrEqual(GOAL_TEXT_CAPS.criterion);
    expect(v.goal.criteria.slice(1)).toEqual(extraCriteria.slice(1, GOAL_TEXT_CAPS.criteria));
    expect(state.goal.question.length).toBe(long.length);
    expect(capText("short", 10)).toBe("short");
  });

  it("preserves typical multi-criterion application goals without dropping criteria", () => {
    const detailed = "criterion ".repeat(68).trim();
    const nineCriteria = Array.from({ length: 9 }, (_, i) => (i === 1 ? detailed : `criterion ${i + 1}`));
    const state = {
      datasetId: "app", goal: { ...VIEW.goal, criteria: nineCriteria, schema: "autosim-goal/1", metrics: [] },
      metrics: [],
    } as unknown as GoalState;
    const v = goalPromptView(state)!;
    expect(v.goal.criteria).toEqual(nineCriteria);
  });

  it("shows a reported metric (an application value) only where a version has it", () => {
    const reportedMetric = { name: "valCouplingShift", title: "coupling shift", description: "Fitted coupling of the later period minus the earlier", unit: "1/s", direction: "higher" as const };
    const state = { datasetId: "gs", goal: { ...VIEW.goal, schema: "autosim-goal/1", metrics: [] }, metrics: [{ ...VIEW.metrics[0]! }] } as unknown as GoalState;
    const v = goalPromptView(state, null, [reportedMetric])!;
    expect(v.metrics.map((m) => [m.name, Boolean(m.reported)])).toEqual([["valGoalWavelengthError", false], ["valCouplingShift", true]]);
    expect(goalSectionLines(v, "selection").join("\n")).toMatch(/Further measurements of the problem[^]*valCouplingShift`: Fitted coupling/);
    expect(goalMetricFacet(v, { valGoalWavelengthError: 0.2 })).toBe("goal: valGoalWavelengthError=0.2");
    expect(goalMetricFacet(v, { valGoalWavelengthError: 0.2, valCouplingShift: 0.5 })).toBe("goal: valGoalWavelengthError=0.2, valCouplingShift=0.5");
    expect(goalMetricLines(v, { valCouplingShift: 0.5 })[0]).toMatch(/valCouplingShift=0\.5 \(higher is better, 1\/s\)/);
    expect(goalMetricRows(v, {}).map((r) => r.label)).toEqual(["goal: wavelength error (lower is better, cells)"]);
    expect(pickGoalMetrics(v, { valCouplingShift: 0.5 })).toEqual({ valCouplingShift: 0.5 });
    // From the application's display files: their builtin entries other than valRmse.
    const displays = [{ metrics: [
      { name: "valRmse", builtin: true, title: "", description: "", unit: "", direction: "lower" },
      { ...reportedMetric, builtin: true },
      { name: "valComputed", builtin: false, title: "", description: "", unit: "", direction: "lower" },
    ] }] as never;
    expect(applicationReportedMetrics(displays).map((m) => m.name)).toEqual(["valCouplingShift"]);
    // A reported value without a better end.
    const count = { name: "valShiftedCount", title: "shifted parameters", description: "Parameters whose period shift exceeds the half-subset spread", unit: "count", direction: "none" as const };
    const v2 = goalPromptView(state, null, [count])!;
    expect(goalSectionLines(v2, "modification").join("\n")).toContain("`valShiftedCount`: Parameters whose period shift exceeds the half-subset spread (reported value, count)");
    expect(goalMetricLines(v2, { valShiftedCount: 3 })[0]).toMatch(/valShiftedCount=3 \(reported value, count\)/);
  });

  it("formats values with n/a for a missing one", () => {
    expect(goalMetricFacet(VIEW, { valGoalWavelengthError: 0.123456 })).toBe("goal: valGoalWavelengthError=0.1235, valGoalSpotCountRatio=n/a");
    expect(goalMetricLines(VIEW, { valGoalSpotCountRatio: 2 })[0]).toMatch(/valGoalWavelengthError=n\/a \(lower is better, cells\), valGoalSpotCountRatio=2 \(higher is better\)/);
    expect(goalMetricRows(VIEW, null).map((r) => r.value)).toEqual([null, null]);
  });
});

describe("prompts without a goal are unchanged", () => {
  it("selection, modification and evaluation prompts are byte-identical with goal undefined", () => {
    expect(sha(buildSelectionPrompt({ ...sel(), goal: undefined }))).toBe(sha(buildSelectionPrompt(sel())));
    expect(sha(buildAgentPromptDetailed({ ...gen(), goal: undefined }).text)).toBe(sha(buildAgentPromptDetailed(gen()).text));
    expect(sha(buildSummaryPrompt({ ...sum(), goal: undefined }))).toBe(sha(buildSummaryPrompt(sum())));
    for (const p of [buildSelectionPrompt(sel()), buildAgentPromptDetailed(gen()).text, buildSummaryPrompt(sum())]) {
      expect(p).not.toMatch(/scientific goal|valGoal/);
    }
  });
});

describe("prompts with a goal", () => {
  it("the selection prompt carries the goal, the fixed problem statement and the goal metrics per version", () => {
    const p = buildSelectionPrompt(sel({ goal: VIEW }));
    expect(p).toContain("## The scientific goal of this search");
    expect(p).toContain(VIEW.goal.question);
    expect(p).toContain(VIEW.goal.hypothesis);
    expect(p).toMatch(/does not replace it/);
    expect(p).toMatch(/- gs-s001 \(root\).*goal: valGoalWavelengthError=0\.25, valGoalSpotCountRatio=0\.8/);
    expect(p.indexOf("## The scientific goal")).toBeGreaterThan(p.indexOf("two reacting species"));
  });

  it("the modification prompt carries the goal after the description and the parent's goal metrics", () => {
    const p = buildAgentPromptDetailed(gen({ goal: VIEW })).text;
    expect(p.indexOf("## The scientific goal of this search")).toBeGreaterThan(p.indexOf("## Dataset description"));
    expect(p).toContain(VIEW.goal.question);
    expect(p).toMatch(/goal metrics — valGoalWavelengthError=0\.25 \(lower is better, cells\)/);
  });

  it("the evaluation prompt asks what the version shows about the hypothesis", () => {
    const p = buildSummaryPrompt(sum({ goal: VIEW, metrics: [{ label: "val RMSE", value: 0.1 }, ...goalMetricRows(VIEW, { valGoalWavelengthError: 0.05 })] }));
    expect(p).toContain(VIEW.goal.hypothesis);
    expect(p).toMatch(/supports it, contradicts it, or does not test it/);
    expect(p).toMatch(/goal: wavelength error \(lower is better, cells\): 0\.05/);
  });
});
