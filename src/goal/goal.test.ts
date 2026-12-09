import { afterEach, describe, expect, it } from "vitest";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  GoalRecord, activeGoal, clearActiveGoals, metricFiles, resolveGoalSource, setActiveGoals, writeProblemDir,
  type GoalState,
} from "./goal.js";
import { checkFailures, prepareGoal, type GoalCheckClient, type GoalCheckReport } from "./prepare.js";

const roots: string[] = [];
const tmp = () => { const r = mkdtempSync(join(tmpdir(), "autosim-goal-")); roots.push(r); return r; };
afterEach(() => {
  clearActiveGoals();
  for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true });
});

const GOAL = {
  question: "Does the pattern wavelength follow the diffusion ratio of the two species?",
  hypothesis: "The dominant wavelength scales with the square root of the diffusion ratio.",
  criteria: ["the dominant wavelength of the prediction matches the data"],
};

/** A checker that passes the metrics whose function name starts with `good`. */
class FakeCheck implements GoalCheckClient {
  calls = 0;
  async check(req: { problemDir: string }): Promise<GoalCheckReport> {
    this.calls += 1;
    const file = JSON.parse(readFileSync(metricFiles(req.problemDir).json, "utf8")) as { metrics: { name: string; function: string; builtin?: boolean }[] };
    const metrics: GoalCheckReport["metrics"] = {};
    for (const m of file.metrics.filter((x) => !x.builtin)) {
      const ok = m.function.startsWith("good");
      metrics[m.name] = ok
        ? { ok, error: null, readings: { identity: 0, persistence: 1, frozen: 1 }, finite: true, identityNotWorseThanPersistence: true, separatesTruth: true, withinBudget: true }
        : { ok, error: null, readings: { identity: 1, persistence: 1, frozen: 1 }, finite: true, identityNotWorseThanPersistence: true, separatesTruth: false, withinBudget: true };
    }
    return { ok: Object.values(metrics).every((r) => r.ok), cases: 2, metrics, error: null };
  }
}

const DATASET = { accessCode: "x = 1" };

/** A user's goal directory with a metric file and its module. */
function userGoalDir(root: string, metrics: Array<Record<string, unknown>>, module: string): string {
  const user = join(root, "user");
  writeProblemDir(user, GoalRecord.parse(GOAL), {
    file: { schema: "autosim-metrics/1", metrics: metrics.map((m) => ({
      title: "", description: "", unit: "", direction: "lower", function: "", aggregate: "mean", builtin: false, ...m,
    })) as never },
    module,
  });
  return user;
}

describe("goal record and source", () => {
  it("parses a goal record and refuses one without a hypothesis", () => {
    const g = GoalRecord.parse(GOAL);
    expect(g).toMatchObject({ schema: "autosim-goal/1", metrics: [] });
    expect(GoalRecord.safeParse({ ...GOAL, hypothesis: "" }).success).toBe(false);
    expect(GoalRecord.safeParse({ ...GOAL, criteria: [] }).success).toBe(false);
  });

  it("resolves the goal file or goal directory of a loaded application, and none otherwise", () => {
    const root = tmp();
    expect(resolveGoalSource("d", [])).toBeNull();
    const app = join(root, "app");
    mkdirSync(join(app, "goals"), { recursive: true });
    writeFileSync(join(app, "goals", "d.json"), JSON.stringify(GOAL));
    expect(resolveGoalSource("d", [app])).toEqual({ goalPath: join(app, "goals", "d.json") });
    expect(resolveGoalSource("e", [app])).toBeNull();
    writeProblemDir(join(app, "goals", "e"), GoalRecord.parse(GOAL), { file: { schema: "autosim-metrics/1", metrics: [] }, module: "" });
    expect(resolveGoalSource("e", [app])).toEqual({ goalPath: join(app, "goals", "e", "goal.json"), metricsDir: join(app, "goals", "e") });
    // The first application with a goal for the dataset wins.
    const other = join(root, "other");
    mkdirSync(join(other, "goals"), { recursive: true });
    writeFileSync(join(other, "goals", "d.json"), JSON.stringify(GOAL));
    expect(resolveGoalSource("d", [other, app])).toEqual({ goalPath: join(other, "goals", "d.json") });
  });

  it("keeps the goals of this process by dataset", () => {
    setActiveGoals([{ datasetId: "d" } as GoalState]);
    expect(activeGoal("d")).toBeDefined();
    expect(activeGoal("e")).toBeUndefined();
    clearActiveGoals();
    expect(activeGoal("d")).toBeUndefined();
  });
});

describe("the check of the user's metrics", () => {
  it("names each check failure with its readings", () => {
    const f = checkFailures({ ok: false, cases: 2, error: null, metrics: {
      valGoalA: { ok: false, error: null, finite: true, identityNotWorseThanPersistence: true, separatesTruth: false, withinBudget: true, readings: { identity: 1, persistence: 1, frozen: 1 } },
      valGoalB: { ok: false, error: "ValueError: x", finite: false },
      valGoalC: { ok: true, error: null },
    } }, ["valGoalA", "valGoalB", "valGoalC", "valGoalD"]);
    expect(f.valGoalA).toMatch(/same as a static prediction/);
    expect(f.valGoalB).toMatch(/ValueError/);
    expect(f.valGoalC).toBeUndefined();
    expect(f.valGoalD).toBe("not checked");
  });
});

describe("prepareGoal", () => {
  it("copies a user goal without metrics and runs no check", async () => {
    const root = tmp();
    const file = join(root, "g.json");
    writeFileSync(file, JSON.stringify(GOAL));
    const dir = join(root, "gs");
    const checker = new FakeCheck();
    const state = await prepareGoal({ datasetId: "gs", source: { goalPath: file }, problemDir: dir, dataset: DATASET, checker });
    expect(state.goal).toMatchObject({ question: GOAL.question, metrics: [], datasetId: "gs" });
    expect(state).toMatchObject({ origin: "application", originPath: file, metrics: [] });
    expect(checker.calls).toBe(0);
    expect(JSON.parse(readFileSync(join(dir, "goal.json"), "utf8"))).toMatchObject({ question: GOAL.question });
    expect(existsSync(metricFiles(dir).json)).toBe(false);
  });

  it("keeps a builtin entry of a user's metric file as a reported metric, unchecked", async () => {
    const root = tmp();
    const user = userGoalDir(root, [
      { name: "valRmse", title: "", description: "", unit: "", function: "", builtin: true },
      { name: "valWavelengthError", function: "good_w" },
      { name: "valCouplingShift", title: "shift", description: "coupling shift", direction: "higher", builtin: true },
    ], "def good_w(*a):\n    return 0\n");
    const state = await prepareGoal({ datasetId: "gs", source: { goalPath: join(user, "goal.json"), metricsDir: user }, problemDir: join(root, "gs"), dataset: DATASET, checker: new FakeCheck() });
    expect(state.metrics.map((m) => [m.name, Boolean(m.builtin)])).toEqual([["valWavelengthError", false], ["valCouplingShift", true]]);
    expect(state.goal.metrics).toEqual(["valWavelengthError", "valCouplingShift"]);
  });

  it("checks a user's own metrics and keeps the failing ones with a warning", async () => {
    const root = tmp();
    const user = userGoalDir(root, [
      { name: "valWavelengthError", function: "good_w" },
      { name: "valOther", function: "bad_o" },
    ], "def good_w(*a):\n    return 0\ndef bad_o(*a):\n    return 1\n");
    const dir = join(root, "gs");
    const checker = new FakeCheck();
    const state = await prepareGoal({ datasetId: "gs", source: { goalPath: join(user, "goal.json"), metricsDir: user }, problemDir: dir, dataset: DATASET, checker });
    expect(checker.calls).toBe(1);
    expect(state.metrics.map((m) => m.name)).toEqual(["valWavelengthError", "valOther"]);
    expect(state.metrics.find((m) => m.name === "valOther")).toMatchObject({ warning: expect.stringMatching(/static prediction/) });
    expect(state.metrics.find((m) => m.name === "valWavelengthError")!.warning).toBeUndefined();
    expect(state.goal.metrics).toEqual(["valWavelengthError", "valOther"]);
    expect(JSON.parse(readFileSync(join(dir, "setup", "check.json"), "utf8"))).toMatchObject({ cases: 2 });
    expect(readFileSync(metricFiles(dir).py, "utf8")).toContain("def bad_o");
  });
});

describe("the metric sandbox", () => {
  it("is turned on for the evaluator and records where the metrics run", async () => {
    const { exportMetricSandbox } = await import("./metricSandbox.js");
    const env: NodeJS.ProcessEnv = {};
    expect(exportMetricSandbox(env, () => false)).toEqual({ requested: "on", isolation: "in-parent" });
    expect(env.AUTOSIM_INTERNAL_METRIC_SANDBOX).toBe("on");
    expect(exportMetricSandbox(env, () => true)).toEqual({ requested: "on", isolation: "bwrap" });
  });
});

describe("what the search agents cannot reach", () => {
  it("the agent namespace blanks the bundle's problem directory and the environment drops its variable", async () => {
    const { agentBundleMounts } = await import("../analysis/agentSandbox.js");
    const { buildAgentEnv } = await import("../analysis/agent.js");
    const bundle = tmp();
    expect(agentBundleMounts(bundle).hidden).not.toContain(join(bundle, "problem"));
    mkdirSync(join(bundle, "problem", "d"), { recursive: true });
    expect(agentBundleMounts(bundle).hidden).toContain(join(bundle, "problem"));
    const saved = process.env.AUTOSIM_INTERNAL_PROBLEM_ROOT;
    process.env.AUTOSIM_INTERNAL_PROBLEM_ROOT = join(bundle, "problem");
    try {
      expect(buildAgentEnv()).not.toHaveProperty("AUTOSIM_INTERNAL_PROBLEM_ROOT");
    } finally {
      if (saved === undefined) delete process.env.AUTOSIM_INTERNAL_PROBLEM_ROOT; else process.env.AUTOSIM_INTERNAL_PROBLEM_ROOT = saved;
    }
  });
});
