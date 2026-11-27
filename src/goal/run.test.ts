// A run with a scientific goal, end to end on the hermetic rotation dataset: the user's goal and
// metrics in an application directory (`goals/rotation/`), the real `autosim_eval goal-check` on
// training cases, the problem directory in the bundle, the KB and run.json records, the goal metric
// values on admitted simulations (real evaluator), and `autosim iter` reading the goal back. Skipped
// when Python with NumPy is unavailable.

import { afterEach, describe, expect, it, vi } from "vitest";
import { spawnSync } from "node:child_process";
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

import { initCommand, iterCommand, runCommand, type RunCmdOpts } from "../cli/commands/run.js";
import { evaluateCommand } from "../cli/commands/evaluate.js";
import { KB } from "../kb/store.js";
import { PROBLEM_ROOT_ENV, clearActiveGoals, goalMetaKey, type GoalState } from "./goal.js";
import { prepareRunGoals } from "./run.js";
import { WRITE_PROPOSAL_SH } from "../fixtures/workbenchRun.js";

const REPO = process.cwd();
const PY = process.env.AUTOSIM_EVAL_PYTHON ?? "python3";
const available = spawnSync(PY, ["-c", "import numpy"], { cwd: resolve(REPO, "py") }).status === 0;
const SEED_DIR = resolve(REPO, "py/autosim_eval/seed");
const ACCESS = available ? readFileSync(join(SEED_DIR, "synthetic_rotation_access.py"), "utf8") : "";
const COMPARE = available ? readFileSync(join(SEED_DIR, "rollout_rmse.py"), "utf8") : "";
const REFERENCE = `
import numpy as np
def rollout(data, scalars, dt, n_steps):
    re = data[-1, :, :, 0]; im = data[-1, :, :, 1]
    th = scalars[0] * dt; c = np.cos(th); s = np.sin(th)
    out = []
    for _ in range(int(n_steps)):
        nxt = np.stack([c*re + s*im, -s*re + c*im], axis=-1)
        out.append(nxt); re = nxt[..., 0]; im = nxt[..., 1]
    return np.stack(out, axis=0)
`;

const roots: string[] = [];
const tmp = () => { const r = mkdtempSync(join(tmpdir(), "autosim-goal-run-")); roots.push(r); return r; };
const savedExit = process.exitCode;
const savedEnv = { root: process.env[PROBLEM_ROOT_ENV], sandbox: process.env.AUTOSIM_AGENT_SANDBOX, app: process.env.AUTOSIM_APP_DIR, path: process.env.PATH };

afterEach(() => {
  process.exitCode = savedExit;
  vi.restoreAllMocks();
  clearActiveGoals();
  if (savedEnv.root === undefined) delete process.env[PROBLEM_ROOT_ENV]; else process.env[PROBLEM_ROOT_ENV] = savedEnv.root;
  if (savedEnv.sandbox === undefined) delete process.env.AUTOSIM_AGENT_SANDBOX; else process.env.AUTOSIM_AGENT_SANDBOX = savedEnv.sandbox;
  if (savedEnv.app === undefined) delete process.env.AUTOSIM_APP_DIR; else process.env.AUTOSIM_APP_DIR = savedEnv.app;
  process.env.PATH = savedEnv.path;
  for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true });
});

function seedFile(dir: string): string {
  const path = join(dir, "seed.json");
  writeFileSync(path, JSON.stringify({
    comparisonCode: COMPARE,
    datasets: [{
      id: "rotation", accessCode: ACCESS, description: "Synthetic point-wise temporal rotation",
      fieldNames: ["re", "im"], tags: ["synthetic"], references: [{ runCode: REFERENCE, notes: "exact rotation reference" }],
    }],
  }));
  return path;
}

const OPTS = (root: string, extra: Partial<RunCmdOpts>): RunCmdOpts => ({
  kb: (mkdirSync(join(root, "run"), { recursive: true }), join(root, "run", "kb.sqlite")), datasets: "rotation", agent: "stub", iterations: 1,
  eval: "stub", analysis: "stub", quiet: true, seed: seedFile(root),
  modelLang: "python", ...extra,
});

const GOAL = {
  question: "Does the state change between steps at the rate and with the spatial structure seen in the data?",
  hypothesis: "The fields evolve by a local update whose per-step change matches the data in size.",
  criteria: ["the mean size of the per-step change matches the data"],
};
const METRICS = {
  schema: "autosim-metrics/1",
  metrics: [
    { name: "valGoalStepChangeError", title: "step change error", description: "Absolute error of the mean absolute change between consecutive steps", unit: "field units per step", direction: "lower", function: "step_change_error" },
    { name: "valGoalFinalChangeError", title: "final change error", description: "Absolute error of the mean absolute change from the first to the last step", unit: "field units", direction: "lower", function: "final_change_error" },
  ],
};
const MODULE = [
  "import numpy as np",
  "",
  "def _step_change(x):",
  "    return float(np.mean(np.abs(np.diff(x, axis=0)))) if x.shape[0] > 1 else 0.0",
  "",
  "def step_change_error(pred, truth, sample, profile):",
  "    return abs(_step_change(pred) - _step_change(truth))",
  "",
  "def final_change_error(pred, truth, sample, profile):",
  "    start = np.asarray(sample['data_in'], dtype=float)[-1]",
  "    return abs(float(np.mean(np.abs(pred[-1] - start))) - float(np.mean(np.abs(truth[-1] - start))))",
  "",
].join("\n");

/** A fake agent on PATH whose modification call returns the exact rotation reference (with a valid
 *  `proposal.json`); the selection and write-up calls answer briefly. Returns the agent name. */
function referenceAgent(root: string): string {
  const bin = join(root, "bin");
  mkdirSync(bin, { recursive: true });
  const ref = join(root, "reference.py");
  writeFileSync(ref, REFERENCE);
  writeFileSync(join(bin, "goalagent"), [
    "#!/bin/sh",
    'kind="${AUTOSIM_INTERNAL_AGENT_CALL:-generation}"',
    'if [ "$kind" = generation ]; then',
    ...WRITE_PROPOSAL_SH,
    "fi",
    'case "$kind" in',
    "  selection) printf '### DESCRIPTION\\nA rotating field.\\n\\n### SELECTION\\nbuild on the newest version\\n\\n### PARENT\\nnone\\n' > reply.md; cat reply.md ;;",
    "  summary) printf 'A short write-up of the candidate.\\n' > reply.md; cat reply.md ;;",
    `  *) printf '\`\`\`python\\n'; cat ${JSON.stringify(ref)}; printf '\`\`\`\\n' ;;`,
    "esac",
  ].join("\n") + "\n");
  chmodSync(join(bin, "goalagent"), 0o755);
  process.env.PATH = `${bin}:${savedEnv.path ?? ""}`;
  return "goalagent";
}

/** An application directory (a copy of the example template) with the user's goal of `rotation`:
 *  the goal record and, unless `metrics` is false, its metric file and module. */
function goalApp(root: string, o: { metrics?: { file: unknown; module: string } | false } = {}): string {
  const app = join(root, "app");
  cpSync(resolve(REPO, "examples/application-template/autosim"), app, { recursive: true });
  const dir = join(app, "goals", "rotation");
  mkdirSync(join(dir, "metrics"), { recursive: true });
  writeFileSync(join(dir, "goal.json"), JSON.stringify(GOAL));
  const metrics = o.metrics === undefined ? { file: METRICS, module: MODULE } : o.metrics;
  if (metrics) {
    writeFileSync(join(dir, "metrics", "goal.json"), JSON.stringify(metrics.file));
    writeFileSync(join(dir, "metrics", "goal.py"), metrics.module);
  }
  return app;
}

const goalOf = (kbPath: string): GoalState | null => {
  const kb = new KB(kbPath);
  try { const raw = kb.getMeta(goalMetaKey("rotation")); return raw ? JSON.parse(raw) as GoalState : null; } finally { kb.close(); }
};

// Every test here starts the real evaluator; under a loaded suite one call can take more than the
// 5 s default.
describe.skipIf(!available)("a run with the user's goal", { timeout: 60_000 }, () => {
  it("the application's goal: the check enables its metrics, the KB and run.json record it", async () => {
    process.env.AUTOSIM_AGENT_SANDBOX = "none";
    vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    const root = tmp();
    const app = goalApp(root);
    const o = OPTS(root, { app: [app] });
    await runCommand(o);
    const state = goalOf(o.kb)!;
    expect(state.goal).toMatchObject({ datasetId: "rotation", question: GOAL.question });
    expect(state).toMatchObject({ origin: "application", originPath: join(realpathSync(app), "goals", "rotation", "goal.json") });
    // The two change metrics separate the rotating truth from a static field.
    expect(state.metrics.map((m) => m.name)).toEqual(["valGoalStepChangeError", "valGoalFinalChangeError"]);
    const dir = join(root, "run", "problem", "rotation");
    expect(existsSync(join(dir, "goal.json"))).toBe(true);
    expect(JSON.parse(readFileSync(join(dir, "setup", "check.json"), "utf8"))).toMatchObject({ ok: true, cases: 4 });
    const run = JSON.parse(readFileSync(join(root, "run", "run.json"), "utf8")) as { goals: Record<string, unknown>[]; spec: Record<string, unknown> };
    expect(run.spec).not.toHaveProperty("goal");
    expect(run.goals[0]).toMatchObject({ datasetId: "rotation", problemDir: "problem/rotation", contentSha256: state.contentSha256 });
    expect(process.env[PROBLEM_ROOT_ENV]).toBe(join(root, "run", "problem"));
  });

  it("without a goal in the application: no goal, no problem directory, no run.json key, no evaluator variable", async () => {
    vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    process.env[PROBLEM_ROOT_ENV] = "/left/over";
    const root = tmp();
    const o = OPTS(root, {});
    await runCommand(o);
    expect(goalOf(o.kb)).toBeNull();
    expect(existsSync(join(root, "run", "problem"))).toBe(false);
    const run = JSON.parse(readFileSync(join(root, "run", "run.json"), "utf8")) as Record<string, unknown>;
    expect(run).not.toHaveProperty("goals");
    expect(JSON.parse(readFileSync(join(root, "run", "metrics.json"), "utf8"))).not.toHaveProperty("goals");
    expect(readFileSync(join(root, "run", "summary.md"), "utf8")).not.toContain("Scientific goal");
    expect(process.env[PROBLEM_ROOT_ENV]).toBeUndefined();
  });

  it("the real evaluator reports the goal metrics on the admitted program", async () => {
    process.env.AUTOSIM_AGENT_SANDBOX = "none";
    vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    const root = tmp();
    const o = OPTS(root, { app: [goalApp(root)], agent: referenceAgent(root), analysis: "agent", eval: "subprocess" });
    await runCommand(o);
    const state = goalOf(o.kb)!;
    expect(state.goal.question).toBe(GOAL.question);
    const kb = new KB(o.kb);
    try {
      const sims = kb.listSimulations({ datasetId: "rotation" });
      expect(sims.length).toBeGreaterThan(0);
      for (const s of sims) {
        expect(typeof s.metrics.valGoalStepChangeError).toBe("number");
        expect(s.metrics.valGoalStepChangeError as number).toBeLessThan(1e-4);
        expect(typeof s.metrics.valRmse).toBe("number");
      }
    } finally { kb.close(); }
    // metrics.json and summary.md list the goal and the goal metrics of the reported version.
    const metrics = JSON.parse(readFileSync(join(root, "run", "metrics.json"), "utf8")) as { goals: Record<string, { reportedSimulationId: string; valRmse: number; metrics: { name: string; value: number }[] }> };
    const g = metrics.goals.rotation!;
    expect(g.reportedSimulationId).toMatch(/^rotation-s/);
    expect(typeof g.valRmse).toBe("number");
    expect(g.metrics.map((m) => [m.name, typeof m.value])).toEqual([["valGoalStepChangeError", "number"], ["valGoalFinalChangeError", "number"]]);
    const summary = readFileSync(join(root, "run", "summary.md"), "utf8");
    expect(summary).toContain("## Scientific goal per dataset");
    expect(summary).toContain(state.goal.question);
    expect(summary).toMatch(/\| valGoalStepChangeError \| [0-9.e-]+ \| lower \|/);
  }, 30_000);

  it("the goal is in the selection and evaluation prompts of every iteration and the description stays fixed", async () => {
    process.env.AUTOSIM_AGENT_SANDBOX = "none";
    vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    const prompts = (root: string, name: string) => {
      const dir = join(root, "run", "attempts");
      return readdirSync(dir).map((a) => join(dir, a, name)).filter(existsSync).map((f) => readFileSync(f, "utf8"));
    };
    const description = (kbPath: string) => { const kb = new KB(kbPath); try { return kb.getDataset("rotation")!.description; } finally { kb.close(); } };
    const withGoal = tmp();
    const o = OPTS(withGoal, { app: [goalApp(withGoal)], iterations: 3 });
    await runCommand(o);
    const selection = prompts(withGoal, "prompt_selection.md");
    expect(selection.length).toBe(2);
    for (const p of [...selection, ...prompts(withGoal, "prompt_summary.md")]) {
      expect(p).toContain("## The scientific goal of this search");
      expect(p).toContain(GOAL.question);
    }
    expect(description(o.kb)).toBe("Synthetic point-wise temporal rotation");
    delete process.env.AUTOSIM_APP_DIR;
    // Without a goal the selection call rewrites the description, as before.
    const without = tmp();
    const off = OPTS(without, { iterations: 3 });
    await runCommand(off);
    expect(description(off.kb)).toBe("stub description for rotation");
    for (const p of prompts(without, "prompt_selection.md")) expect(p).not.toContain("scientific goal");
  });

  it("autosim evaluate on the KB of a goal run reports the goal metrics", async () => {
    process.env.AUTOSIM_AGENT_SANDBOX = "none";
    const out: string[] = [];
    vi.spyOn(process.stdout, "write").mockImplementation((c) => { out.push(String(c)); return true; });
    vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    const root = tmp();
    const o = OPTS(root, { app: [goalApp(root)], eval: "subprocess" });
    await initCommand(o);
    delete process.env[PROBLEM_ROOT_ENV];
    const program = join(root, "reference.py");
    writeFileSync(program, REFERENCE);
    out.length = 0;
    await evaluateCommand({ program, kb: o.kb, eval: "subprocess" } as Parameters<typeof evaluateCommand>[0]);
    const res = JSON.parse(out.join("")) as { scored: boolean; evaluation: { valForecastSkill: Record<string, number> } };
    expect(res.scored).toBe(true);
    expect(res.evaluation.valForecastSkill.valGoalStepChangeError).toBeLessThan(1e-4);
  });

  it("a dataset without a seeded access code runs without a goal and with a note", async () => {
    vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    const root = tmp();
    const app = join(root, "app");
    mkdirSync(join(app, "goals"), { recursive: true });
    writeFileSync(join(app, "goals", "unseeded.json"), JSON.stringify(GOAL));
    const kb = new KB(join(root, "kb.sqlite"));
    try {
      const out = await prepareRunGoals({ datasets: [{ id: "unseeded" }], kb, bundleDir: root, appDirs: [app] });
      expect(out).toEqual({ states: [], notes: [{ datasetId: "unseeded", note: "the dataset has no seeded access code at setup" }] });
    } finally { kb.close(); }
  });

  it("a goal without metric files carries its text only, and no check runs", async () => {
    vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    const root = tmp();
    const app = join(root, "app");
    mkdirSync(join(app, "goals"), { recursive: true });
    writeFileSync(join(app, "goals", "rotation.json"), JSON.stringify(GOAL));
    const kb = new KB(join(root, "kb.sqlite"));
    try {
      kb.addDataset({ id: "rotation", accessCode: ACCESS, description: "rotation", fieldNames: ["re", "im"] });
      let checks = 0;
      const out = await prepareRunGoals({ datasets: [{ id: "rotation" }], kb, bundleDir: root, appDirs: [app],
        checker: { check: async () => { checks += 1; return { ok: true, cases: 0, metrics: {}, error: null }; } } });
      expect(out.notes).toEqual([]);
      expect(out.states.map((s) => [s.goal.question, s.metrics.length])).toEqual([[GOAL.question, 0]]);
      expect(checks).toBe(0);
    } finally { kb.close(); }
  });

  it("a user's metric that fails the check stays in the goal, with a warning in the notes", async () => {
    process.env.AUTOSIM_AGENT_SANDBOX = "none";
    vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    const root = tmp();
    const app = goalApp(root, { metrics: {
      file: { metrics: [
        { name: "valGoalStep", direction: "lower", function: "step" },
        { name: "valGoalConstant", direction: "lower", function: "constant" },
      ] },
      module: [
        "import numpy as np",
        "def step(pred, truth, sample, profile):",
        "    d = lambda a: float(np.mean(np.abs(np.diff(a, axis=0)))) if a.shape[0] > 1 else 0.0",
        "    return abs(d(pred) - d(truth))",
        "def constant(pred, truth, sample, profile):",
        "    return 1.0",
        "",
      ].join("\n"),
    } });
    const o = OPTS(root, { app: [app] });
    await runCommand(o);
    const state = goalOf(o.kb)!;
    expect(state.metrics.map((m) => m.name)).toEqual(["valGoalStep", "valGoalConstant"]);
    expect(state.metrics.find((m) => m.name === "valGoalConstant")!.warning).toMatch(/static prediction/);
    expect(state.metrics.find((m) => m.name === "valGoalStep")).toMatchObject({ definedCases: 4, checkCases: 4 });
    const run = JSON.parse(readFileSync(join(root, "run", "run.json"), "utf8")) as { goalNotes: { note: string }[] };
    expect(run.goalNotes.map((n) => n.note)).toEqual([expect.stringMatching(/^user metric valGoalConstant stays in the goal although the check found: /)]);
    expect(readFileSync(join(root, "run", "summary.md"), "utf8")).toMatch(/## Goal notes\n\n- rotation: user metric valGoalConstant stays in the goal/);
  }, 60_000);

  it("records where the metric functions ran", async () => {
    process.env.AUTOSIM_AGENT_SANDBOX = "none";
    vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    const root = tmp();
    const o = OPTS(root, { app: [goalApp(root)] });
    try {
      await runCommand(o);
      const run = JSON.parse(readFileSync(join(root, "run", "run.json"), "utf8")) as { metricSandbox: { requested: string; isolation: string } };
      expect(run.metricSandbox.requested).toBe("on");
      expect(["bwrap", "in-parent"]).toContain(run.metricSandbox.isolation);
      expect(goalOf(o.kb)!.metrics).toHaveLength(2);
    } finally { delete process.env.AUTOSIM_INTERNAL_METRIC_SANDBOX; }
  }, 30_000);

  it("init + iter: iter reads the goal back and refuses a changed problem directory", async () => {
    process.env.AUTOSIM_AGENT_SANDBOX = "none";
    vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    const root = tmp();
    const o = OPTS(root, { app: [goalApp(root)], iterations: 2 });
    await initCommand(o);
    clearActiveGoals();
    delete process.env[PROBLEM_ROOT_ENV];
    await iterCommand({ kb: o.kb, quiet: true });
    expect(process.env[PROBLEM_ROOT_ENV]).toBe(join(root, "run", "problem"));
    writeFileSync(join(root, "run", "problem", "rotation", "goal.json"), "{}");
    await expect(iterCommand({ kb: o.kb, quiet: true })).rejects.toThrow(/changed since `autosim init`/);
  });
});
