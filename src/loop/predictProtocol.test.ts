// The `predict` protocol through the control plane: schema, KB round trip, eval requests, admission,
// prompts and run records. The loop tests use the real Python evaluator on a hermetic temporary
// application (`driven_oscillator_response`, Python candidates; Julia needs bubblewrap).

import { afterAll, beforeAll, describe, it, expect } from "vitest";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { AgentAnalysis } from "../analysis/agent.js";
import { renderAgentSkill } from "../analysis/skill.js";
import { KB } from "../kb/store.js";
import { SubprocessEvalClient } from "../eval/subprocess.js";
import type { EvalClient } from "../eval/client.js";
import type { EvalRequest } from "../protocol/evalProtocol.js";
import { withProblemProtocol } from "../eval/protocolClient.js";
import { ProblemProtocol, protocolKind } from "../protocol/problemProtocol.js";
import { SeedFile } from "../protocol/seed.js";
import { seedInto } from "../cli/commands/seed.js";
import { RunSpec } from "../protocol/runspec.js";
import type { AnalysisContext, AnalysisMethod, AnalysisResult } from "../analysis/method.js";
import { buildAgentPromptDetailed } from "../analysis/prompt.js";
import { buildSelectionPrompt } from "../analysis/selectionPrompt.js";
import { buildSummaryPrompt } from "../analysis/summaryPrompt.js";
import { refitTableLines } from "../analysis/predictContract.js";
import { extractRollout } from "../analysis/extract.js";
import { evaluateMc } from "../selection/criterion.js";
import { runDiscovery } from "./discovery.js";
import { protocolIterationOverrides } from "./predictProtocol.js";

const REPO = process.cwd();
const PY = process.env.AUTOSIM_EVAL_PYTHON ?? (existsSync(resolve(REPO, ".venv/bin/python")) ? resolve(REPO, ".venv/bin/python") : "python3");
const ID = "driven_oscillator_response";
const PREDICT = { kind: "predict", entry: "predict", inputs: ["x"], outputs: ["y"] } as const;

const EXACT = `
import numpy as np
def predict(x):
    omega, zeta = x[:, 0], x[:, 1]
    amplitude = 1.0 / np.sqrt((1.0 - omega**2) ** 2 + (2.0 * zeta * omega) ** 2)
    phase = np.arctan2(2.0 * zeta * omega, 1.0 - omega**2)
    return np.stack([amplitude, phase], axis=1)
`;
const WRONG_SHAPE = `
import numpy as np
def predict(x):
    return np.zeros((x.shape[0], 3))
`;
const NON_FINITE = `
import numpy as np
def predict(x):
    y = np.ones((x.shape[0], 2))
    y[0, 0] = np.nan
    return y
`;

function createHermeticPredictApp(root: string): string {
  const app = join(root, "autosim");
  mkdirSync(join(app, "access"), { recursive: true });
  mkdirSync(join(app, "descriptions"), { recursive: true });
  mkdirSync(join(app, "metrics"), { recursive: true });
  writeFileSync(join(app, "__init__.py"), [
    'NAME = "predict-example"',
    "def problems(registry):",
    "    yield registry.ProblemSpec(",
    `        problem_id=${JSON.stringify(ID)},`,
    `        well_dataset_name=${JSON.stringify(ID)},`,
    '        protocol="predict",',
    '        entry_function="predict",',
    '        input_names=["x"],',
    '        output_names=["y"],',
    `        access_file=${JSON.stringify(`access/${ID}.py`)},`,
    '        physics_tags=["synthetic", "oscillator", "resonance", "regression"],',
    '        metric_kind="oscillator",',
    '        display_name="Example: driven damped oscillator response",',
    "    )",
    "",
  ].join("\n"));
  writeFileSync(join(app, "access", `${ID}.py`), [
    "import os",
    "import numpy as np",
    'N_EXAMPLES = {"train": 256, "val": 128, "test": 128}',
    '_SPLIT_OFFSET = {"train": 0, "val": 1, "test": 2}',
    "def _law(omega, zeta):",
    "    amplitude = 1.0 / np.sqrt((1.0 - omega**2) ** 2 + (2.0 * zeta * omega) ** 2)",
    "    phase = np.arctan2(2.0 * zeta * omega, 1.0 - omega**2)",
    "    return amplitude, phase",
    "def _split(name, seed):",
    "    rng = np.random.default_rng(1000 * seed + _SPLIT_OFFSET[name])",
    "    n = N_EXAMPLES[name]",
    "    omega = rng.uniform(0.1, 3.0, size=n)",
    "    zeta = np.exp(rng.uniform(np.log(0.05), np.log(1.0), size=n))",
    "    amplitude, phase = _law(omega, zeta)",
    "    amplitude = amplitude * (1.0 + 0.02 * rng.standard_normal(n))",
    "    phase = phase + 0.02 * rng.standard_normal(n)",
    '    return [{"inputs": {"x": np.array([omega[i], zeta[i]])}, "targets": {"y": np.array([amplitude[i], phase[i]])}} for i in range(n)]',
    "def load_samples():",
    '    seed = int(os.environ.get("AUTOSIM_INTERNAL_EVAL_SEED", "0"))',
    '    wanted = [s for s in os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test").split(",") if s]',
    '    return {name: _split(name, seed) for name in N_EXAMPLES if name in wanted or name == "val"}',
    "",
  ].join("\n"));
  writeFileSync(join(app, "descriptions", `${ID}.md`), "Steady-state response of a driven, damped linear oscillator.\n");
  writeFileSync(join(app, "metrics", "oscillator.json"), JSON.stringify({
    metrics: [
      { name: "valRmse", builtin: true, direction: "lower", unit: "mixed",
        description: "Root mean square error over both outputs and all validation examples" },
      { name: "valGainRelError", function: "gain_rel_error", direction: "lower", unit: "fraction",
        description: "Mean relative error of the steady-state gain" },
    ],
    penalties: { variance: false, dynamics: false },
  }));
  writeFileSync(join(app, "metrics", "oscillator.py"), [
    "import numpy as np",
    "def gain_rel_error(pred, truth, sample, profile):",
    "    p = float(np.asarray(pred, dtype=float)[0])",
    "    t = float(np.asarray(truth, dtype=float)[0])",
    "    return abs(p - t) / max(abs(t), 1e-6)",
    "",
  ].join("\n"));
  return app;
}

function generateSeed(appDir: string): SeedFile | null {
  const out = spawnSync(PY, ["py/seed_kb.py"], {
    cwd: REPO, env: { ...process.env, AUTOSIM_APP_DIR: appDir, AUTOSIM_INTERNAL_SIM_LANG: "python" }, encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  if (out.status !== 0) return null;
  return SeedFile.parse(JSON.parse(out.stdout));
}

const available = spawnSync(PY, ["-c", "import numpy"], { cwd: resolve(REPO, "py") }).status === 0;

describe("problem protocol schema", () => {
  it("parses rollout and predict and refuses an unknown kind or a reserved entry name", () => {
    expect(ProblemProtocol.parse({ kind: "rollout" }).kind).toBe("rollout");
    expect(ProblemProtocol.parse({ kind: "predict", inputs: ["x"], outputs: ["y"] })).toEqual({ ...PREDICT });
    expect(() => ProblemProtocol.parse({ kind: "graph" })).toThrow();
    expect(() => ProblemProtocol.parse({ kind: "predict", entry: "rollout", inputs: ["x"], outputs: ["y"] })).toThrow();
    expect(() => ProblemProtocol.parse({ kind: "predict", inputs: [], outputs: ["y"] })).toThrow();
    expect(protocolKind(null)).toBe("rollout");
  });

  it("round-trips through the KB; a dataset without a protocol reads as rollout", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "p", accessCode: "", protocol: PREDICT });
    kb.addDataset({ id: "r", accessCode: "" });
    expect(kb.getDataset("p")?.protocol).toEqual(PREDICT);
    expect(kb.getDataset("r")?.protocol).toBeNull();
    kb.close();
  });

  it("adds the dataset protocol to eval requests and leaves rollout requests unchanged", async () => {
    const seen: EvalRequest[] = [];
    const inner: EvalClient = { evaluate: async (req) => { seen.push(req); return { ran: false } as never; } };
    const kb = { getDataset: (id: string) => (id === "p" ? { protocol: PREDICT } : { protocol: null }) };
    const client = withProblemProtocol(inner, kb);
    expect(withProblemProtocol(client, kb)).toBe(client);
    await client.evaluate({ datasetId: "p" } as EvalRequest);
    await client.evaluate({ datasetId: "r" } as EvalRequest);
    expect(seen[0]!.protocol).toEqual(PREDICT);
    expect("protocol" in seen[1]!).toBe(false);
  });

  it("switches off the trajectory features for a predict dataset only", () => {
    expect(protocolIterationOverrides({ protocol: null })).toEqual({});
    const off = protocolIterationOverrides({ protocol: PREDICT });
    expect(off).not.toHaveProperty("workbenchMode");
    expect(off).not.toHaveProperty("rolloutDir");
    expect(off).toMatchObject({
      visionState: undefined,
      horizonState: undefined,
      inertState: undefined,
      selectionHorizon: undefined,
      nScoredFields: undefined,
      referenceControls: undefined,
    });
  });
});

describe("predict prompt and extraction", () => {
  const ctx = (language: string): AnalysisContext => ({
    datasetId: ID, description: "d", agent: "a", bestSimulation: null, relatedSimulations: [],
    crossDatasetSimulations: [], deadEnds: [], iteration: 0, language,
    predict: { ...PREDICT },
  });
  for (const language of ["python", "julia"]) {
    it(`${language}: states the entry function and no rollout wording`, () => {
      const p = buildAgentPromptDetailed(ctx(language), { kbTools: true }).text;
      expect(p).toContain(language === "julia" ? "function predict(x)" : "def predict(x):");
      expect(p).toMatch(/fit\(train\)/);
      expect(p).not.toMatch(/rollout|n_steps|initial_window|\bdt\b|time loop/i);
    });
  }

  it("shows the parent's refit table and no rollout wording with a parent, calibrations and llm output", () => {
    const parent = {
      id: `${ID}-s001`, runCode: EXACT, notes: "", tags: [], language: "python",
      metrics: { trainRmse: 0.02, valRmse: 0.03, "refit::train_p1::param::a": 0.996, "refit::train_p2::param::a": 1.505,
        "refit::train_p1::valRmse": 0.026, "refit::train_p2::valRmse": 0.485, valRefitGainScaleChange: 0.509 },
    } as never;
    const base = { ...ctx("python"), predict: { ...PREDICT, refitSplits: ["train_p1", "train_p2"] }, bestSimulation: parent,
      calibrations: [{ id: "c1", code: "def fit(train):\n    pass\n", notes: "", fromSimulationId: `${ID}-s001` }] } as never;
    const p = buildAgentPromptDetailed(base, { kbTools: true }).text;
    expect(p).toContain("| a | 0.996 | 1.505 |");
    expect(p).toContain("valRefitGainScaleChange = 0.509");
    expect(p).toContain("RMSE over the outputs — feedback(train)=0.02, val(selection)=0.03");
    expect(p).not.toMatch(/rollout|n_steps|initial_window|\bdt\b|time loop|ODE integrator/i);
  });

  it("selection and summary prompts of a predict problem", () => {
    const sel = buildSelectionPrompt({
      datasetId: ID, description: "d", journal: null, tree: [], deadEnds: [], discovered: [],
      metricBests: [], analyses: [], language: "python", iteration: 1,
      refitTables: refitTableLines({ id: "s1", metrics: { "refit::p1::param::k": 2, "refit::p1::valRmse": 0.1 } }, ["p1"], "### s1"),
    } as never);
    expect(sel).toContain("## Fits on the declared training subsets");
    expect(sel).toContain("| k | 2 |");
    const sum = (entryFunction?: string) => buildSummaryPrompt({
      datasetId: ID, admitted: true, tier: "error_bounded", runCode: EXACT, language: "python", metrics: [],
      ...(entryFunction ? { entryFunction } : {}),
    } as never);
    expect(sum("predict")).toContain("in which outputs or which examples");
    expect(sum()).toContain("where in the field or the rollout");
  });

  it("states unscored extra outputs in the contract", () => {
    for (const language of ["python", "julia"]) {
      const p = buildAgentPromptDetailed({ ...ctx(language), predict: { ...PREDICT, extraOutputs: { y_sd: "y" } } }, {}).text;
      expect(p).toContain("for `y` and `y_sd`");
      expect(p).toContain("Also return `y_sd` (the per-example shape of `y`)");
    }
    expect(() => ProblemProtocol.parse({ kind: "predict", inputs: ["x"], outputs: ["y"], extraOutputs: { "y sd": "y" } })).toThrow();
  });

  it("renders a predict training workspace section without rollout wording", () => {
    const p = buildAgentPromptDetailed(ctx("python"), {
      kbTools: true,
      trainWorkspace: {
        dir: "/tmp/train",
        datasetId: ID,
        protocol: "predict",
        nSamples: 64,
        fieldNames: ["y"],
        staticFieldNames: [],
        scalarNames: [],
        inputShape: [],
        outputShape: [],
        rolloutHorizon: 0,
        entry: "predict",
        inputNames: ["x"],
        outputNames: ["y"],
        inputShapes: { x: [2] },
        outputShapes: { y: [2] },
      },
    }).text;
    expect(p).toContain("./train_data/");
    expect(p).toContain("64 examples");
    expect(p).toContain("x=[2]");
    expect(p).toContain("y=[2]");
    expect(p).toContain("load_train_samples()");
    expect(p).toContain("./train_data/eval_train.py");
    expect(p).not.toMatch(/rollout|n_steps|initial_window|\bdt\b|time loop|ODE integrator/i);
  });

  it("extracts a candidate by its declared entry function", () => {
    expect(extractRollout("```python\n" + EXACT + "```", "python", "predict")).toContain("def predict");
    expect(extractRollout("```python\n" + EXACT + "```", "python")).toBeNull();
    expect(extractRollout("```julia\nfunction predict(x)\n  x\nend\n```", "julia", "predict")).toContain("function predict");
  });
});

/** Emits the scripted candidates in order and records the context each call received. */
class ScriptedAnalysis implements AnalysisMethod {
  readonly name = "scripted";
  readonly contexts: AnalysisContext[] = [];
  constructor(private readonly codes: string[]) {}
  async run(ctx: AnalysisContext): Promise<AnalysisResult> {
    this.contexts.push(ctx);
    const runCode = this.codes[this.contexts.length - 1] ?? this.codes.at(-1)!;
    return {
      candidate: { attemptId: ctx.attemptId, tags: ["numerical"], runCode, language: "python", notes: "scripted" },
      comparedSimulationIds: [], findings: "scripted", parents: [],
    };
  }
}

describe.skipIf(!available)("predict protocol through the loop (real evaluator)", () => {
  let appRoot: string;
  let appDir: string;
  let previous: string | undefined;
  beforeAll(() => {
    previous = process.env.AUTOSIM_APP_DIR;
    appRoot = mkdtempSync(join(tmpdir(), "autosim-predict-app-"));
    appDir = createHermeticPredictApp(appRoot);
    process.env.AUTOSIM_APP_DIR = appDir;
  });
  afterAll(() => {
    if (previous === undefined) delete process.env.AUTOSIM_APP_DIR; else process.env.AUTOSIM_APP_DIR = previous;
    rmSync(appRoot, { recursive: true, force: true });
  });

  it("admits the correct program and rejects the wrong-shape and non-finite ones, with no temporal gate", async () => {
    const seed = generateSeed(appDir);
    expect(seed).not.toBeNull();
    const ds = seed!.datasets.find((d) => d.id === ID)!;
    expect(ds.protocol).toEqual(PREDICT);
    expect(seed!.datasets.filter((d) => d.protocol).map((d) => d.id)).toEqual([ID]);

    const kb = new KB(":memory:");
    seedInto(kb, seed!, { only: new Set([ID]) });
    expect(kb.getDataset(ID)?.protocol).toEqual(PREDICT);
    const requests: EvalRequest[] = [];
    const real = new SubprocessEvalClient({ python: PY });
    const evalClient: EvalClient = { evaluate: (req) => { requests.push(req); return real.evaluate(req); } };
    const method = new ScriptedAnalysis([EXACT, WRONG_SHAPE, NON_FINITE]);
    const spec = RunSpec.parse({
      id: "predict-loop", datasets: [{ id: ID }], agent: "scripted", iterations: 3, modelLang: "python",
    });
    const result = await runDiscovery({ kb, evalClient, method }, spec, {});

    expect(result.iterations.map((i) => i.tier)).toEqual(["error", "none", "execution"]);
    expect(result.iterations.map((i) => i.admitted)).toEqual([true, false, true]);
    // Every request carried the protocol; the first is the train-mean startup control.
    expect(requests.every((r) => r.protocol?.kind === "predict")).toBe(true);
    expect(requests[0]!.control).toBe("train_mean");
    // The agent context carries the predict declaration.
    expect(method.contexts.every((c) => c.predict?.entry === "predict")).toBe(true);
    const best = kb.bestSimulation(ID)!;
    expect(best.metrics?.valGainRelError).toBeGreaterThan(0);
    expect(best.metrics?.valRmse).toBeLessThan(0.1);
    kb.close();
  }, 120_000);

  it("fits an admitted program once per refit split and stores the fits", async () => {
    const seed = generateSeed(appDir)!;
    const ds = seed.datasets.find((d) => d.id === ID)!;
    const periods = ds.accessCode + [
      "", "_load = load_samples", "def load_samples():", "    d = _load()", "    tr = d['train']",
      "    d['train_p1'] = tr[:128]",
      "    d['train_p2'] = [{'inputs': e['inputs'], 'targets': {'y': e['targets']['y'] * [1.5, 1.0]}} for e in tr[128:]]",
      "    d['val_p2'] = [{'inputs': e['inputs'], 'targets': {'y': e['targets']['y'] * [1.5, 1.0]}} for e in d['val'][64:]]",
      "    return d", "",
    ].join("\n");
    const kb = new KB(":memory:");
    kb.addDataset({ id: ID, accessCode: periods, description: "d", fieldNames: ["y"],
      protocol: { ...PREDICT, refitSplits: ["train_p1", "train_p2"], refitScoring: { train_p1: ["val_p2"] } } });
    const traces: unknown[] = [];
    const fitted = `
import numpy as np
_p = {"a": 1.0}
def _law(x):
    w, z = x[:, 0], x[:, 1]
    return np.stack([1.0 / np.sqrt((1 - w**2) ** 2 + (2 * z * w) ** 2), np.arctan2(2 * z * w, 1 - w**2)], axis=1)
def fit(train):
    g = _law(train["inputs"]["x"])[:, 0]
    _p["a"] = float(np.dot(g, train["targets"]["y"][:, 0]) / np.dot(g, g))
def parameters():
    return {"a": _p["a"]}
def predict(x):
    y = _law(x)
    y[:, 0] *= _p["a"]
    return y
`;
    const spec = RunSpec.parse({ id: "predict-refit", datasets: [{ id: ID }], agent: "scripted", iterations: 1, modelLang: "python" });
    await runDiscovery({ kb, evalClient: new SubprocessEvalClient({ python: PY }), method: new ScriptedAnalysis([fitted]) },
      spec, { onTrace: (e) => traces.push(e) });
    const sim = kb.bestSimulation(ID)!;
    expect(sim.metrics?.["refit::train_p1::valRmse"]).toBeLessThan(sim.metrics?.["refit::train_p2::valRmse"] ?? 0);
    expect(sim.metrics?.["refit::train_p1::valGainRelError"]).toBeGreaterThan(0);
    // The held-out test pass fits the program on train as admitted (no horizon to pin under predict).
    expect(sim.metrics?.terminalFitSkipped).toBeUndefined();
    expect(sim.metrics?.testRmse).toBeLessThan(0.1);
    const ev = (traces[0] as { eval: { refits?: Record<string, { parameters: { a: number } }> } }).eval;
    expect(ev.refits?.train_p2?.parameters.a).toBeCloseTo(1.5, 1);
    expect(sim.metrics?.["refit::train_p2::param::a"]).toBeCloseTo(1.5, 1);
    // Cross-period scoring: the period-1 fit scored on period 2's held-out examples.
    expect(sim.metrics?.["refit::train_p1::on::val_p2::rmse"]).toBeGreaterThan(sim.metrics?.["refit::train_p1::valRmse"] ?? 1);
    expect(sim.metrics?.["refit::train_p1::on::val_p2::valGainRelError"]).toBeGreaterThan(0.1);
    expect(refitTableLines(sim, ["train_p1", "train_p2"], "h").some((l) => l.startsWith("| RMSE on val_p2 |"))).toBe(true);
    kb.close();
  }, 120_000);

  it("gives each admission tier its expected verdict on real responses", async () => {
    const seed = generateSeed(appDir)!;
    const ds = seed.datasets.find((d) => d.id === ID)!;
    const client = new SubprocessEvalClient({ python: PY });
    const ev = (runCode: string) => client.evaluate({
      simulationId: "t", datasetId: ID, runCode, language: "python", usedCapabilities: [],
      accessCode: ds.accessCode, comparisonCode: "", fieldNames: ["y"], staticFieldNames: [],
      exposeStaticFields: false, splits: ["val"], fit: true, feedback: true, objective: "rmse",
      protocol: ds.protocol,
    });
    const [good, shape, nonFinite] = await Promise.all([ev(EXACT), ev(WRONG_SHAPE), ev(NON_FINITE)]);
    expect(good.protocol).toBe("predict");
    expect(good.notApplicable).toContain("amplitude band");
    expect(evaluateMc(good)).toEqual({ admit: true, tier: "error" });
    expect(evaluateMc(shape)).toEqual({ admit: false, tier: "none" });
    expect(evaluateMc(nonFinite)).toEqual({ admit: true, tier: "execution" });
  }, 120_000);
});

describe.skipIf(process.platform === "win32")("agent adapter on a predict problem (fake agent)", () => {
  let binDir: string;
  beforeAll(() => {
    binDir = mkdtempSync(join(tmpdir(), "autosim-predict-fakebin-"));
    const agent = join(binDir, "predict-agent");
    writeFileSync(agent, [
      "#!/bin/sh",
      "id=$(grep -oE 'Automatic observation id\\(s\\): [A-Za-z0-9_-]+' | head -1 | awk '{print $4}')",
      "echo \"ENTRY_FN=${AUTOSIM_INTERNAL_ENTRY_FUNCTION:-unset}\"",
      "find . -type f | sort",
      "cat > simulation.py <<'EOF'",
      "import numpy as np",
      "def predict(x):",
      "    return np.zeros((x.shape[0], 2))",
      "EOF",
      "printf '{\"parentSimulationIds\": [], \"observationIds\": [\"%s\"], \"hypothesis\": \"The response peaks near a frequency ratio of one.\", \"change\": \"a closed-form transfer function\", \"expectedChanges\": {\"valRmse\": \"decrease\"}}' \"$id\" > proposal.json",
      "",
    ].join("\n"));
    chmodSync(agent, 0o755);
  });
  afterAll(() => rmSync(binDir, { recursive: true, force: true }));

  it("uses the predict profile as the automatic observation, writes no skill tree, sets entry env, extracts the entry", async () => {
    const bundle = renderAgentSkill({
      language: "python", staticFields: false, observe: true, mc: "execution",
      pythonLibs: ["numpy"],
    });
    let profileRequests = 0;
    const analysis = new AgentAnalysis({
      env: { PATH: `${binDir}:${process.env.PATH ?? ""}` }, sandbox: false, agentSkill: bundle,
      observationTools: true,
      loadObservationProfile: async () => {
        profileRequests += 1;
        return {
          protocol: "autosim.observation/v1", status: "complete", datasetId: ID, toolName: "profile",
          toolVersion: "predict-observation/1", scope: "train", parameters: {},
          measurements: { examples: 256, inputs: { x: { shape: [2] } }, targets: { y: { shape: [2] } } },
          summary: "256 training examples", applicability: { status: "valid", reason: "predict" },
          artifactRefs: [], provenance: { protocol: "predict" },
        };
      },
    });
    const r = await analysis.run({
      datasetId: ID, description: "d", agent: "predict-agent", bestSimulation: null, relatedSimulations: [],
      deadEnds: [], iteration: 0, language: "python", predict: { ...PREDICT },
    });
    expect(profileRequests).toBe(1);
    expect(r.candidate.runCode).toContain("def predict");
    expect(r.candidate.transcript ?? "").toContain("ENTRY_FN=predict");
    expect(r.candidate.transcript ?? "").not.toContain("AGENTS.md");
    expect(r.candidate.promptProvenance?.skill).toBeUndefined();
    expect(r.candidate.exposedObservations?.[0]?.toolName).toBe("profile");
    expect(r.candidate.exposedObservations?.[0]?.artifactRefs).toEqual([]);
    expect(r.candidate.proposal?.observationIds).toEqual([r.candidate.exposedObservations?.[0]?.id]);
  });
});
