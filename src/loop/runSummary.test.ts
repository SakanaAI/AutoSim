import { describe, it, expect, vi } from "vitest";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  datasetHeads, fittedOf, headMarkdown, headText, iterationMetricsText, iterationRmseText, metricRows, stopLine, type DatasetHead,
} from "./runSummary.js";
import { MetricDisplay } from "../config/application.js";
import { RunBundle } from "./bundle.js";
import { KB } from "../kb/store.js";
import type { DiscoveryResult } from "./types.js";

const result = (over: Partial<DiscoveryResult> = {}): DiscoveryResult =>
  ({ runId: "r", iterations: [], admitted: 0, rejected: 0, ...over }) as DiscoveryResult;

const head = (over: Partial<DatasetHead> = {}): DatasetHead => ({
  datasetId: "wave", simulationId: "wave-s002",
  program: "attempts/11111111-2222-3333-4444-555555555555/candidate.py",
  writeup: "attempts/11111111-2222-3333-4444-555555555555/reply_summary.md",
  writeupText: "Exact advection with damping.", valRmse: 2.4e-7, testRmse: 3.1e-7, persistenceValRmse: 0.0812,
  event: null, valRmsePerChannel: [], fitted: null, description: null,
  iterationsUsed: 1, iterationsBudget: 2, solved: true, ...over,
});

describe("the run head", () => {
  it("says why a dataset ended: solved at iteration N of M, or the iterations it spent", () => {
    const md = headMarkdown("r", result(), [head(), head({ datasetId: "other", solved: false, iterationsUsed: 2 })]).join("\n");
    expect(md).toContain("- iterations: stopped early: solved at iteration 1 of 2");
    expect(md).toContain("Iterations are counted from 1 within each dataset, here and in the run log");
    expect(md).toContain("- iterations: 2 of 2 iterations");
    expect(md).toContain("- val RMSE 2.400e-7 (persistence 0.0812), test RMSE 3.100e-7");
    expect(md).toContain("- program: [attempts/11111111-2222-3333-4444-555555555555/candidate.py]");
    expect(md).toContain("> Exact advection with damping.");
  });

  it("keeps the result line of a stop short: status and exit code, the cause and fix in the error's section", () => {
    const error = {
      kind: "agentAuthentication" as const, message: "API Error: 401 OAuth token has expired", fix: "log in again with `claude auth login`",
      where: { step: "generation", datasetId: "wave", iteration: 1 }, at: "2026-12-04T00:00:00.000Z", resumable: true, exitCode: 26,
    };
    const stopped = result({ status: "agentFailure", statusDetail: "agent authentication failed at the generation call: API Error: 401 OAuth token has expired", error });
    const md = headMarkdown("r", stopped, [head({ simulationId: null, solved: false })]);
    expect(md[2]).toBe("Result: stopped (agentFailure, exit code 26); the cause and the fix are in the section \"Why the run stopped\".");
    expect(md.join("\n").match(/OAuth token has expired/g)).toHaveLength(1);
    expect(md).toContain("Fix: log in again with `claude auth login`");
    expect(headText("/runs/a", stopped, []).split("\n")[0])
      .toBe("run stopped (agentFailure, exit code 26); the cause and the fix are in the [error] lines above; bundle /runs/a");
    // A stop without a run error keeps its detail on the line.
    expect(stopLine({ status: "stalledSearch", statusDetail: "5 rejections" })).toBe("stopped (stalledSearch): 5 rejections");
  });

  it("names a dataset without an admitted version", () => {
    const text = headText("/runs/a", result(), [head({ simulationId: null, program: null, writeup: null, solved: false })]);
    expect(text).toContain("wave: 1 of 2 iterations");
    expect(text).toContain("reported version: none (no version was admitted)");
    expect(text).toContain("summary: /runs/a/summary.md");
  });

  it("prints the absolute paths of the program and write-up at the end of a run", () => {
    const text = headText("/runs/a", result(), [head()]);
    expect(text.split("\n")[0]).toBe("run completed; bundle /runs/a");
    expect(text).toContain("  program:  /runs/a/attempts/11111111-2222-3333-4444-555555555555/candidate.py");
    expect(text).toContain("  write-up: /runs/a/attempts/11111111-2222-3333-4444-555555555555/reply_summary.md");
  });

  it("shows the fitted values, the RMSE per channel and the latest dataset description", () => {
    const h = head({
      event: "attempts/a1/event.json",
      fitted: { source: "fit() return", text: "alpha=1, beta=1, gamma=0.5/s ...", cut: true },
      valRmsePerChannel: [{ channel: "density", valRmse: 19.09, persistence: 19.1 }, { channel: "pressure", valRmse: 0.0319, persistence: null }],
      description: { text: "One-dimensional advection.\nControl a is the speed.", file: "attempts/a2/reply_selection.md", iteration: 2 },
    });
    const md = headMarkdown("r", result(), [h]).join("\n");
    expect(md).toContain("- val RMSE per channel: density 19.09 (persistence 19.1), pressure 0.0319\n");
    expect(md).toContain("- fitted values (fit() return): alpha=1, beta=1, gamma=0.5/s ... (whole value: `eval.fitReturn` in [attempts/a1/event.json](attempts/a1/event.json))");
    expect(md).toContain("Latest dataset description, written by the selection call of iteration 2 (full text: " +
      "[attempts/a2/reply_selection.md](attempts/a2/reply_selection.md)):\n\n> One-dimensional advection.\n> Control a is the speed.");
    const text = headText("/runs/a", result(), [h]);
    expect(text).toContain("  val RMSE per channel: density 19.09 (persistence 19.1), pressure 0.0319\n");
    expect(text).toContain("  fitted values (fit() return): alpha=1, beta=1, gamma=0.5/s ...\n");
    expect(text).toContain("  latest dataset description: /runs/a/attempts/a2/reply_selection.md\n");
    // One scored channel: the pooled value is the channel's, and no per-channel line is printed.
    expect(headMarkdown("r", result(), [head()]).join("\n")).not.toContain("per channel");
  });

  it("reads the fitted values, the per-channel values and the description from the bundle and the KB", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-head-"));
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "wave" });
    kb.addSimulation({ id: "wave-s001", datasetId: "wave", runCode: "x",
      metrics: { valRmse: 0.5, "valRmsePerChannel::u": 0.1, "valRmsePerChannel::v": 0.7 } });
    kb.addJournalEntry({ datasetId: "wave", iteration: 1, datasetIteration: 1, kind: "selection", attemptId: "a2",
      text: "next: refine", description: "A wave moving right. ".repeat(40) });
    for (const a of ["a1", "a2"]) mkdirSync(join(dir, "attempts", a), { recursive: true });
    writeFileSync(join(dir, "attempts", "a1", "event.json"), "{}");
    writeFileSync(join(dir, "attempts", "a2", "reply_selection.md"), "### DESCRIPTION\n");
    writeFileSync(join(dir, "trace.jsonl"), JSON.stringify({
      datasetId: "wave", simulationId: "wave-s001", attemptId: "a1", decision: { admitted: true },
      eval: { controlPersistenceValRmse: 0.9, controlPersistenceValRmsePerChannel: { u: 0.8, v: 1.0 },
        fitReturn: "c=1.0018", fitParameters: null },
    }) + "\n");
    try {
      const [h] = datasetHeads(dir, kb, result({ iterations: [{ datasetId: "wave" }] } as never), new Set(), 2);
      expect(h!.fitted).toEqual({ source: "fit() return", text: "c=1.0018", cut: false });
      expect(h!.event).toBe("attempts/a1/event.json");
      expect(h!.valRmsePerChannel).toEqual([
        { channel: "u", valRmse: 0.1, persistence: 0.8 }, { channel: "v", valRmse: 0.7, persistence: 1.0 }]);
      expect(h!.description!.file).toBe("attempts/a2/reply_selection.md");
      expect(h!.description!.iteration).toBe(2);
      expect(h!.description!.text.length).toBeLessThan(410);
      expect(h!.description!.text.endsWith("right. ...")).toBe(true);
    } finally { kb.close(); }
  });

  it("prefers the parameters() result over the fit() return", () => {
    expect(fittedOf({ fitParameters: { alpha: 1, beta: 0.5 }, fitReturn: "text" }))
      .toEqual({ source: "parameters()", text: "alpha=1, beta=0.5", cut: false });
    expect(fittedOf({ fitParameters: { nested: { a: 1 } } })!.text).toBe('{"nested":{"a":1}}');
    expect(fittedOf({ fitParameters: null, fitReturn: "None" })).toBeNull();
    expect(fittedOf({ fitParameters: {}, fitReturn: "" })).toBeNull();
    expect(fittedOf(undefined)).toBeNull();
  });

  it("states a stopped run with its status and reason", () => {
    expect(stopLine({ status: "stalledSearch", statusDetail: "5 consecutive iterations" }))
      .toBe("stopped (stalledSearch): 5 consecutive iterations");
    expect(stopLine({})).toBe("completed");
  });

  it("formats all four held-out test statuses explicitly in Markdown and plain text", () => {
    const cases: Array<[Partial<DatasetHead>, string]> = [
      [{ testRmse: 0.12, testStatus: "scored_fitted", testFitFallback: false, testReason: null }, "test RMSE 0.12 (fitted)"],
      [{ testRmse: 0.34, testStatus: "scored_unfitted", testFitFallback: false, testReason: "candidate defines no fit()" }, "test RMSE 0.34 (unfitted; candidate defines no fit())"],
      [{ testRmse: 0.56, testStatus: "scored_unfitted", testFitFallback: true, testReason: "admissionHorizon missing; fit() skipped" }, "test RMSE 0.56 (unfitted fallback: admissionHorizon missing; fit() skipped)"],
      [{ testRmse: null, testStatus: "failed", testFitFallback: false, testReason: "test rollout diverged" }, "test RMSE failed (test rollout diverged)"],
      [{ testRmse: null, testStatus: "not_run", testFitFallback: false, testReason: "dataset has no test split" }, "test RMSE not run (dataset has no test split)"],
    ];
    for (const [over, expected] of cases) {
      const h = head(over);
      expect(headMarkdown("r", result(), [h]).join("\n")).toContain(expected);
      expect(headText("/runs/a", result(), [h])).toContain(expected);
    }
  });
});

describe("the solved stop on the run's log", () => {
  it("prints a plain line naming the iteration of the budget", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-solved-"));
    const lines: string[] = [];
    const spy = vi.spyOn(process.stderr, "write").mockImplementation((c) => { lines.push(String(c)); return true; });
    try {
      new RunBundle(join(dir, "kb.sqlite")).recordSolved("wave", {
        solved: true, criterion: "per-channel", threshold: 1e-4, pooledValRmse: 1e-6, perChannel: { u: 1e-6 }, breaching: [],
      }, { iteration: 1, of: 2 });
    } finally { spy.mockRestore(); }
    expect(lines[0]).toBe("[solved] wave: stopped early: solved at iteration 1 of 2 (every scored channel at or below val RMSE 0.0001)\n");
  });

  it("puts the solved line into summary.md", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-solved-summary-"));
    const kbPath = join(dir, "kb.sqlite");
    const kb = new KB(kbPath);
    kb.addDataset({ id: "wave" });
    const bundle = new RunBundle(kbPath);
    const spy = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    try {
      bundle.adoptSpec({ id: "r", datasets: [{ id: "wave" }], agent: "a", iterations: 3 } as never);
      bundle.recordSolved("wave", {
        solved: true, criterion: "per-channel", threshold: 1e-4, pooledValRmse: 1e-6, perChannel: {}, breaching: [],
      }, { iteration: 1, of: 3 });
      bundle.finalize(result({ iterations: [{ iteration: 0, datasetId: "wave", agent: "a", simulationId: "wave-s001",
        admitted: false, ran: true, tier: "none", valRmse: null, superseded: [], analysisId: null, message: "m" }] } as never), kb);
    } finally { spy.mockRestore(); kb.close(); }
    expect(readFileSync(join(dir, "summary.md"), "utf8")).toContain("- iterations: stopped early: solved at iteration 1 of 3");
  });
});

describe("progress and diagnostic lines", () => {
  it("adds the val RMSE beside persistence, per channel when the dataset has more than one", () => {
    expect(iterationRmseText({ valRmse: 3.3e-8, valRmsePerChannel: { c: 3.3e-8 }, persistenceValRmse: 0.305 }))
      .toBe("val RMSE 3.300e-8 (persistence 0.305)");
    expect(iterationRmseText({ valRmse: 9.543, valRmsePerChannel: { density: 19.09, pressure: 0.0319 },
      persistenceValRmse: 9.543, persistenceValRmsePerChannel: { density: 19.09, pressure: 0.0319 } }))
      .toBe("val RMSE 9.543 (persistence 9.543); per channel: density 19.09 (persistence 19.09), pressure 0.0319 (persistence 0.0319)");
    expect(iterationRmseText({ valRmse: null })).toBe("");
  });

  it("prints one line per agent call and keeps the provider command lines behind --verbose", async () => {
    const { runDiscovery } = await import("./discovery.js");
    const { StubEvalClient } = await import("../eval/stub.js");
    const { StubAnalysis } = await import("../analysis/stub.js");
    const { StubSelection, StubSummary } = await import("../analysis/iterationCalls.js");
    const { buildRunSpec } = await import("../cli/commands/run.js");
    const kb = new KB(":memory:");
    const calls: string[] = [];
    await runDiscovery(
      { kb, evalClient: new StubEvalClient(), method: new StubAnalysis(), selector: new StubSelection(), summarizer: new StubSummary() },
      buildRunSpec({ datasets: "d", agent: "a", iterations: 2 }),
      { onCall: (c) => calls.push(`${c.iteration}/${c.of} ${c.datasetId} ${c.agent} ${c.kind}`) },
    );
    kb.close();
    // Counted from 1 within the dataset; the first iteration has no selection call (nothing to choose from).
    expect(calls).toEqual(["1/2 d a generation", "1/2 d a write-up", "2/2 d a selection", "2/2 d a generation", "2/2 d a write-up"]);
  });

  it("carries the per-channel val RMSE of the candidate and of persistence to the trace and the log", async () => {
    const { runDiscovery } = await import("./discovery.js");
    const { StubEvalClient } = await import("../eval/stub.js");
    const { StubAnalysis } = await import("../analysis/stub.js");
    const { StubSelection, StubSummary } = await import("../analysis/iterationCalls.js");
    const { buildRunSpec } = await import("../cli/commands/run.js");
    const stub = new StubEvalClient();
    const evalClient = Object.assign(Object.create(stub), {
      evaluate: async (req: Parameters<StubEvalClient["evaluate"]>[0]) => {
        const ev = await stub.evaluate(req);
        const control = req.simulationId === "__control_persistence__";
        return { ...ev, valRmsePerChannel: control ? { u: 0.8, v: 1.0 } : { u: 0.1, v: 0.7 } };
      },
    }) as StubEvalClient;
    const kb = new KB(":memory:");
    const traces: Array<{ eval?: { controlPersistenceValRmsePerChannel?: unknown } }> = [];
    const result = await runDiscovery(
      { kb, evalClient, method: new StubAnalysis(), selector: new StubSelection(), summarizer: new StubSummary() },
      buildRunSpec({ datasets: "d", agent: "a", iterations: 1 }),
      { onTrace: (e) => traces.push(e as never) },
    );
    kb.close();
    expect(traces[0]!.eval!.controlPersistenceValRmsePerChannel).toEqual({ u: 0.8, v: 1.0 });
    expect(result.iterations[0]!.valRmsePerChannel).toEqual({ u: 0.1, v: 0.7 });
    expect(result.iterations[0]!.persistenceValRmsePerChannel).toEqual({ u: 0.8, v: 1.0 });
    expect(iterationRmseText(result.iterations[0]!)).toContain("per channel: u 0.1 (persistence 0.8), v 0.7 (persistence 1)");
  });

  it("verboseLog writes only when --verbose set it on", async () => {
    const { setVerbose, verboseLog } = await import("../util/verbose.js");
    const lines: string[] = [];
    const spy = vi.spyOn(process.stderr, "write").mockImplementation((c) => { lines.push(String(c)); return true; });
    try {
      verboseLog("hidden\n");
      setVerbose(true);
      verboseLog("shown\n");
    } finally { setVerbose(false); spy.mockRestore(); }
    expect(lines).toEqual(["shown\n"]);
  });
});

describe("the problem's own metrics and the selection objective", () => {
  const display = {
    ...MetricDisplay.parse({
      metrics: [
        { name: "valTorqueError", title: "torques avg error", unit: "N m", direction: "lower", function: "torque_error" },
        { name: "valPhaseSkill", description: "phase agreement", direction: "higher", unit: "1", function: "phase_skill" },
        { name: "valRmse", builtin: true, direction: "lower", unit: "rad" },
      ],
    }),
    kind: "arm", source: "metrics/arm.json",
  };

  it("labels each metric with its title, unit, direction and the persistence value", () => {
    const rows = metricRows({ valTorqueError: 0.25, valPhaseSkill: 0.9, valRmse: 1 }, { valTorqueError: 2.5 }, [display]);
    expect(rows).toEqual([
      { key: "valTorqueError", label: "torques avg error", description: "", unit: "N m", direction: "lower", value: 0.25, persistence: 2.5 },
      { key: "valPhaseSkill", label: "valPhaseSkill", description: "phase agreement", unit: "1", direction: "higher", value: 0.9, persistence: null },
    ]);
    expect(metricRows({ valOther: 1 }, null, [display])).toEqual([]);
  });

  it("adds them and the hook's selection score to the progress line", () => {
    expect(iterationMetricsText({ valRmse: 0.4, valMetrics: { valTorqueError: 0.25, valPhaseSkill: 0.9 },
      persistenceValMetrics: { valTorqueError: 2.5 }, objectiveScore: 0.31 }, [display]))
      .toBe("metrics: torques avg error 0.25 N m (lower is better; persistence 2.5 N m), valPhaseSkill 0.9 (higher is better); " +
        "selection score 0.31 (the metric hook's objective; lower is better)");
    // Without a hook objective the selection score is the validation RMSE, which the line already shows.
    expect(iterationMetricsText({ valRmse: 0.4, objectiveScore: 0.4 }, [display])).toBe("");
  });

  it("puts them in summary.md and in the end-of-run text", () => {
    const h = head({
      metrics: metricRows({ valTorqueError: 0.25, valPhaseSkill: 0.9 }, { valTorqueError: 2.5 }, [display]),
      objectiveScore: 0.31,
    });
    const md = headMarkdown("r", result(), [h]).join("\n");
    expect(md).toContain("- selection score 0.31 (the metric hook's objective; lower is better)");
    expect(md).toContain("Problem metrics of the reported version (validation):\n\n" +
      "| metric | value | persistence | better | unit | description |\n|---|---|---|---|---|---|\n" +
      "| valTorqueError (torques avg error) | 0.25 | 2.5 | lower | N m | - |\n" +
      "| valPhaseSkill | 0.9 | - | higher | 1 | phase agreement |");
    const text = headText("/runs/r", result(), [h]);
    expect(text).toContain("  problem metrics (validation): torques avg error 0.25 N m (lower is better; persistence 2.5 N m), " +
      "valPhaseSkill 0.9 (higher is better)");
    expect(text).toContain("  selection score 0.31 (the metric hook's objective; lower is better)");
  });
});
