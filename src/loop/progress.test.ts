import { describe, it, expect, vi } from "vitest";
import { mkdtempSync, readFileSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  RunProgress, finalState, formatDuration, formatTokens, iterationLine, resultError, tokensText,
  type PhaseContext,
} from "./progress.js";
import { RUN_STATUS_FILE, RUN_STATUS_SCHEMA, readRunStatus, type RunStatusRecord } from "./runStatus.js";
import type { CallUsage } from "../analysis/callUsage.js";
import type { IterationLog } from "./types.js";

const usage = (input: number, cached: number, output: number): CallUsage => ({
  callKind: "generation", agent: "a", model: null, effort: null, sessions: 1, inputTokens: input,
  cachedInputTokens: cached, outputTokens: output, totalTokens: input + output, turns: null, toolCalls: null,
  wallMs: null, startedAt: null, endedAt: null,
});

const log = (over: Partial<IterationLog> = {}): IterationLog => ({
  iteration: 0, datasetId: "toy", agent: "a", simulationId: "toy-s001", admitted: true, ran: true,
  tier: "execution", valRmse: 0.5, superseded: [], analysisId: null, preflightRepairs: 0,
  message: "admitted (execution)", ...over,
} as IterationLog);

/** A progress object on a fake clock, writing into `out`, with its status file in a fresh directory. */
function harness(o: { quiet?: boolean; tty?: boolean; command?: "run" | "init" | "iter"; dir?: string } = {}) {
  const dir = o.dir ?? mkdtempSync(join(tmpdir(), "autosim-progress-"));
  const out: string[] = [];
  let t = Date.parse("2026-01-01T00:00:00Z");
  const p = new RunProgress({
    dir, runId: "r", command: o.command ?? "run", datasets: ["toy"], totalIterations: 2,
    quiet: o.quiet, tty: o.tty ?? true, write: (s) => out.push(s), now: () => t, background: false,
  });
  return {
    p, out, dir,
    advance: (ms: number) => { t += ms; },
    status: (): RunStatusRecord => JSON.parse(readFileSync(join(dir, RUN_STATUS_FILE), "utf8")) as RunStatusRecord,
  };
}

const at: PhaseContext = { datasetId: "toy", iteration: 1, of: 2, agent: "claude:opus@high" };

describe("number formats", () => {
  it("writes durations and token counts for a person", () => {
    expect(formatDuration(41_400)).toBe("41s");
    expect(formatDuration(125_000)).toBe("2m 05s");
    expect(formatDuration(3_780_000)).toBe("1h 03m");
    expect(formatTokens(812)).toBe("812");
    expect(formatTokens(45_600)).toBe("45.6k");
    expect(formatTokens(1_213_000)).toBe("1.21M");
    expect(tokensText({ input: 1_000_000, cachedInput: 880_000, output: 43_200, callsWithTokens: 3, calls: 3 }))
      .toBe("1.00M input tokens (88% cached), 43.2k output");
    expect(tokensText({ input: 0, cachedInput: 0, output: 0, callsWithTokens: 0, calls: 2 })).toBe("tokens not reported by the agent");
  });
});

describe("the progress lines", () => {
  it("names each step in plain words with its agent call, its time and its tokens", () => {
    const h = harness();
    h.p.start();
    h.p.phase(at, { phase: "generation", state: "start" });
    h.advance(303_000);
    h.p.phase(at, { phase: "generation", state: "end", ms: 303_000, usage: usage(489_263, 423_800, 28_585) });
    h.p.phase(at, { phase: "evaluation", state: "start" });
    h.advance(41_000);
    h.p.phase(at, { phase: "evaluation", state: "end", ms: 41_000 });
    expect(h.out).toEqual([
      "[1/2] toy: writing the candidate model (generation call, claude:opus@high)\n",
      "[1/2] toy: writing the candidate model: done in 5m 03s; 489k input tokens (87% cached), 28.6k output\n",
      "[1/2] toy: evaluating the simulation\n",
      "[1/2] toy: evaluating the simulation: done in 41s\n",
    ]);
  });

  it("prints the cause of a failed step, also under --quiet, and keeps it as the last failure", () => {
    const h = harness({ quiet: true });
    h.p.start();
    h.p.phase(at, { phase: "generation", state: "start" });
    h.advance(660_000);
    h.p.phase(at, { phase: "generation", state: "end", ms: 660_000, failure: "a produced no candidate: Failed to authenticate. API Error: 401" });
    h.p.phase(at, { phase: "evaluation", state: "end", ms: 0, failure: "rejected before evaluation: inline candidate defines no simulation source" });
    expect(h.out).toEqual([
      "[1/2] toy: writing the candidate model: failed after 11m 00s: a produced no candidate: Failed to authenticate. API Error: 401\n",
      "[1/2] toy: evaluating the simulation: failed after 0s: rejected before evaluation: inline candidate defines no simulation source\n",
    ]);
    expect(h.status().lastFailure).toEqual({
      where: { step: "evaluation", datasetId: "toy", iteration: 1 },
      message: "rejected before evaluation: inline candidate defines no simulation source", at: "2026-01-01T00:11:00.000Z",
    });
    // A failed step does not end the run: no run error.
    expect(h.status().lastError).toBeNull();
    // The progress lines dropped from the terminal stay in the status file.
    expect(h.status().recentLines[0]).toBe("[1/2] toy: writing the candidate model (generation call, claude:opus@high)");
  });

  it("sums agent and evaluation time and tokens per iteration and for the run", () => {
    const h = harness();
    h.p.start();
    for (const [phase, ms] of [["selection", 60_000], ["generation", 240_000], ["evaluation", 30_000], ["write-up", 30_000]] as const) {
      h.p.phase(at, { phase, state: "start" });
      h.advance(ms);
      h.p.phase(at, { phase, state: "end", ms, ...(phase === "evaluation" ? {} : { usage: usage(100_000, 50_000, 1_000) }) });
    }
    h.p.iteration(log({ valRmse: 0.5, persistenceValRmse: 0.8 }), { iteration: 1, of: 2 });
    const lines = h.out.join("").split("\n");
    expect(lines).toContain("[1/2] toy <a> V1 admitted (execution); val RMSE 0.5 (persistence 0.8)");
    expect(lines).toContain(
      "[1/2] toy: iteration took 6m 00s (agent calls 5m 30s, evaluation 30s), 300k input tokens (50% cached), 3.0k output; " +
      "run so far 6m 00s (agent calls 5m 30s, evaluation 30s), 300k input tokens (50% cached), 3.0k output",
    );
    const s = h.status();
    expect(s).toMatchObject({ agentSeconds: 330, evalSeconds: 30, iteration: 1, datasetId: "toy", phase: null });
    expect(s.tokens).toEqual({ input: 300_000, cachedInput: 150_000, output: 3_000, callsWithTokens: 3, calls: 3 });
    expect(s.lastIteration).toMatchObject({ iteration: 1, simulationId: "toy-s001", admitted: true, agentSeconds: 330, evalSeconds: 30 });
  });

  it("prints a heartbeat while a step runs: every 30 s on a terminal, every 120 s into a log", () => {
    const term = harness({ tty: true });
    term.p.start();
    term.p.phase(at, { phase: "generation", state: "start" });
    for (let i = 0; i < 4; i++) { term.advance(30_000); term.p.tick(); }
    expect(term.out.filter((l) => l.includes("running for"))).toEqual([
      "[1/2] toy: writing the candidate model: running for 30s\n",
      "[1/2] toy: writing the candidate model: running for 1m 00s\n",
      "[1/2] toy: writing the candidate model: running for 1m 30s\n",
      "[1/2] toy: writing the candidate model: running for 2m 00s\n",
    ]);
    const file = harness({ tty: false });
    file.p.start();
    file.p.phase(at, { phase: "generation", state: "start" });
    for (let i = 0; i < 8; i++) { file.advance(30_000); file.p.tick(); }
    expect(file.out.filter((l) => l.includes("running for"))).toEqual([
      "[1/2] toy: writing the candidate model: running for 2m 00s\n",
      "[1/2] toy: writing the candidate model: running for 4m 00s\n",
    ]);
    // Every tick rewrites the status file; heartbeat lines are not kept as recent lines.
    expect(file.status().updatedAt).toBe("2026-01-01T00:04:00.000Z");
    expect(file.status().recentLines.some((l) => l.includes("running for"))).toBe(false);
    const quiet = harness({ quiet: true });
    quiet.p.start();
    quiet.p.phase(at, { phase: "generation", state: "start" });
    quiet.advance(60_000); quiet.p.tick();
    expect(quiet.out).toEqual([]);
  });

  it("counts the heartbeat from the start of the step, not from the start of the run", () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval", "Date"] });
    const dir = mkdtempSync(join(tmpdir(), "autosim-progress-"));
    const out: string[] = [];
    const p = new RunProgress({ dir, runId: "r", command: "run", datasets: ["toy"], totalIterations: 2, tty: true, write: (s) => out.push(s) });
    try {
      p.start();
      // The run prepares for 5 s, then a step runs 66 s: two heartbeats, at 30 s and 60 s of the step.
      vi.advanceTimersByTime(5_000);
      p.phase(at, { phase: "generation", state: "start" });
      vi.advanceTimersByTime(66_000);
      p.phase(at, { phase: "generation", state: "end" });
      expect(out.filter((l) => l.includes("running for"))).toEqual([
        "[1/2] toy: writing the candidate model: running for 30s\n",
        "[1/2] toy: writing the candidate model: running for 1m 00s\n",
      ]);
    } finally {
      p.close();
      vi.useRealTimers();
    }
  });

  it("keeps the lines printed before the progress started first in recentLines", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-progress-"));
    const p = new RunProgress({
      dir, runId: "r", command: "run", datasets: ["toy"], totalIterations: 2, write: () => {}, background: false,
      earlierLines: ["[agent] calls: ./my-agent.sh (your own adapter); chosen by option", "[check] toy: metrics checked before the run, no error"],
    });
    p.start();
    p.phase(at, { phase: "generation", state: "start" });
    expect(readRunStatus(dir)?.recentLines).toEqual([
      "[agent] calls: ./my-agent.sh (your own adapter); chosen by option",
      "[check] toy: metrics checked before the run, no error",
      "[1/2] toy: writing the candidate model (generation call, claude:opus@high)",
    ]);
  });

  it("writes a failed generation call without a version id", () => {
    expect(iterationLine(log({ failedCalls: [{ kind: "generation", cause: "x" }], message: "no candidate" }), { iteration: 2, of: 3 }))
      .toBe("[2/3] toy <a> - no candidate; val RMSE 0.5");
  });
});

describe("status.json", () => {
  it("is written atomically with the schema, the step and its start time while the run works", () => {
    const h = harness();
    h.p.start();
    expect(h.status()).toMatchObject({
      schema: RUN_STATUS_SCHEMA, status: "running", runId: "r", command: "run", datasets: ["toy"], totalIterations: 2,
      phase: "preparing the run", phaseKey: "preparing", phaseStartedAt: "2026-01-01T00:00:00.000Z", lastError: null, lastFailure: null,
    });
    h.advance(5_000);
    h.p.phase(at, { phase: "selection", state: "start" });
    expect(h.status()).toMatchObject({ phase: "selecting a parent", phaseKey: "selection", iteration: 1, elapsedSeconds: 5 });
    expect(readdirSync(h.dir).filter((f) => f.includes(".tmp"))).toEqual([]);
  });

  it("ends complete, waiting between steps, at the usage limit with the provider text, or on an error", () => {
    expect(finalState({ status: "ok" }, "run")).toBe("complete");
    expect(finalState({ status: "ok", cursor: { datasetIndex: 0, datasetIteration: 1, globalIteration: 1, done: false } }, "iter")).toBe("waiting");
    expect(finalState({ status: "ok", cursor: { datasetIndex: 1, datasetIteration: 0, globalIteration: 2, done: true } }, "iter")).toBe("complete");
    expect(finalState({ status: "providerUsageLimit" }, "run")).toBe("usage_limit");
    expect(finalState({ status: "infrastructureFailure" }, "run")).toBe("error");
    expect(finalState({ status: "failedAgentCalls" }, "run")).toBe("error");
    expect(finalState({ status: "stalledSearch" }, "run")).toBe("stopped");
    // A stop status this module does not name (an agent that could not run) is an error.
    expect(finalState({ status: "agentFailure" as never }, "iter")).toBe("error");
    const where = { step: "startup" };
    expect(resultError({ status: "ok" }, where)).toBeNull();
    expect(resultError({ status: "infrastructureFailure", statusDetail: "startup: no module named numpy" }, where)).toMatchObject({
      kind: "evaluator", message: "startup: no module named numpy", where, resumable: false, exitCode: 23,
      fix: "start the run again once the cause is fixed",
    });

    // A stop gives its run error, with the continuation command as the fix of a resumable stop.
    const limited = harness();
    limited.p.start();
    limited.p.phase(at, { phase: "generation", state: "start" });
    limited.p.finish({ status: "providerUsageLimit", stopped: { reason: "provider usage limit", text: "You've hit your limit · resets 5pm" } as never },
      null, "autosim iter --kb run/kb.sqlite");
    expect(limited.status()).toMatchObject({
      status: "usage_limit", phase: null,
      lastError: { kind: "usageLimit", message: "You've hit your limit · resets 5pm", fix: "autosim iter --kb run/kb.sqlite",
        where: { step: "generation", datasetId: "toy", iteration: 1, agent: "claude:opus@high" }, resumable: true, exitCode: 75 },
    });

    const h = harness();
    h.p.start();
    h.p.fail(new Error("unknown dataset: 'toyy'"));
    expect(h.status()).toMatchObject({
      status: "error",
      lastError: { kind: "exception", message: "unknown dataset: 'toyy'", fix: null, where: { step: "startup", datasetId: "toy" }, exitCode: 1 },
    });
  });

  it("continues the clock, counters and recent lines of a run executed in steps", () => {
    const first = harness({ command: "init" });
    first.p.start();
    first.p.phase(at, { phase: "generation", state: "start" });
    first.advance(10_000);
    first.p.phase(at, { phase: "generation", state: "end", ms: 10_000, usage: usage(10, 0, 5) });
    first.p.finish({ status: "ok", cursor: { datasetIndex: 0, datasetIteration: 1, globalIteration: 1, done: false } });
    expect(readRunStatus(first.dir)).toMatchObject({ status: "waiting", agentSeconds: 10 });
    const next = harness({ command: "iter", dir: first.dir });
    next.p.start();
    expect(next.status()).toMatchObject({
      status: "running", command: "iter", startedAt: first.status().startedAt, agentSeconds: 10,
      tokens: { input: 10, output: 5, calls: 1, callsWithTokens: 1, cachedInput: 0 },
    });
    expect(next.status().recentLines.length).toBeGreaterThan(0);
  });
});

describe("the loop's step events", () => {
  it("start and end each step in order, dataset steps without an iteration", async () => {
    const { runDiscovery } = await import("./discovery.js");
    const { StubEvalClient } = await import("../eval/stub.js");
    const { StubAnalysis } = await import("../analysis/stub.js");
    const { StubSelection, StubSummary } = await import("../analysis/iterationCalls.js");
    const { buildRunSpec } = await import("../cli/commands/run.js");
    const { KB } = await import("../kb/store.js");
    const kb = new KB(":memory:");
    const events: string[] = [];
    await runDiscovery(
      { kb, evalClient: new StubEvalClient(), method: new StubAnalysis(), selector: new StubSelection(), summarizer: new StubSummary() },
      buildRunSpec({ datasets: "d", agent: "a", iterations: 2 }),
      { onPhase: (c, e) => events.push(`${c.iteration ?? "-"}/${c.of} ${e.phase} ${e.state}${e.state === "end" && typeof e.ms !== "number" ? " no-ms" : ""}`) },
    );
    kb.close();
    expect(events).toEqual([
      "-/2 controls start", "-/2 controls end",
      "1/2 generation start", "1/2 generation end", "1/2 evaluation start", "1/2 evaluation end",
      "1/2 confirm start", "1/2 confirm end", "1/2 write-up start", "1/2 write-up end",
      "2/2 selection start", "2/2 selection end", "2/2 generation start", "2/2 generation end",
      "2/2 evaluation start", "2/2 evaluation end", "2/2 confirm start", "2/2 confirm end",
      "2/2 write-up start", "2/2 write-up end",
      "-/2 test start", "-/2 test end",
    ]);
  });
});
