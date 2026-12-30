import { describe, it, expect } from "vitest";
import { mkdtempSync, readFileSync, existsSync, readdirSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { runCommand } from "../cli/commands/run.js";
import { RunBundle, BundleReuseError, BundleWriteError, sha256 } from "./bundle.js";
import { KB } from "../kb/store.js";
import { RunSpec } from "../protocol/runspec.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import { scoreHeldOutTest } from "./discovery.js";
import { renderAgentSkill, skillContentSha256 } from "../analysis/skill.js";

describe("RunBundle — auditable run artifacts", () => {
  it("reports both held-out draws, including unavailable provenance", async () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-draw-"));
    const path = join(dir, "kb.sqlite");
    const kb = new KB(path);
    const bundle = new RunBundle(path);
    kb.addDataset({ id: "d", description: "wave" });
    kb.addSimulation({ id: "d-v1", datasetId: "d", metrics: { valRmse: 0.1 } });
    const base = {
      policy: "shared", horizon: 16, status: "available", trainHorizon: 16,
      testWindows: 8, testWindowsInTrain: 3, testTargets: 128, uniqueTestTargets: 128,
      testTargetsInTrain: 31, testTargetsInTrainTargets: 29, testTargetsInVal: 34,
      valTargets: 128, valTargetsInTrain: 4,
    };
    const terminal = { policy: "shared", horizon: 64, status: "unavailable" };
    await scoreHeldOutTest(kb, {
      async evaluate(req) {
        return EvalResponse.parse({
          ran: true, finite: true, shapeOk: true, testRmse: 0.15, testTerminalRmse: 0.25,
          testFrameOverlap: req.rolloutHorizon ? terminal : base,
        });
      },
    }, "d", 64);
    bundle.finalize({ runId: "r", admitted: 1, rejected: 0, iterations: [] }, kb);
    kb.close();
    const metrics = JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8"));
    expect(metrics.perDataset.d.testFrameOverlap).toEqual([base, terminal]);
    const summary = readFileSync(join(dir, "summary.md"), "utf8");
    expect(summary).toContain("WARNING: Frame overlap at H=16 (shared draw). 31/128 test targets in train");
    expect(summary).toContain("3/8 test windows");
    expect(summary).toContain("4/128 validation targets in train");
    expect(summary).toContain("H=64 (shared draw) unavailable");
  });

  it("writes run.json, trace.jsonl, attempts/, metrics.json, summary.md", async () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-"));
    const kb = join(dir, "kb.sqlite");

    await runCommand({
      kb,
      datasets: "ds1,ds2",
      agent: "a",
      iterations: 2,
      eval: "stub",
      analysis: "stub",
      quiet: true,
    });

    // run.json — the immutable contract
    const runJson = JSON.parse(readFileSync(join(dir, "run.json"), "utf8"));
    expect(runJson.spec.datasets).toEqual([{ id: "ds1" }, { id: "ds2" }]);
    expect(runJson.datasets.length).toBeGreaterThanOrEqual(2);
    expect(runJson.env.node).toBe(process.version);
    expect(runJson.env).toHaveProperty("gpu");                       // GPU type (null off-GPU)
    expect(runJson.env.packageLockHash).toMatch(/^[0-9a-f]{64}$/);   // pinned deps

    // trace.jsonl — one rich event per iteration, candidateCode stripped
    const trace = readFileSync(join(dir, "trace.jsonl"), "utf8")
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l));
    expect(trace).toHaveLength(4); // 2 datasets x 2 prior iters
    expect(trace[0]).toHaveProperty("eval.valRmse");
    expect(trace[0]).toHaveProperty("timingMs.agent");
    expect(trace[0]).toHaveProperty("context.relatedSimulationIds");
    expect(trace[0]).not.toHaveProperty("candidateCode");

    // attempts/ — every iteration's source persisted; no alias directories beside it
    const attempts = readdirSync(join(dir, "attempts"));
    expect(attempts.length).toBe(4);
    expect(attempts.every((a) => existsSync(join(dir, "attempts", a, "candidate.py")))).toBe(true);
    for (const alias of ["candidates", "transcripts", "agent_logs"]) expect(existsSync(join(dir, alias))).toBe(false);

    // metrics.json + summary.md
    const metrics = JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8"));
    expect(metrics.iterations).toBe(4);
    expect(metrics.admitted + metrics.rejected).toBe(4);
    expect(metrics.executed).toBeLessThanOrEqual(4); // executing-rate reporting
    expect(metrics.executionRate).toBeGreaterThanOrEqual(0);
    expect(metrics.executionRate).toBeLessThanOrEqual(1);
    // One key per quantity: the duplicate spellings are gone.
    for (const key of ["attempted", "ranCount", "executingRate", "reportingSelection", "tokenUsage",
      "auxTokenUsage", "agentToolUsage"]) expect(metrics).not.toHaveProperty(key);
    expect(metrics.preflightRepairCount).toBe(0);
    expect(metrics.preflightRepairedAttempts).toBe(0);
    expect(metrics.preflightRepairRate).toBe(0);
    expect(Object.keys(metrics.perDataset)).toContain("ds1");
    expect(existsSync(join(dir, "summary.md"))).toBe(true);
    // The reported version, the rule that chose it, and the skipped versions (none in this run).
    const summary = readFileSync(join(dir, "summary.md"), "utf8");
    // The head comes first: the run result, then per dataset the reported version, its RMSE beside
    // persistence and the links to the attempt's program and write-up.
    expect(summary.startsWith("# Run ")).toBe(true);
    expect(summary).toMatch(/^Result: completed\.$/m);
    expect(summary.indexOf("## ds1")).toBeLessThan(summary.indexOf("## Run"));
    expect(summary).toMatch(/^- iterations: 2 of 2 iterations$/m);
    expect(metrics.perDataset.ds1.bestSimulationId).toBe("ds1-v1");
    expect(summary).toContain("- reported version: V1 (`ds1-v1`)");
    expect(summary).toMatch(/^- val RMSE \S+ \(persistence \S+\), test RMSE .+$/m);
    expect(metrics.perDataset.ds1).toMatchObject({ testStatus: "not_run", testFitFallback: false });
    expect(summary).toMatch(/^- program: \[attempts\/[0-9a-f-]{36}\/candidate\.py\]\(attempts\/[0-9a-f-]{36}\/candidate\.py\)$/m);
    expect(summary).toContain("## Reported version per dataset");
    expect(summary).toContain("Selection: the lowest selection score");
    expect(summary).toContain("No version with a lower selection score was skipped.");
    expect(metrics.perDataset.ds1.skippedVersions).toEqual([]);
    expect(trace[trace.length - 1].reportedVersion).toMatchObject({ skipped: [] });

    // Per-dataset entries carry the sim and the DEPTH the number was measured at — without them a
    // reader cannot tell whether two valRmse values are comparable.
    expect(metrics.perDataset.ds1).toHaveProperty("bestSimulationId");
    expect(metrics.perDataset.ds1).toHaveProperty("scoredHorizon");
    expect(metrics.perDataset.ds1).toHaveProperty("admissionHorizon");

    // The headline number belongs to the run's LAST dataset. This run declares ds1,ds2 and spends
    // its iterations, so the headline names ds2 — never ds1's number standing in for it.
    expect(metrics.headline.datasetId).toBe("ds2");

    // Timing decomposition: runStart/runEnd + the agent/eval/untracked split.
    const t = metrics.timing;
    expect(typeof t.runStartIso).toBe("string");
    expect(Date.parse(t.runEndIso)).toBeGreaterThanOrEqual(Date.parse(t.runStartIso));
    expect(t.timedIterations).toBe(4); // every iteration contributed a timingMs
    for (const k of ["avgEvalSeconds", "avgAgentSeconds", "agentSecondsTotal", "evalSecondsTotal",
                     "confirmSecondsTotal", "untrackedSeconds", "durationSeconds"] as const) {
      expect(typeof t[k]).toBe("number");
      expect(t[k]).toBeGreaterThanOrEqual(0); // never negative (untracked is clamped)
    }
    // The decomposition is complete: agent + eval + confirm + untracked == duration.
    expect(t.agentSecondsTotal + t.evalSecondsTotal + t.confirmSecondsTotal + t.untrackedSeconds).toBeCloseTo(t.durationSeconds, 6);
    // avgEvalSeconds is the per-candidate MEAN of the selection eval (total / timed iterations).
    expect(t.avgEvalSeconds).toBeCloseTo(t.evalSecondsTotal / t.timedIterations, 9);
  });

  // `metrics.json` and `summary.md` must publish the fit lifecycle so a run
  // where fit never executed is distinguishable from one where it did WITHOUT joining trace lines to
  // candidate source — and so the two anomalies are stated in prose a human will actually read.
  it("publishes the fit lifecycle, the starved-hook warning, and the fit-under-off inverse defect", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-fit-"));
    const bundle = new RunBundle(join(dir, "kb.sqlite"));
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "d1", description: "wave" });
    const log = (over: Record<string, unknown>) => ({
      iteration: 0, datasetId: "d1", agent: "a", simulationId: "d1-v1",
      admitted: false, ran: true, tier: "none", valRmse: 0.1, superseded: [], analysisId: null,
      preflightRepairs: 0, message: "", ...over,
    } as unknown as Parameters<RunBundle["finalize"]>[0]["iterations"][number]);
    bundle.finalize({
      runId: "r1", admitted: 0, rejected: 6, attempted: 6, executed: 6, executionRate: 1,
      preflightRepairs: 0,
      iterations: [
        // fitted cleanly, and the hook DID move state the rollout reads
        log({ fitRequested: true, fitDefined: true, fitStaged: true, fitExecuted: true,
              fitMutatedState: true }),
        // fitted cleanly and INERT: the hook ran and provably changed nothing. Contract-conformant
        // (its rollout had nothing left to calibrate), and indistinguishable from the row above
        // without the witness.
        log({ fitRequested: true, fitDefined: true, fitStaged: true, fitExecuted: true,
              fitMutatedState: false }),
        // fitted, but the witness could not settle the question. Counted SEPARATELY — folding it in
        // with the inert ones is the one error that would license an unfitted re-roll.
        log({ fitRequested: true, fitDefined: true, fitStaged: true, fitExecuted: true }),
        // STARVED: wrote a hook and was never staged a train split
        log({ fitRequested: true, fitDefined: true, fitStaged: false, fitExecuted: false }),
        // no hook at all
        log({ fitRequested: true, fitDefined: false, fitStaged: false, fitExecuted: false }),
      ],
    }, kb);

    const metrics = JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8"));
    expect(metrics.fitLifecycle).toEqual({
      requested: 5, defined: 4, staged: 3, executed: 3,
      definedNotStaged: 1,
      // The fit EFFECT, split three ways. The three executed hooks are one mutating, one provably
      // inert and one unsettled — a partition `executed: 3` could not express at all.
      stateMutated: 1, stateInert: 1, stateUnknown: 1,
    });

  });

  it("julia hygiene: a julia candidate is persisted as .jl, a python one as .py (never mislabelled)", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-lang-"));
    const bundle = new RunBundle(join(dir, "kb.sqlite"));
    // appendTrace only file-writes + stringifies the rest; a minimal event suffices for the label check.
    let attempt = 0;
    const ev = (id: string, language: string | undefined, code: string) =>
      ({ attemptId: `00000000-0000-4000-8000-${String(++attempt).padStart(12, "0")}`,
        simulationId: id, language, candidateCode: code, iteration: 0 } as unknown as
        Parameters<RunBundle["appendTrace"]>[0]);
    bundle.appendTrace(ev("ds-v1", "julia", "function rollout(w,s,dt,n)\n  w\nend"));
    bundle.appendTrace(ev("ds-v2", "python", "def rollout(w,s,dt,n):\n    return w"));
    bundle.appendTrace(ev("ds-v3", undefined, "def rollout(w,s,dt,n):\n    return w")); // default → py
    const files = (n: number) => readdirSync(join(dir, "attempts", `00000000-0000-4000-8000-${String(n).padStart(12, "0")}`));
    expect(files(1)).toContain("candidate.jl");   // julia lands as .jl, NOT .py
    expect(files(1)).not.toContain("candidate.py");
    expect(files(2)).toContain("candidate.py");
    expect(files(3)).toContain("candidate.py");   // absent language defaults to python
    expect(readFileSync(join(dir, "attempts", "00000000-0000-4000-8000-000000000001", "candidate.jl"), "utf8"))
      .toContain("function rollout");
  });

  it("persists BOTH sides of each auxiliary call — the prompt AND what came back", () => {
    // Without this, an auxiliary call's reply exists only inside an `mkdtemp` workdir that is
    // deleted on exit, and the trace keeps metadata alone, so a selection failure can be
    // characterised as "empty" / "no sections" and no further. A call whose only durable record is
    // `{failure: null, tokens: …}` is a call nobody can audit or reproduce.
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-aux-"));
    const bundle = new RunBundle(join(dir, "kb.sqlite"));
    const id = "33333333-3333-4333-8333-333333333333";
    const aux = (label: string) => ({
      prompt: `${label} PROMPT`,
      reply: `${label} REPLY`,
      replySource: "file" as const,
      agentLog: `${label} WORKING LOG`,
      repairPrompt: `${label} REPAIR`,
      attempts: 2,
      provenance: { exitCode: 0 },
      tokens: null,
      durationMs: 7,
      failure: null,
    });
    bundle.appendTrace({
      attemptId: id, simulationId: "d-v1", iteration: 1, language: "python",
      candidateCode: "def rollout(w, s, dt, n):\n    return w\n",
      auxCalls: { selection: aux("selection"), summary: aux("summary") },
    } as unknown as Parameters<RunBundle["appendTrace"]>[0]);

    const attempt = join(dir, "attempts", id);
    const read = (name: string) => readFileSync(join(attempt, name), "utf8");
    for (const label of ["selection", "summary"]) {
      expect(read(`prompt_${label}.md`)).toBe(`${label} PROMPT`);
      expect(read(`reply_${label}.md`)).toBe(`${label} REPLY`);
      expect(read(`prompt_${label}_repair.md`)).toBe(`${label} REPAIR`);
      expect(read(`agent_log_${label}.log`)).toBe(`${label} WORKING LOG`);
    }
    // The trace keeps the SIZES (so "returned nothing" is greppable across runs) and none of the
    // bytes (so trace.jsonl stays a line-per-iteration index, not a second copy of the bundle).
    const trace = JSON.parse(readFileSync(join(dir, "trace.jsonl"), "utf8").trim());
    expect(trace.auxCalls.selection).toMatchObject({
      promptBytes: 16, replyBytes: 15, repairPromptBytes: 16, agentLogBytes: 21,
      replySource: "file", attempts: 2,
    });
    expect(trace.auxCalls.selection).not.toHaveProperty("reply");
    expect(trace.auxCalls.selection).not.toHaveProperty("agentLog");
    expect(trace.auxCalls.summary).not.toHaveProperty("prompt");
  });

  it("writes an auxiliary session rollout of 1.5 million characters whole and records its size", () => {
    // The bundle copy is the only record of an auxiliary session after the call, so the writer
    // must not shorten it.
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-auxroll-"));
    const bundle = new RunBundle(join(dir, "kb.sqlite"));
    const id = "44444444-4444-4444-8444-444444444444";
    const rolloutLog = Array.from({ length: 10_000 }, (_, i) =>
      JSON.stringify({ ordinal: i, pad: "y".repeat(130) })).join("\n") + "\n";
    expect(rolloutLog.length).toBeGreaterThan(1_000_000);
    bundle.appendTrace({
      attemptId: id, simulationId: "d-v1", iteration: 1, language: "python",
      candidateCode: "def rollout(w, s, dt, n):\n    return w\n",
      auxCalls: {
        selection: {
          prompt: "P", reply: "R", replySource: "file", agentLog: "L", repairPrompt: null,
          rolloutLog, attempts: 1, provenance: { exitCode: 0 }, tokens: null, durationMs: 7,
          failure: null,
        },
      },
    } as unknown as Parameters<RunBundle["appendTrace"]>[0]);
    const written = readFileSync(join(dir, "attempts", id, "agent_rollout_selection.jsonl"), "utf8");
    expect(written).toBe(rolloutLog);
    const trace = JSON.parse(readFileSync(join(dir, "trace.jsonl"), "utf8").trim());
    expect(trace.auxCalls.selection.rolloutLogBytes).toBe(Buffer.byteLength(rolloutLog));
    expect(trace.auxCalls.selection).not.toHaveProperty("rolloutLog");
  });

  it("writes every round's provider sessions of an auxiliary call and keeps their metadata in the trace", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-auxrounds-"));
    const bundle = new RunBundle(join(dir, "kb.sqlite"));
    const id = "55555555-5555-4555-8555-555555555555";
    const attempt = (retry: number, round: number, outcome: string) => ({
      retry, provider: "codex", accountNamespace: "unknown", manifestStatus: "verified",
      wrapper: { startedAtEpoch: 1, endedAtEpoch: 2, durationSeconds: 1, timeoutSeconds: 60,
        timedOut: false, stalled: outcome === "stalled", exitCode: 0, outcome },
      log: `round${round}-retry${retry}-log`, rolloutLog: `round${round}-retry${retry}-rollout`,
    });
    const providerRounds = [
      { round: 1, attempts: [attempt(1, 1, "stalled"), attempt(2, 1, "solution")] },
      { round: 2, attempts: [attempt(1, 2, "solution")] },
    ];
    const wrapperAttempts = { rounds: 2, attempts: 3, served: 2, stalled: 1, timedOut: 0, rejected: 0,
      unverified: 0, outcomes: { stalled: 1, solution: 2 } };
    bundle.appendTrace({
      attemptId: id, simulationId: "d-v1", iteration: 1, language: "python",
      candidateCode: "def rollout(w, s, dt, n):\n    return w\n",
      auxCalls: {
        selection: {
          prompt: "P", reply: "R", replySource: "file", agentLog: "round2-retry1-log",
          rolloutLog: "round2-retry1-rollout", repairPrompt: "RP", attempts: 2, providerRounds,
          wrapperAttempts, provenance: { exitCode: 0 }, tokens: null, durationMs: 7, failure: null,
        },
      },
    } as unknown as Parameters<RunBundle["appendTrace"]>[0]);
    const pd = join(dir, "attempts", id, "provider_selection");
    expect(readdirSync(pd).sort()).toEqual([
      "round-1.retry-001.log", "round-1.retry-001.rollout.jsonl",
      "round-1.retry-002.log", "round-1.retry-002.rollout.jsonl",
      "round-2.retry-001.log", "round-2.retry-001.rollout.jsonl",
    ]);
    expect(readFileSync(join(pd, "round-1.retry-002.rollout.jsonl"), "utf8")).toBe("round1-retry2-rollout");
    expect(readFileSync(join(pd, "round-2.retry-001.log"), "utf8")).toBe("round2-retry1-log");
    const trace = JSON.parse(readFileSync(join(dir, "trace.jsonl"), "utf8").trim());
    const sel = trace.auxCalls.selection;
    expect(sel.wrapperAttempts).toEqual(wrapperAttempts);
    expect(sel.providerRounds).toHaveLength(2);
    expect(sel.providerRounds[0].attempts[1]).toMatchObject({
      retry: 2, logBytes: Buffer.byteLength("round1-retry2-log"),
      rolloutLogBytes: Buffer.byteLength("round1-retry2-rollout"), wrapper: { outcome: "solution" },
    });
    expect(sel.providerRounds[0].attempts[1]).not.toHaveProperty("log");
    expect(sel.providerRounds[0].attempts[1]).not.toHaveProperty("rolloutLog");
  });

  it("writes every round's provider sessions of the generation call beside provider/", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-genrounds-"));
    const bundle = new RunBundle(join(dir, "kb.sqlite"));
    const id = "66666666-6666-4666-8666-666666666666";
    const attempt = (retry: number, round: number, outcome: string) => ({
      retry, provider: "codex", accountNamespace: "unknown", manifestStatus: "verified",
      wrapper: { startedAtEpoch: 1, endedAtEpoch: 2, durationSeconds: 1, timeoutSeconds: 60,
        timedOut: false, stalled: outcome === "stalled", exitCode: 0, outcome },
      log: `gen-round${round}-retry${retry}-log`, rolloutLog: `gen-round${round}-retry${retry}-rollout`,
    });
    const providerRounds = [
      { round: 1, attempts: [attempt(1, 1, "no_candidate"), attempt(2, 1, "stalled"), attempt(3, 1, "solution")] },
      { round: 2, attempts: [attempt(1, 2, "solution")] },
    ];
    const wrapperAttempts = { rounds: 2, attempts: 4, served: 2, stalled: 1, timedOut: 0, rejected: 1,
      unverified: 0, outcomes: { no_candidate: 1, stalled: 1, solution: 2 } };
    bundle.appendTrace({
      attemptId: id, simulationId: "d-v1", iteration: 0, language: "python",
      candidateCode: "def rollout(w, s, dt, n):\n    return w\n",
      agentLog: "gen-round2-retry1-log", agentRolloutLog: "gen-round2-retry1-rollout",
      providerAttempts: [attempt(1, 2, "solution")], providerRounds, wrapperAttempts,
    } as unknown as Parameters<RunBundle["appendTrace"]>[0]);
    const attemptDir = join(dir, "attempts", id);
    const gd = join(attemptDir, "provider_generation");
    expect(readdirSync(gd).sort()).toEqual([
      "round-1.retry-001.log", "round-1.retry-001.rollout.jsonl",
      "round-1.retry-002.log", "round-1.retry-002.rollout.jsonl",
      "round-1.retry-003.log", "round-1.retry-003.rollout.jsonl",
      "round-2.retry-001.log", "round-2.retry-001.rollout.jsonl",
    ]);
    expect(readFileSync(join(gd, "round-1.retry-001.log"), "utf8")).toBe("gen-round1-retry1-log");
    expect(readFileSync(join(gd, "round-1.retry-003.rollout.jsonl"), "utf8")).toBe("gen-round1-retry3-rollout");
    expect(readFileSync(join(gd, "round-2.retry-001.log"), "utf8")).toBe("gen-round2-retry1-log");
    // The existing generation record is unchanged: `provider/` holds the last round.
    expect(readdirSync(join(attemptDir, "provider")).sort()).toEqual(["retry-001.log", "retry-001.rollout.jsonl"]);
    expect(readFileSync(join(attemptDir, "provider", "retry-001.log"), "utf8")).toBe("gen-round2-retry1-log");
    const trace = JSON.parse(readFileSync(join(dir, "trace.jsonl"), "utf8").trim());
    expect(trace.wrapperAttempts).toEqual(wrapperAttempts);
    expect(trace.providerAttempts).toHaveLength(1);
    expect(trace.providerCache.attempts).toBe(1);
    expect(trace.providerRounds).toHaveLength(2);
    expect(trace.providerRounds[0].attempts[2]).toMatchObject({
      retry: 3, logBytes: Buffer.byteLength("gen-round1-retry3-log"),
      rolloutLogBytes: Buffer.byteLength("gen-round1-retry3-rollout"), wrapper: { outcome: "solution" },
    });
    expect(trace.providerRounds[0].attempts[2]).not.toHaveProperty("log");
    expect(trace.providerRounds[0].attempts[2]).not.toHaveProperty("rolloutLog");
    const manifest = JSON.parse(readFileSync(join(attemptDir, "manifest.json"), "utf8"));
    expect(manifest.wrapperAttempts).toEqual(wrapperAttempts);
    expect(manifest.providerRounds.map((r: { attempts: unknown[] }) => r.attempts.length)).toEqual([3, 1]);
  });

  it("writes no provider_generation/ for an attempt without generation rounds", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-norounds-"));
    const bundle = new RunBundle(join(dir, "kb.sqlite"));
    const id = "77777777-7777-4777-8777-777777777777";
    bundle.appendTrace({
      attemptId: id, simulationId: "d-v1", iteration: 0, language: "python", candidateCode: "x",
      providerAttempts: [{ retry: 1, provider: "codex", accountNamespace: "unknown", manifestStatus: "missing",
        log: "only-log" }],
    } as unknown as Parameters<RunBundle["appendTrace"]>[0]);
    expect(existsSync(join(dir, "attempts", id, "provider", "retry-001.log"))).toBe(true);
    expect(existsSync(join(dir, "attempts", id, "provider_generation"))).toBe(false);
    const trace = JSON.parse(readFileSync(join(dir, "trace.jsonl"), "utf8").trim());
    expect(trace).not.toHaveProperty("providerRounds");
    expect(trace).not.toHaveProperty("wrapperAttempts");
  });

  it("records an auxiliary call that returned NOTHING as absence, not as a missing file", () => {
    // The precondition that stops the test above passing vacuously: a null reply must leave NO
    // `reply_*.md` and a ZERO byte count, so "the call produced nothing" is a fact in the bundle
    // rather than an artifact that happens not to be there.
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-auxnull-"));
    const bundle = new RunBundle(join(dir, "kb.sqlite"));
    const id = "44444444-4444-4444-8444-444444444444";
    bundle.appendTrace({
      attemptId: id, simulationId: "d-v1", iteration: 1, language: "python", candidateCode: "x",
      auxCalls: {
        selection: {
          prompt: "P", reply: null, replySource: "none", agentLog: null, repairPrompt: null,
          attempts: 1, provenance: {}, tokens: null, durationMs: 1,
          failure: "selection call produced no output",
        },
      },
    } as unknown as Parameters<RunBundle["appendTrace"]>[0]);
    const attempt = join(dir, "attempts", id);
    expect(existsSync(join(attempt, "prompt_selection.md"))).toBe(true);
    expect(existsSync(join(attempt, "reply_selection.md"))).toBe(false);
    const trace = JSON.parse(readFileSync(join(dir, "trace.jsonl"), "utf8").trim());
    expect(trace.auxCalls.selection.replyBytes).toBe(0);
    expect(trace.auxCalls.selection.replySource).toBe("none");
    expect(trace.auxCalls.selection.failure).toMatch(/produced no output/);
  });

  it("v2 attempt artifacts preserve retries and repeated simulation ids while legacy aliases track last", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-attempts-"));
    const bundle = new RunBundle(join(dir, "kb.sqlite"));
    const base = (attemptId: string, code: string, admitted: boolean) => ({
      attemptId, simulationId: "d-v1", iteration: 1, language: "python", candidateCode: code,
      prompt: `prompt ${attemptId}`, promptProvenance: {
        sha256: sha256(`prompt ${attemptId}`), bytes: Buffer.byteLength(`prompt ${attemptId}`),
        providerPrefixSha256: sha256("prefix"), providerPrefixBytes: 6,
      },
      providerAttempts: [1, 2].map((retry) => ({
        retry, provider: "codex" as const, sessionId: `session-${retry}`, log: `log ${retry}`,
        tokens: { inputTokens: 10, cachedInputTokens: retry, outputTokens: 2,
          reasoningOutputTokens: 0, totalTokens: 12 },
      })),
      decision: { admitted, tier: "none", superseded: [], analysisId: null },
    } as unknown as Parameters<RunBundle["appendTrace"]>[0]);
    const a = "11111111-1111-4111-8111-111111111111";
    const b = "22222222-2222-4222-8222-222222222222";
    bundle.appendTrace(base(a, "first", false));
    bundle.appendTrace(base(b, "second", true));

    expect(readFileSync(join(dir, "attempts", a, "candidate.py"), "utf8")).toBe("first");
    expect(readFileSync(join(dir, "attempts", b, "candidate.py"), "utf8")).toBe("second");
    expect(readdirSync(join(dir, "attempts", a, "provider"))).toEqual(["retry-001.log", "retry-002.log"]);
    const manifest = JSON.parse(readFileSync(join(dir, "attempts", a, "manifest.json"), "utf8"));
    expect(manifest.prompt.sha256).toBe(sha256(`prompt ${a}`));
    expect(manifest.providerAttempts).toHaveLength(2);
    expect(manifest.providerCache).toMatchObject({ attempts: 2, inputTokens: 20, cachedInputTokens: 3 });
    const trace = readFileSync(join(dir, "trace.jsonl"), "utf8").trim().split("\n").map(JSON.parse);
    expect(trace.map((x) => x.attemptId)).toEqual([a, b]);
    expect(trace[0]).not.toHaveProperty("prompt");
  });

  it("persists delivered visual evidence inside the authoritative attempt without embedding bytes in trace", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-observation-"));
    const bundle = new RunBundle(join(dir, "kb.sqlite"));
    const png = Buffer.from(
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
      "base64",
    );
    const attemptId = "44444444-4444-4444-8444-444444444444";
    bundle.appendTrace({
      attemptId, simulationId: "d-v1", iteration: 0, language: "python", candidateCode: "pass",
      observationArtifact: {
        name: "dataset_observation.png", mediaType: "image/png", sha256: sha256(png),
        bytes: png.length, width: 1, height: 1, dataBase64: png.toString("base64"),
      },
      residualArtifact: {
        name: "candidate_residual.png", mediaType: "image/png", sha256: sha256(png),
        bytes: png.length, width: 1, height: 1, sourceSimulationId: "d-v0",
        toolVersion: "candidate-residual-visual/2", dataBase64: png.toString("base64"),
      },
    } as unknown as Parameters<RunBundle["appendTrace"]>[0]);

    expect(readFileSync(join(dir, "attempts", attemptId, "observations", "dataset_observation.png")))
      .toEqual(png);
    expect(readFileSync(join(dir, "attempts", attemptId, "observations", "candidate_residual.png")))
      .toEqual(png);
    const trace = JSON.parse(readFileSync(join(dir, "trace.jsonl"), "utf8"));
    expect(trace.observationArtifact).toMatchObject({ sha256: sha256(png), bytes: png.length });
    expect(trace.observationArtifact).not.toHaveProperty("dataBase64");
    expect(trace.residualArtifact).toMatchObject({
      sha256: sha256(png), bytes: png.length, sourceSimulationId: "d-v0",
    });
    expect(trace.residualArtifact).not.toHaveProperty("dataBase64");
  });

  it("fails loudly on an attempt-id collision instead of overwriting evidence", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-collision-"));
    const bundle = new RunBundle(join(dir, "kb.sqlite"));
    const event = { attemptId: "33333333-3333-4333-8333-333333333333", simulationId: "d-v1",
      iteration: 0, candidateCode: "one" } as unknown as Parameters<RunBundle["appendTrace"]>[0];
    bundle.appendTrace(event);
    expect(() => bundle.appendTrace({ ...event, candidateCode: "two" }))
      .toThrowError(BundleWriteError);
    expect(readFileSync(join(dir, "attempts", event.attemptId, "candidate.py"), "utf8")).toBe("one");
  });

  it("fails fast when a bundle destination contains evidence from an earlier run", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-reuse-"));
    new RunBundle(join(dir, "kb.sqlite"));
    writeFileSync(join(dir, "attempts", "stale.py"), "stale");
    expect(() => new RunBundle(join(dir, "kb.sqlite"))).toThrowError(BundleReuseError);
    expect(readFileSync(join(dir, "attempts", "stale.py"), "utf8")).toBe("stale");
  });

  it("commits an attempt directory atomically and removes an uncommitted temporary directory", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-atomic-"));
    const bundle = new RunBundle(join(dir, "kb.sqlite"));
    const attemptId = "44444444-4444-4444-8444-444444444444";
    const event = {
      attemptId, simulationId: "d-v1", iteration: 0, candidateCode: "candidate",
      providerAttempts: [{ retry: 1, provider: "codex", log: Symbol("unwritable") }],
    } as unknown as Parameters<RunBundle["appendTrace"]>[0];
    expect(() => bundle.appendTrace(event)).toThrowError(BundleWriteError);
    expect(existsSync(join(dir, "attempts", attemptId))).toBe(false);
    expect(readdirSync(join(dir, "attempts")).filter((f) => f.includes(attemptId))).toEqual([]);
  });

  it("recovers trace.jsonl deterministically from authoritative per-attempt events after a crash point", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-reconcile-"));
    const kbPath = join(dir, "kb.sqlite");
    const attemptId = "66666666-6666-4666-8666-666666666666";
    const bundle = new RunBundle(kbPath, {
      faultInjection: (point) => { if (point === "after_attempt_commit") throw new Error("simulated crash"); },
    });
    const event: Parameters<RunBundle["appendTrace"]>[0] = {
      attemptId, simulationId: "d-v1", iteration: 3, candidateCode: "candidate",
    } as unknown as Parameters<RunBundle["appendTrace"]>[0];
    expect(() => bundle.appendTrace(event)).toThrow(/simulated crash/);
    expect(existsSync(join(dir, "attempts", attemptId, "event.json"))).toBe(true);
    expect(readFileSync(join(dir, "trace.jsonl"), "utf8")).toBe("");

    writeFileSync(join(dir, "trace.jsonl"), "{partial");
    RunBundle.reconcileTrace(kbPath);
    const lines = readFileSync(join(dir, "trace.jsonl"), "utf8").trim().split("\n").map(JSON.parse);
    expect(lines.map((x) => x.attemptId)).toEqual([attemptId]);
  });

  it("derives trace and metrics legacy token totals from every authoritative provider retry", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-tokens-"));
    const kbPath = join(dir, "kb.sqlite");
    const kb = new KB(kbPath);
    const bundle = new RunBundle(kbPath);
    const attemptId = "77777777-7777-4777-8777-777777777777";
    bundle.appendTrace({
      attemptId, simulationId: "d-v1", iteration: 0, candidateCode: "candidate",
      tokens: { inputTokens: 1, outputTokens: 1, totalTokens: 2 },
      providerAttempts: [
        { retry: 1, provider: "codex", tokens: { inputTokens: 10, cachedInputTokens: 4,
          outputTokens: 2, reasoningOutputTokens: 0, totalTokens: 12 } },
        { retry: 2, provider: "codex", tokens: { inputTokens: 20, cachedInputTokens: 12,
          outputTokens: 2, reasoningOutputTokens: 0, totalTokens: 22 } },
      ],
    } as unknown as Parameters<RunBundle["appendTrace"]>[0]);
    bundle.finalize({ runId: "r", admitted: 0, rejected: 1, iterations: [{
      iteration: 0, datasetId: "d", agent: "a", simulationId: "d-v1",
      admitted: false, ran: false, tier: "none", valRmse: null, superseded: [], analysisId: null,
      message: "rejected",
    }] }, kb);
    kb.close();
    const trace = JSON.parse(readFileSync(join(dir, "trace.jsonl"), "utf8"));
    const metrics = JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8"));
    expect(trace.tokens).toEqual({ inputTokens: 30, outputTokens: 4, totalTokens: 34 });
    expect(metrics).not.toHaveProperty("tokenUsage");
  });

  it("publishes workbench preflight repair attrition at bundle level", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-preflight-"));
    const kbPath = join(dir, "kb.sqlite");
    const kb = new KB(kbPath);
    const bundle = new RunBundle(kbPath);
    bundle.finalize({
      runId: "preflight",
      admitted: 1,
      rejected: 1,
      attempted: 2,
      executed: 1,
      executionRate: 0.5,
      preflightRepairs: 1,
      iterations: [
        {
          iteration: 0, datasetId: "d", agent: "a", simulationId: "d-v1",
          admitted: false, ran: false, tier: "none", valRmse: null, superseded: [],
          analysisId: null, preflightRepairs: 1, message: "repaired then rejected",
        },
        {
          iteration: 1, datasetId: "d", agent: "a", simulationId: "d-v1",
          admitted: true, ran: true, tier: "execution", valRmse: 1, superseded: [],
          analysisId: "d-a001", preflightRepairs: 0, message: "admitted",
        },
      ],
    }, kb);
    kb.close();

    const metrics = JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8"));
    expect(metrics).toMatchObject({
      executed: 1,
      executionRate: 0.5,
      preflightRepairCount: 1,
      preflightRepairedAttempts: 1,
      preflightRepairRate: 0.5,
    });
  });

  it("metrics.json carries the authoritative headline number", async () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-headline-"));
    const kb = join(dir, "kb.sqlite");
    await runCommand({
      kb, datasets: "ds1,ds2", agent: "a", iterations: 3,
      eval: "stub", analysis: "stub", quiet: true,
    });
    const metrics = JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8"));

    expect(metrics.headline).toBeTruthy();
    // The LAST declared dataset: the problem this run finishes on.
    expect(metrics.headline.datasetId).toBe("ds2");
    expect(metrics.headline.simulationId).toBeTruthy();
    expect(typeof metrics.headline.valRmse).toBe("number");
    expect(metrics.headline).toHaveProperty("scoredHorizon");
    expect(metrics.headline).toHaveProperty("admissionHorizon");

    // It IS the KB's declared best for that dataset — a consumer reads this field and must never
    // re-derive it from result.json's per-iteration valRmse (a cross-horizon min).
    expect(metrics.headline.valRmse).toBe(metrics.perDataset.ds2.bestValRmse);
    expect(metrics.headline.simulationId).toBe(metrics.perDataset.ds2.bestSimulationId);
    // …and it can never be an earlier dataset's number.
    expect(metrics.headline.datasetId).not.toBe("ds1");
  });

  it("the headline is the LAST dataset, at any list length and in any order", async () => {
    // Falsifiability, in the two directions that matter. THREE datasets, so an implementation that
    // hardcoded "the second one" cannot pass by coincidence. And the order is reversed relative
    // to the test above, so "the alphabetically last" and "the one named ds2" cannot pass either.
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-headline-order-"));
    await runCommand({
      kb: join(dir, "kb.sqlite"), datasets: "ds3,ds2,ds1", agent: "a", iterations: 2,
      eval: "stub", analysis: "stub", quiet: true,
    });
    const metrics = JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8"));
    expect(metrics.headline.datasetId).toBe("ds1");
    // and every dataset really did run, so "last" is a choice among three, not the only one present
    expect(Object.keys(metrics.perDataset).sort()).toEqual(["ds1", "ds2", "ds3"]);
  });

  it("a SINGLE-dataset run reports a headline and no probe keys", async () => {
    // A run with one dataset reports that dataset as its headline.
    const dir = mkdtempSync(join(tmpdir(), "autosim-bundle-headline-single-"));
    await runCommand({
      kb: join(dir, "kb.sqlite"), datasets: "ds1", agent: "a", iterations: 2,
      eval: "stub", analysis: "stub", quiet: true,
    });
    const metrics = JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8"));
    expect(metrics.headline.datasetId).toBe("ds1");
    expect(typeof metrics.headline.valRmse).toBe("number");
    expect(metrics).not.toHaveProperty("probe");
  });

  it("records the in-run skill tree once per run, content-addressed and re-verifiable", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-skillbundle-"));
    const kbPath = join(dir, "kb.sqlite");
    const kb = new KB(kbPath);
    kb.addDataset({ id: "d1", description: "x" });
    const b = new RunBundle(kbPath);
    const skill = renderAgentSkill({
      language: "python", staticFields: false,
      observe: true,
      mc: "execution",
      pythonLibs: ["numpy"],
    });
    b.writeRunJson(RunSpec.parse({ id: "r", datasets: [{ id: "d1" }], agent: "a",
      iterations: 0 }), kb, { skill });
    const runJson = JSON.parse(readFileSync(join(dir, "run.json"), "utf8"));
    expect(runJson.skill.contentSha256).toBe(skill.contentSha256);
    // The recorded hash must be recomputable from the bytes the bundle actually persisted.
    const onDisk = skill.files.map((f) => ({
      name: f.name,
      sha256: sha256(readFileSync(join(dir, "skill", f.name), "utf8")),
    }));
    expect(skillContentSha256(onDisk)).toBe(runJson.skill.contentSha256);
    kb.close();
  });

  it("records the probed Julia environment identity beside packageLockHash", () => {
    // Without this a bundle cannot say which side of a Julia environment change it ran on — and the
    // package inventory the agent was shown depends entirely on that. `packageLockHash` pins only
    // the Python side.
    const dir = mkdtempSync(join(tmpdir(), "autosim-juliaenv-"));
    const kbPath = join(dir, "kb.sqlite");
    const kb = new KB(kbPath);
    kb.addDataset({ id: "d1", description: "x" });
    new RunBundle(kbPath).writeRunJson(
      RunSpec.parse({ id: "r", datasets: [{ id: "d1" }], agent: "a", modelLang: "julia",
        iterations: 0 }),
      kb,
      { julia: {
        project: "/venv/julia_env/Project.toml", version: "1.12.6",
        projectSha256: "159873000987e8", manifestSha256: "094c71e884a9fd",
      } },
    );
    const env = JSON.parse(readFileSync(join(dir, "run.json"), "utf8")).env;
    expect(env.juliaManifestHash).toBe("094c71e884a9fd");
    expect(env.juliaProjectHash).toBe("159873000987e8");
    expect(env.juliaProject).toBe("/venv/julia_env/Project.toml");
    expect(env.juliaVersion).toBe("1.12.6");
    kb.close();
  });

  it("records null Julia identity on a python run (never a fabricated hash)", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-juliaenv-off-"));
    const kbPath = join(dir, "kb.sqlite");
    const kb = new KB(kbPath);
    kb.addDataset({ id: "d1", description: "x" });
    new RunBundle(kbPath).writeRunJson(
      RunSpec.parse({ id: "r", datasets: [{ id: "d1" }], agent: "a", iterations: 0, modelLang: "python" }),
      kb, {},
    );
    const env = JSON.parse(readFileSync(join(dir, "run.json"), "utf8")).env;
    expect(env.juliaManifestHash).toBeNull();
    expect(env.juliaProject).toBeNull();
    expect(env.packageLockHash).toMatch(/^[0-9a-f]{64}$/);   // the python side is still pinned
    kb.close();
  });

  it("records no skill tree for a run without an agent (stub analysis)", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-skillbundle-off-"));
    const kbPath = join(dir, "kb.sqlite");
    const kb = new KB(kbPath);
    kb.addDataset({ id: "d1", description: "x" });
    new RunBundle(kbPath).writeRunJson(
      RunSpec.parse({ id: "r", datasets: [{ id: "d1" }], agent: "a", iterations: 0 }),
      kb, {},
    );
    const runJson = JSON.parse(readFileSync(join(dir, "run.json"), "utf8"));
    expect(runJson.skill).toBeNull();
    expect(existsSync(join(dir, "skill"))).toBe(false);
    kb.close();
  });
});
