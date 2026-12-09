import { describe, it, expect, beforeEach } from "vitest";
import { mkdtempSync, writeFileSync, readFileSync, chmodSync, rmSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { KB } from "../kb/store.js";
import { extractFit, extractRollout } from "../analysis/extract.js";
import { StubEvalClient } from "../eval/stub.js";
import { StubAnalysis } from "../analysis/stub.js";
import { StubSelection } from "../analysis/iterationCalls.js";
import { runIteration, runDiscovery, definesFit, reEvalSplits, scoreHeldOutTest, type LoopDeps } from "./discovery.js";
import { readHeldOutTest, readRecordedHeldOutTest } from "./heldOutTest.js";
import type { EvalClient } from "../eval/client.js";
import type { AnalysisMethod } from "../analysis/method.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import { RunSpec } from "../protocol/runspec.js";
import type { TraceEvent } from "./types.js";
import { REJECTED_SUBDIR, resolveStagedRollout, stagedSimulationId } from "./rolloutStaging.js";

function deps(kb: KB, opts: { alwaysFail?: boolean } = {}): LoopDeps {
  return { kb, evalClient: new StubEvalClient(opts), method: new StubAnalysis() };
}

describe("runIteration", () => {
  let kb: KB;
  beforeEach(() => {
    kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "wave dynamics" });
  });

  it("admits a passing candidate and stores simulation + analysis", async () => {
    const log = await runIteration(deps(kb), {
      datasetId: "d1", agent: "a",
      iteration: 0,
    });
    expect(log.admitted).toBe(true);
    expect(kb.getSimulation(log.simulationId)).not.toBeNull();
    expect(kb.getSimulation(log.simulationId)?.createdByAnalysisId).toBe(log.analysisId);
    expect(kb.listAnalyses({ datasetId: "d1" })).toHaveLength(1);
  });

  it("threads nScoredFields (velocity-only scoring) into every eval request", async () => {
    // Records the outgoing EvalRequest so we can assert the RunSpec-level nScoredFields
    // reaches the data plane on BOTH the selection eval and each confirm-seeds re-eval.
    const seen: (number | undefined)[] = [];
    const recording: EvalClient = {
      async evaluate(req) {
        seen.push(req.nScoredFields);
        return EvalResponse.parse({
          ran: true, shapeOk: true, finite: true, valRmse: 0.01, rolloutHorizon: 4,
        });
      },
    };
    await runIteration({ kb, evalClient: recording, method: new StubAnalysis() }, {
      datasetId: "d1", agent: "a",
      iteration: 0, nScoredFields: 2, confirmSeeds: 2,
    });
    // selection eval + 2 confirm-seeds evals, all carrying nScoredFields=2.
    expect(seen.length).toBe(3);
    expect(seen.every((n) => n === 2)).toBe(true);
  });

  it("harvests fit() into a first-class calibration when a fitted simulation is admitted", async () => {
    const fitMethod: AnalysisMethod = {
      name: "fitter",
      async run() {
        return {
          candidate: {
            runCode: "def fit(train):\n    return 'k'\ndef rollout(d, s, dt, n):\n    return d",
            language: "python", tags: ["agent"], notes: "",
          },
          comparedSimulationIds: [], findings: "f", parents: [], 
        };
      },
    };
    const log = await runIteration({ kb, evalClient: new StubEvalClient(), method: fitMethod }, {
      datasetId: "d1", agent: "a", iteration: 0,
    });
    expect(log.admitted).toBe(true);
    const cals = kb.listCalibrations({ datasetId: "d1" });
    expect(cals).toHaveLength(1);
    expect(cals[0]!.code).toContain("def fit");
    expect(cals[0]!.code).not.toContain("def rollout");
    expect(cals[0]!.simulationIds).toEqual([log.simulationId]);
  });

  it("confirm-seeds: runs ALL N re-evals (parallelized) and aggregates order-invariantly", async () => {
    // The confirm loop is `mapLimit`-parallel. Correctness must be identical to serial —
    // `confirmations` is a count and `seedValMean/Std` reduce order-invariantly. A recording client
    // returns a distinct valRmse per seed and ADMITS seeds 1-3 (rmse 0.01) but not seed 4 (rmse 5.0
    // and the wrong shape), across a partition-blind concurrency.
    const seedsSeen: number[] = [];
    const client: EvalClient = {
      async evaluate(req) {
        const s = req.seed ?? 0;
        if (s > 0) seedsSeen.push(s); // a confirm re-eval (selection eval uses seed 0)
        const val = s === 4 ? 5.0 : 0.01; // seed 4 returns the wrong shape: below execution
        return EvalResponse.parse({ ran: true, shapeOk: s !== 4, finite: true, valRmse: val, rolloutHorizon: 4 });
      },
    };
    const log = await runIteration({ kb, evalClient: client, method: new StubAnalysis() }, {
      datasetId: "d1", agent: "a",
      iteration: 0, confirmSeeds: 4,
    });
    expect(log.admitted).toBe(true);
    // All four confirm seeds ran (none dropped by the parallelization).
    expect(seedsSeen.sort()).toEqual([1, 2, 3, 4]);
    const m = kb.getSimulation(log.simulationId)?.metrics as Record<string, number>;
    expect(m.confirmations).toBe(3); // seeds 1-3 admit, seed 4 (wrong shape) does not
    // seedValMean over the four finite vals {0.01,0.01,0.01,5.0} = 1.2575, order-invariant.
    expect(m.seedValMean).toBeCloseTo((0.01 * 3 + 5.0) / 4, 9);
  });

  it("stages the rollout artifact for an admit, rings it for a reject (only on selection eval)", async () => {
    const dir = mkdtempSync(join(tmpdir(), "rollouts-"));
    const dumpSeen: (string | undefined)[] = [];
    const visionState: {
      last?: { id: string; runCode: string };
      lastAdmitted?: { id: string; rolloutPath: string };
    } = {};
    // A client that simulates the parent-side staging: when dumpRollout is set, write a fake artifact.
    const makeClient = (admit: boolean): EvalClient => ({
      async evaluate(req) {
        dumpSeen.push(req.dumpRollout);
        if (req.dumpRollout) writeFileSync(req.dumpRollout, "fake-npz");
        return EvalResponse.parse({ ran: true, shapeOk: admit, finite: true,
          valRmse: admit ? 0.01 : 5.0, rolloutHorizon: 4 });
      },
    });
    // ADMIT: the staged artifact must PERSIST.
    const admitLog = await runIteration({ kb, evalClient: makeClient(true), method: new StubAnalysis() }, {
      datasetId: "d1", agent: "a",
      iteration: 0, rolloutDir: dir, confirmSeeds: 1,
      visionState,
    });
    expect(admitLog.admitted).toBe(true);
    const admitted = resolveStagedRollout(dir, admitLog.simulationId);
    expect(admitted).not.toBeNull();
    expect(existsSync(admitted!)).toBe(true);
    expect(visionState.lastAdmitted).toEqual({ id: admitLog.simulationId, rolloutPath: admitted });
    // Only the SELECTION eval carried dumpRollout — the confirm-seed re-eval did not.
    expect(dumpSeen.filter(Boolean)).toHaveLength(1);

    // REJECT (wrong shape, below execution): the staged artifact must LEAVE the admitted namespace.
    dumpSeen.length = 0;
    let residualTarget: { id: string; rolloutPath: string } | undefined;
    const captureMethod: AnalysisMethod = {
      name: "capture-residual-target",
      async run(context) {
        residualTarget = context.candidateResidualTarget;
        return new StubAnalysis().run(context);
      },
    };
    const rejTraces: TraceEvent[] = [];
    const rejLog = await runIteration({ kb, evalClient: makeClient(false), method: captureMethod }, {
      datasetId: "d1", agent: "a",
      iteration: 1, rolloutDir: dir, visionState,
      emitTrace: (e) => rejTraces.push(e),
    });
    expect(rejLog.admitted).toBe(false);
    expect(residualTarget).toEqual(visionState.lastAdmitted);
    const staged = dumpSeen.find(Boolean)!;
    expect(existsSync(staged)).toBe(false); // no longer under the admitted simulation id
    // ... but it is RETAINED in the per-dataset ring, and the trace says where. A rejected rollout
    // was the one artifact a post-hoc review could never recover; the ring bounds the disk cost of
    // keeping it. `resolveStagedRollout` must still not serve it under the shared simulation id.
    const ringed = join(dir, REJECTED_SUBDIR, basename(staged));
    expect(existsSync(ringed)).toBe(true);
    expect(rejTraces[0]?.rolloutArtifact).toBe(`${REJECTED_SUBDIR}/${basename(staged)}`);
    expect(resolveStagedRollout(dir, rejLog.simulationId)).toBeNull(); // ring is not a replay source
    rmSync(dir, { recursive: true, force: true });
  });

  it("two claimants of one simulation-id slot stage to distinct artifacts", async () => {
    // A simulation id is allocated from the ADMITTED count, so every candidate evaluated between two
    // admissions claims the SAME id. Staging keyed by that id is a shared write path: the later
    // claimant's dump lands on the earlier one's bytes. Keying by attempt makes each evaluation's
    // artifact its own file, and the trace names the one that survived.
    const dir = mkdtempSync(join(tmpdir(), "rollouts-collide-"));
    const staged: string[] = [];
    const traces: TraceEvent[] = [];
    // Each evaluation writes its own recognisable bytes, so a clobber is detectable by content.
    const client = (rmse: number): EvalClient => ({
      async evaluate(req) {
        if (req.dumpRollout) {
          staged.push(req.dumpRollout);
          writeFileSync(req.dumpRollout, `npz-rmse-${rmse}`);
        }
        return EvalResponse.parse({ ran: true, shapeOk: rmse <= 1, finite: true, valRmse: rmse, rolloutHorizon: 4 });
      },
    });
    const iterate = (iteration: number, rmse: number) => runIteration(
      { kb, evalClient: client(rmse), method: new StubAnalysis() },
      {
        datasetId: "d1", agent: "a",
        iteration, rolloutDir: dir,
        emitTrace: (e) => traces.push(e),
      },
    );
    // Both iterations claim the same slot: the first is rejected (frozen, rmse 5.0) so it never
    // increments the admitted count that names the second.
    const first = await iterate(0, 5.0);
    const second = await iterate(1, 0.01);
    expect(first.admitted).toBe(false);
    expect(second.admitted).toBe(true);
    expect(second.simulationId).toBe(first.simulationId); // same logical slot — the whole point

    // Distinct files, so neither claimant could ever have written over the other.
    expect(staged).toHaveLength(2);
    expect(staged[0]).not.toBe(staged[1]);
    // Both resolve back to the shared simulation id, so retention and replay still key on it.
    expect(staged.map((p) => stagedSimulationId(basename(p)))).toEqual([first.simulationId, first.simulationId]);
    // The surviving artifact is the admitted claimant's own bytes, not a slot-shaped overwrite.
    expect(existsSync(staged[0]!)).toBe(false); // rejected: moved out of the admitted namespace
    expect(readFileSync(staged[1]!, "utf8")).toBe("npz-rmse-0.01");
    expect(resolveStagedRollout(dir, second.simulationId)).toBe(staged[1]);
    // The rejected claimant's bytes survive in the ring under the SAME shared simulation id, and the
    // separate namespace is what keeps `resolveStagedRollout` (asserted above) from serving them as
    // the admitted simulation's rollout.
    expect(readFileSync(join(dir, REJECTED_SUBDIR, basename(staged[0]!)), "utf8")).toBe("npz-rmse-5");
    // The trace attributes the artifact to the evaluation that produced it — no val_rmse matching.
    expect(traces.map((e) => e.rolloutArtifact)).toEqual([
      `${REJECTED_SUBDIR}/${basename(staged[0]!)}`, basename(staged[1]!),
    ]);
    rmSync(dir, { recursive: true, force: true });
  });

  it("records raw parent declarations but keeps the selected parent", async () => {
    // Create the parent.
    const first = await runIteration(deps(kb), {
      datasetId: "d1", agent: "a", iteration: 0,
    });
    expect(first.admitted).toBe(true);
    const realParent = first.simulationId;
    // The method returns two declarations, including a ghost. Neither may override the selection
    // call's choice; they remain trace-only audit input.
    const ghost = "d1-v999";
    const declaringMethod: AnalysisMethod = {
      name: "declarer",
      async run() {
        return {
          candidate: {
            runCode: `# PARENT: ${realParent}\n# PARENT: ${ghost}\ndef rollout(d, s, dt, n):\n    return d`,
            language: "python", tags: ["agent"], notes: "",
          },
          comparedSimulationIds: [realParent, ghost], findings: "f",
          parents: [{ id: realParent }, { id: ghost }],
        };
      },
    };
    const traces: TraceEvent[] = [];
    const log = await runIteration({ kb, evalClient: new StubEvalClient(), method: declaringMethod, selector: new StubSelection() }, {
      datasetId: "d1", agent: "a",
      iteration: 1, emitTrace: (e) => traces.push(e),
    });
    expect(log.admitted).toBe(true);
    // The trace records both raw ids, including the ignored ghost.
    expect(traces[0]!.declaredParents).toEqual([realParent, ghost]);
    // Lineage uses only the selected parent.
    expect(kb.parentsOf(log.simulationId)).toEqual([realParent]);
  });

  it("falls back to proposal.json parentSimulationIds when # PARENT: header is omitted", async () => {
    const first = await runIteration({ kb, evalClient: new StubEvalClient(), method: new StubAnalysis() }, {
      datasetId: "d1", agent: "a", iteration: 0,
    });
    const second = await runIteration({ kb, evalClient: new StubEvalClient(), method: new StubAnalysis() }, {
      datasetId: "d1", agent: "a", iteration: 1,
    });
    expect(first.admitted && second.admitted).toBe(true);
    // Selection picks second, while candidate omits # PARENT: and declares first in proposal.json.
    const proposalParentMethod: AnalysisMethod = {
      name: "proposal-parent",
      async run() {
        return {
          candidate: {
            runCode: "def rollout(d, s, dt, n):\n    return d",
            language: "python", tags: ["agent"], notes: "",
            parentDeclarationWaived: { expected: "one" as const, received: 0 },
            proposal: {
              parentSimulationIds: [first.simulationId],
              observationIds: ["obs-1"],
              hypothesis: "Revising the earlier root fixes drift over longer horizons.",
              change: "Adjust damping coefficient on root.",
              expectedChanges: { valRmse: "decrease" as const },
            },
          },
          comparedSimulationIds: [first.simulationId], findings: "f", parents: [],
        };
      },
    };
    const traces: TraceEvent[] = [];
    const phases: string[] = [];
    const log = await runIteration(
      { kb, evalClient: new StubEvalClient(), method: proposalParentMethod, selector: new StubSelection() },
      {
        datasetId: "d1", agent: "a", iteration: 2, confirmSeeds: 1,
        emitTrace: (e) => traces.push(e),
        onPhase: (e) => phases.push(`${e.phase}:${e.state}`),
      },
    );
    expect(log.admitted).toBe(true);
    expect(traces[0]!.declaredParents).toEqual([first.simulationId]);
    expect(traces[0]!.parentDeclarationWaived).toEqual({ expected: "one", received: 0 });
    expect(typeof traces[0]!.timingMs.confirm).toBe("number");
    expect(kb.parentsOf(log.simulationId)).toEqual([first.simulationId]);
    expect(phases).toContain("confirm:start");
    expect(phases).toContain("confirm:end");
  });

  it("admits a passing candidate without fit() and harvests no calibration", async () => {
    const log = await runIteration(deps(kb), {
      datasetId: "d1", agent: "a",
      iteration: 0,
    });
    expect(log.admitted).toBe(true);
    expect(kb.listCalibrations({ datasetId: "d1" })).toHaveLength(0);
  });

  it("stores a failure report: diagnosis on the admitted analysis, and on a rejection's dead-end", async () => {
    const diagEval = (good: boolean): EvalClient => ({
      async evaluate() {
        return EvalResponse.parse({
          ran: true, shapeOk: good, finite: good, valRmse: good ? 0.1 : null,
          errorTrace: { summary: "UNSTABLE: |pred| grows to 50x truth", localization: {}, spectral: {}, perField: {}, conservation: {}, stability: 50, worstStep0Rmse: null },
        });
      },
    });
    // admit: the analysis carries the diagnosis (the failure report for an admitted sim)
    const a = await runIteration({ kb, evalClient: diagEval(true), method: new StubAnalysis() }, {
      datasetId: "d1", agent: "x", iteration: 0,
    });
    expect(kb.getAnalysis(a.analysisId!)?.diagnostics).toContain("UNSTABLE");

    // reject: the dataset's dead-end becomes a failure report carrying the diagnosis
    const kb2 = new KB(":memory:"); kb2.addDataset({ id: "d1" });
    await runIteration({ kb: kb2, evalClient: diagEval(false), method: new StubAnalysis() }, {
      datasetId: "d1", agent: "x", iteration: 0,
    });
    expect(kb2.getDataset("d1")?.deadEnds[0]).toContain("UNSTABLE");

    // …and the stability scalar the diagnosis is built from is PERSISTED, so the battery's advertised
    // `stabilityFinite` facet has a flat source (the value also rides in `errorTrace.stability`).
    expect(kb.getSimulation(a.simulationId)?.metrics.stability).toBe(50);
  });

  it("propagates parentDiagnostics from the parent's Analysis record after call 3 overwrites notes", async () => {
    const diagEval: EvalClient = {
      async evaluate() {
        return EvalResponse.parse({
          ran: true, shapeOk: true, finite: true, valRmse: 0.1,
          errorTrace: {
            summary: "worst field: temp (rmse 0.1)",
            localization: {}, spectral: {}, perField: {}, conservation: {}, stability: 1.0, worstStep0Rmse: null,
          },
        });
      },
    };
    const seenParentDiagnostics: Array<string | null | undefined> = [];
    const stub = new StubAnalysis();
    const recordingMethod: AnalysisMethod = {
      name: "recording",
      async run(ctx) {
        seenParentDiagnostics.push(ctx.parentDiagnostics);
        return stub.run(ctx);
      },
    };
    const summarizer = {
      name: "stub-summary",
      async summarize() {
        return {
          summary: "Narrative summary without a diagnostics marker.",
          call: { prompt: "", provenance: {}, tokens: null, durationMs: 0, failure: null },
        };
      },
    };
    const loopDeps: LoopDeps = {
      kb,
      evalClient: diagEval,
      method: recordingMethod,
      selector: new StubSelection(),
      summarizer,
    };

    const first = await runIteration(loopDeps, { datasetId: "d1", agent: "a", iteration: 0 });
    expect(first.admitted).toBe(true);
    expect(kb.getSimulation(first.simulationId)?.notes).toBe("Narrative summary without a diagnostics marker.");
    expect(kb.getAnalysis(first.analysisId!)?.diagnostics).toBe("worst field: temp (rmse 0.1)");

    const second = await runIteration(loopDeps, { datasetId: "d1", agent: "a", iteration: 1 });
    expect(second.admitted).toBe(true);
    expect(seenParentDiagnostics).toEqual([null, "worst field: temp (rmse 0.1)"]);
  });

  it("multi-seed re-validation tags an admitted simulation confirmed", async () => {
    const log = await runIteration(deps(kb), {
      datasetId: "d1", agent: "a",
      iteration: 0, confirmSeeds: 2,
    });
    expect(log.admitted).toBe(true);
    const sim = kb.getSimulation(log.simulationId);
    expect(sim?.metrics.confirmations).toBe(2);   // re-admits on both fresh seeds
    expect(sim?.tags).toContain("confirmed");
  });

  it("rejects under execution MC when the simulation does not run, storing no simulation but a dead-end", async () => {
    const log = await runIteration(deps(kb, { alwaysFail: true }), {
      datasetId: "d1", agent: "a",
      iteration: 0,
    });
    expect(log.admitted).toBe(false);
    expect(kb.listSimulations({ datasetId: "d1" })).toHaveLength(0);
    expect(kb.listAnalyses({ datasetId: "d1" })).toHaveLength(0);
    expect(kb.getDataset("d1")?.deadEnds[0]).toContain("rejected d1-v1");
  });

  it("does not crash when the eval client throws (e.g. data-plane timeout)", async () => {
    const throwingEval: EvalClient = {
      async evaluate() {
        throw new Error("autosim-eval timed out after 120000ms");
      },
    };
    const d: LoopDeps = { kb, evalClient: throwingEval, method: new StubAnalysis() };
    // The run must continue: a failed eval is a non-running verdict, rejected
    // under execution MC, with the failure surfaced in the message.
    const log = await runIteration(d, {
      datasetId: "d1", agent: "a",
      iteration: 0,
    });
    expect(log.admitted).toBe(false);
    expect(log.message).toContain("eval failed");
    expect(kb.listSimulations({ datasetId: "d1" })).toHaveLength(0);
    expect(kb.getDataset("d1")?.deadEnds[0]).toContain("eval failed");
  });

});

describe("conditional split scoring (eval cost optimization)", () => {
  it("definesFit detects a fit() definition (drives the train-iff-fit split)", () => {
    expect(definesFit("def rollout(d,s,dt,n):\n    return d")).toBe(false);
    expect(definesFit("def fit(train):\n    return {}\ndef rollout(d,s,dt,n):\n    return d")).toBe(true);
    expect(definesFit("def  fit (train): pass")).toBe(true);
  });

  // 🔴 The regression this suite could not fail on: every fixture above is PYTHON source, so a
  // Python-only detector passed while 1,330 Julia candidates across 98 runs wrote a
  // `function fit(train)` the parent never saw. No detection ⇒ no `train` split requested ⇒ no
  // `train_fit.npz` staged ⇒ the child's `callable(fit) and exists(train_fit.npz)` gate failed on
  // the FILE, and each candidate was scored on its unfitted fallback — a different program.
  it("definesFit detects the JULIA spellings too (the 98-run dead-hook regression)", () => {
    expect(definesFit("function fit(train)\n    return \"\"\nend")).toBe(true);
    expect(definesFit("function  fit ( train )\nend")).toBe(true);
    expect(definesFit("fit(train) = begin\n    global K = 1.0\nend")).toBe(true);
    expect(definesFit("fit(train)::String = \"noop\"")).toBe(true);
  });

  it("definesFit does not mistake a CALL to fit, or a fit-suffixed name, for a definition", () => {
    expect(definesFit("function rollout(w,s,dt,n)\n    p = fit(w)\n    return w\nend")).toBe(false);
    expect(definesFit("bestfit(x) = x")).toBe(false);
    expect(definesFit("function rollout(w,s,dt,n)\n    return curvefit(w)\nend")).toBe(false);
  });

  it("per-iteration scores val only (no fit ⇒ no train, never test); test scored at run-end on the best → KB", async () => {
    const kb = new KB(":memory:");
    const seen: string[][] = [];
    const client: EvalClient = {
      async evaluate(req) {
        seen.push(req.splits);
        const hasTest = req.splits.includes("test");
        return EvalResponse.parse({
          ran: true, shapeOk: true, finite: true,
          valRmse: hasTest ? null : 0.2,
          testRmse: hasTest ? 0.5 : null,
          testPerStepRmse: hasTest ? Array.from({ length: 16 }, (_, i) => 0.1 * (i + 1)) : null,
          // facets on the test pass arrive in the val*Penalty fields (sel=test) → persisted as test*
          valDynamicsPenalty: hasTest ? 0.9 : null,
          valSpectralPenalty: hasTest ? 0.3 : null,
          valVariancePenalty: hasTest ? 0.1 : null,
          rolloutHorizon: 16, message: "stub",
        });
      },
    };
    // A candidate with NO fit() → per-iteration splits should be ["val"] only.
    const noFitWriter: AnalysisMethod = {
      name: "w",
      async run() {
        return {
          candidate: { runCode: "def rollout(d,s,dt,n):\n    return d[-1:]", language: "python", tags: [], notes: "" },
          comparedSimulationIds: [], findings: "", parents: [], 
        };
      },
    };
    const spec = RunSpec.parse({ id: "t", datasets: [{ id: "d" }], agent: "a", iterations: 2 });
    await runDiscovery({ kb, evalClient: client, method: noFitWriter }, spec);
    const iterReqs = seen.filter((s) => !s.includes("test"));
    expect(iterReqs.length).toBeGreaterThan(0);
    expect(iterReqs.every((s) => JSON.stringify(s) === JSON.stringify(["val"]))).toBe(true); // val only, no train/test
    expect(seen.filter((s) => s.includes("test")).length).toBe(2); // the end-of-run test eval and the terminal pass
    const best = kb.bestSimulation("d");
    expect(best!.metrics.testRmse).toBe(0.5);                 // persisted to KB
    expect(best!.metrics.testRmseT1).toBeCloseTo(0.1);
    expect(best!.metrics.testRmseT16).toBeCloseTo(1.6);
    expect(best!.metrics.testDyn).toBe(0.9);                  // realism facets on the test split too
    expect(best!.metrics.testSpectral).toBe(0.3);
    expect(best!.metrics.testVar).toBe(0.1);
    kb.close();
  });

  it("rmse@T terminal pass: a second TEST eval at terminalHorizon persists the terminal metrics", async () => {
    const kb = new KB(":memory:");
    const reqs: import("../protocol/evalProtocol.js").EvalRequest[] = [];
    const client: EvalClient = {
      async evaluate(req) {
        reqs.push(req);
        const hasTest = req.splits.includes("test");
        const isTerm = req.rolloutHorizon != null;   // the terminal pass sets rolloutHorizon
        return EvalResponse.parse({
          ran: true, shapeOk: true, finite: true,
          valRmse: hasTest ? null : 0.2,
          testRmse: hasTest ? 0.5 : null,
          testPerStepRmse: hasTest ? Array.from({ length: 16 }, (_, i) => 0.1 * (i + 1)) : null,
          testTerminalRmse: isTerm ? 0.9 : null,
          terminalDivergedFrac: isTerm ? 0.25 : null,
          terminalSigmaClim: isTerm ? 0.8 : null,
          terminalDynamicsPenalty: isTerm ? 1.0 : null,
          rolloutHorizon: 16, message: "stub",
        });
      },
    };
    const noFitWriter: AnalysisMethod = {
      name: "w",
      async run() {
        return {
          candidate: { runCode: "def rollout(d,s,dt,n):\n    return d[-1:]", language: "python", tags: [], notes: "" },
          comparedSimulationIds: [], findings: "", parents: [], 
        };
      },
    };
    const spec = RunSpec.parse({ id: "t", datasets: [{ id: "d" }], agent: "a", iterations: 2 });
    await runDiscovery({ kb, evalClient: client, method: noFitWriter }, spec);
    // exactly one baked-horizon test pass + one terminal pass at T=256
    expect(reqs.filter((r) => r.splits.includes("test") && r.rolloutHorizon == null).length).toBe(1);
    const term = reqs.filter((r) => r.rolloutHorizon != null);
    expect(term.length).toBe(1);
    expect(term[0]!.rolloutHorizon).toBe(256);
    const best = kb.bestSimulation("d");
    expect(best!.metrics.testTerminalRmse).toBe(0.9);           // T-agnostic key
    expect(best!.metrics.terminalHorizon).toBe(256);            // the horizon it was scored at
    expect(best!.metrics.testTerminalDivergedFrac).toBe(0.25);  // cap-and-count
    expect(best!.metrics.testTerminalSigmaClim).toBe(0.8);      // normalization
    expect(best!.metrics.testTerminalDynamicsPenalty).toBe(1.0);
    expect(best!.metrics.testRmse).toBe(0.5);                   // baked-horizon testRmse unchanged (additive)
    kb.close();
  });
});

describe("runDiscovery", () => {
  it("runs every dataset in order on one shared budget, with one agent (no round-robin)", async () => {
    const kb = new KB(":memory:");
    const run = RunSpec.parse({
      id: "smoke", datasets: [{ id: "d1" }, { id: "d2" }],
      agent: "alpha",
      iterations: 3,
    });
    const result = await runDiscovery(deps(kb), run);

    // The per-dataset budget is spent on EVERY dataset — there is no prior/probe asymmetry left.
    expect(result.iterations).toHaveLength(6);
    expect(result.admitted + result.rejected).toBe(6);
    // …and in the declared order, so the list is a schedule, not a set.
    expect(result.iterations.map((l) => l.datasetId)).toEqual(["d1", "d1", "d1", "d2", "d2", "d2"]);
    // one agent per run: every iteration uses it, no round-robin.
    expect(new Set(result.iterations.map((l) => l.agent))).toEqual(new Set(["alpha"]));
    expect(kb.bestSimulation("d1")).not.toBeNull();
    expect(kb.bestSimulation("d2")).not.toBeNull();
  });

  it("a solved dataset stops early and its saved iterations do NOT roll over", async () => {
    const kb = new KB(":memory:");
    const solvedEval: EvalClient = {
      async evaluate() {
        return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse: 1e-6 });
      },
    };
    const run = RunSpec.parse({
      id: "stop-solved", datasets: [{ id: "p" }, { id: "q" }], agent: "a",
      iterations: 5, solvedRmse: 1e-3,
    });
    const result = await runDiscovery({ kb, evalClient: solvedEval, method: new StubAnalysis() }, run);
    // each dataset solves on its first iteration and stops (1 of 5)...
    expect(result.iterations.filter((l) => l.datasetId === "p")).toHaveLength(1);
    // ...and the saved iterations do NOT roll over onto the next dataset, which is capped the same.
    expect(result.iterations.filter((l) => l.datasetId === "q")).toHaveLength(1);
    kb.close();
  });
});

describe("the dataset's interface contract reaches the modification call", () => {
  const capture = () => {
    let seen: Parameters<AnalysisMethod["run"]>[0] | undefined;
    const method: AnalysisMethod = {
      name: "capture-contract-context",
      async run(ctx) {
        seen = ctx;
        return {
          candidate: { runCode: "def rollout(d,s,dt,n): return d", language: "python", tags: [] },
          comparedSimulationIds: [], findings: "", parents: [],
        };
      },
    };
    return { method, seen: () => seen };
  };

  it("threads the KB dataset's promptContract into the context", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "wake_ds", description: "a wake", promptContract: "## Axis contract\naxis 0 is H" });
    const c = capture();
    await runIteration({ kb, evalClient: new StubEvalClient(), method: c.method }, {
      datasetId: "wake_ds", agent: "a", iteration: 0,
    });
    expect(c.seen()?.promptContract).toBe("## Axis contract\naxis 0 is H");
    kb.close();
  });

  it("leaves it out for a dataset without one", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "plain_ds", description: "plain" });
    const c = capture();
    await runIteration({ kb, evalClient: new StubEvalClient(), method: c.method }, {
      datasetId: "plain_ds", agent: "a", iteration: 0,
    });
    expect(c.seen()?.promptContract).toBeUndefined();
    kb.close();
  });
});

describe("context signals thread through runIteration", () => {
  // A capturing method records the AnalysisContext it was handed (to inspect its signals) and
  // writes a fixed churning-family candidate.
  const capturingWriter = (): AnalysisMethod & { lastCtx?: any } => {
    const m: AnalysisMethod & { lastCtx?: any } = {
      name: "writer",
      async run(ctx) {
        m.lastCtx = ctx;
        return {
          candidate: { runCode: "def rollout(d,s,dt,n):\n    a = 0.9\n    return d", language: "python", tags: [], notes: "" },
          comparedSimulationIds: [], findings: "", parents: [], 
        };
      },
    };
    return m;
  };

  // Eval client that records the objective it was asked for.
  const captureObjective = (): EvalClient & { objectives: string[] } => {
    const c: EvalClient & { objectives: string[] } = {
      objectives: [],
      async evaluate(req) {
        c.objectives.push(req.objective);
        return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse: 0.2,
          valDynamicsPenalty: 0.9, valSpectralPenalty: 0.4, rolloutHorizon: 4, message: "cap" });
      },
    };
    return c;
  };

  const base = { agent: "a",
    datasetId: "d", iteration: 1 };

  it("a candidate evaluation asks for the problem's objective (the hook's when it defines one)", async () => {
    const kb = new KB(":memory:"); kb.addDataset({ id: "d" });
    const cap = captureObjective();
    await runIteration({ kb, evalClient: cap, method: capturingWriter() }, { ...base });
    expect(cap.objectives.length).toBeGreaterThan(0);
    expect(cap.objectives.every((o) => o === "application")).toBe(true);
  });

  it("surfaces a dataset's stored analyses to the next iteration", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "open_ds", description: "named identity" });
    await runIteration({ kb, evalClient: captureObjective(), method: capturingWriter() },
      { ...base, datasetId: "open_ds" });
    const next = capturingWriter();
    await runIteration({ kb, evalClient: captureObjective(), method: next },
      { ...base, datasetId: "open_ds", iteration: 2 });
    expect(JSON.stringify(next.lastCtx.analyses)).toContain("open_ds");
  });

});

// ── the end-of-run test pass must score the sim the run DECLARED best ────────────────────────────
// bundle.ts + the loop rank on kb.bestSimulation = argmin(objectiveScore ?? valRmse). An
// argmin(valRmse) in scoreHeldOutTest would diverge from it whenever objectiveScore is not the
// validation RMSE (a hook's `objective`), and the run would test-score a program it never selected.
//
// The fixture is rigged so BOTH wrong selectors point at the WRONG sim: `lowVal` has the lower valRmse
// AND the earlier createdAt (so a first-wins reduce over valRmse also picks it). Only a selector that
// actually reads objectiveScore lands on `lowObj`. testRmse = 0.777, a value no default can produce.
describe("scoreHeldOutTest selector", () => {
  function kbWithDivergentArgmins() {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "wave" });
    // objectiveScore argmin = lowObj (0.03); valRmse argmin = lowVal (0.01). They disagree.
    kb.addSimulation({ id: "lowVal", datasetId: "d1", runCode: "# A", createdAt: "2026-01-01T00:00:00.000Z",
      metrics: { valRmse: 0.01, objectiveScore: 0.05 } });
    kb.addSimulation({ id: "lowObj", datasetId: "d1", runCode: "# B", createdAt: "2026-01-02T00:00:00.000Z",
      metrics: { valRmse: 0.02, objectiveScore: 0.03 } });
    return kb;
  }

  const testingClient = (scored: string[]): EvalClient => ({
    async evaluate(req) {
      scored.push(req.simulationId);
      return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, testRmse: 0.777, rolloutHorizon: 16 });
    },
  });

  it("scores the objectiveScore winner, not the valRmse argmin, when they diverge", async () => {
    const kb = kbWithDivergentArgmins();
    const scored: string[] = [];
    await scoreHeldOutTest(kb, testingClient(scored), "d1");

    expect(scored).toEqual(["lowObj"]);                              // exactly one, and the declared best
    expect(kb.getSimulation("lowObj")!.metrics.testRmse).toBe(0.777);
    expect(kb.getSimulation("lowVal")!.metrics.testRmse).toBeUndefined(); // the non-selected sim stays unscored
  });

  it("agrees with kb.bestSimulation — one selector, not two", async () => {
    const kb = kbWithDivergentArgmins();
    const scored: string[] = [];
    await scoreHeldOutTest(kb, testingClient(scored), "d1");
    expect(scored[0]).toBe(kb.bestSimulation("d1")!.id);
  });

  it("without objectiveScore it still falls back to the valRmse argmin (byte-identical)", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "wave" });
    kb.addSimulation({ id: "hi", datasetId: "d1", runCode: "# A", createdAt: "2026-01-01T00:00:00.000Z", metrics: { valRmse: 0.02 } });
    kb.addSimulation({ id: "lo", datasetId: "d1", runCode: "# B", createdAt: "2026-01-02T00:00:00.000Z", metrics: { valRmse: 0.01 } });
    const scored: string[] = [];
    await scoreHeldOutTest(kb, testingClient(scored), "d1");
    expect(scored).toEqual(["lo"]);
  });

});

// `scoreHeldOutTest` with `splits:["test"], fit:true` does not fit: `fit()` only runs when `train` is
// requested (runner.py writes train_fit.npz only then; simulation_runner.py gates fit() on that file).
// `fit:true` alone is a SILENT NO-OP, and testRmse/testTerminalRmse would grade the candidate's
// UNFITTED FALLBACK.
//
// The request shape IS the seam: the no-op is invisible downstream, so pin it here.
describe("scoreHeldOutTest fit-at-admission", () => {
  const FIT_CODE = "def fit(train):\n    pass\ndef rollout(w, s, dt, n):\n    return w";
  const NO_FIT_CODE = "def rollout(w, s, dt, n):\n    return w";

  function kbWith(runCode: string, admissionHorizon?: number) {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "wave" });
    kb.addSimulation({
      id: "s1", datasetId: "d1", runCode, createdAt: "2026-01-01T00:00:00.000Z",
      metrics: { valRmse: 0.01, ...(admissionHorizon ? { admissionHorizon } : {}) },
    });
    return kb;
  }
  const recording = (reqs: any[]): EvalClient => ({
    async evaluate(req) {
      reqs.push(req);
      return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, testRmse: 0.5, rolloutHorizon: 16 });
    },
  });

  it("requests the train split so fit() actually runs, when the candidate defines fit()", async () => {
    const reqs: any[] = [];
    await scoreHeldOutTest(kbWith(FIT_CODE, 16), recording(reqs), "d1");
    expect(reqs.length).toBeGreaterThan(0);
    expect(reqs[0].splits).toContain("train");   // not ["test"] alone
    expect(reqs[0].splits).toContain("test");
  });

  it("pins the fit at the ADMISSION depth, not the roll depth", async () => {
    // A fit() that reads data_out re-sizes itself from its supervision, so fitting at T reports a
    // DIFFERENT PROGRAM than the run admitted (the fit-horizon freeze artifact).
    const reqs: any[] = [];
    await scoreHeldOutTest(kbWith(FIT_CODE, 16), recording(reqs), "d1", 256);
    const terminal = reqs.find((r) => r.rolloutHorizon === 256);
    expect(terminal, "a terminal pass must be issued").toBeTruthy();
    expect(terminal.fitHorizon).toBe(16);
    expect(terminal.splits).toContain("train");
  });

  it("never asks for train when the candidate defines no fit() — train would be dead weight", async () => {
    const reqs: any[] = [];
    await scoreHeldOutTest(kbWith(NO_FIT_CODE, 16), recording(reqs), "d1");
    expect(reqs[0].splits).toEqual(["test"]);
    expect(reqs[0].fitHorizon).toBeUndefined();
  });

  it("omits fitHorizon when the admission depth exceeds the roll depth (a runner hard error)", async () => {
    const reqs: any[] = [];
    await scoreHeldOutTest(kbWith(FIT_CODE, 512), recording(reqs), "d1", 256);
    const terminal = reqs.find((r) => r.rolloutHorizon === 256);
    expect(terminal.fitHorizon).toBeUndefined();  // 512 > 256 -> would be `fitHorizon > rolloutHorizon`
    // ...and it must not request train either: omitting fitHorizon while sending train fits at 256.
    expect(terminal.splits).not.toContain("train");
  });

  it("marks a terminal pass shallower than the admission depth as unfitted", async () => {
    // A terminal horizon clamped to 16 under an admission depth of 24 scores the unfitted program;
    // the held-out pass at the default depth still fits.
    const reqs: any[] = [];
    const terminalStub: EvalClient = { async evaluate(req) {
      reqs.push(req);
      return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, testRmse: 0.5, testTerminalRmse: 0.7, rolloutHorizon: 16 });
    } };
    const kb = kbWith(FIT_CODE, 24);
    await scoreHeldOutTest(kb, terminalStub, "d1", 16);
    expect(reqs.find((r) => r.rolloutHorizon === undefined).fitHorizon).toBe(24);
    expect(reqs.find((r) => r.rolloutHorizon === 16).splits).not.toContain("train");
    expect(kb.getSimulation("s1")!.metrics).toMatchObject({ terminalHorizon: 16, testTerminalRmse: 0.7, terminalFitSkipped: 1 });
    const fitted = kbWith(FIT_CODE, 16);
    await scoreHeldOutTest(fitted, terminalStub, "d1", 16);
    expect(fitted.getSimulation("s1")!.metrics.terminalFitSkipped).toBeUndefined();
  });

  // When `admissionHorizon` is absent (true for nodes recorded before the admission horizon
  // existed), omitting `fitHorizon` does NOT mean
  // "unpinned" — it means fit() runs at the ROLL depth, i.e. 256 on the terminal pass. That is the
  // fit-horizon freeze artifact this whole fix exists to prevent, arriving silently with plausible
  // numbers. Never fall through to fit-at-roll-depth: SKIP the fit and say so.
  it("never fits at the roll depth when admissionHorizon is missing — skips and flags instead", async () => {
    const reqs: any[] = [];
    const kb = kbWith(FIT_CODE);   // definesFit, NO admissionHorizon
    await scoreHeldOutTest(kb, recording(reqs), "d1", 256);
    for (const r of reqs) {
      expect(r.splits, "train must NOT be requested — fit() would run at the roll depth").not.toContain("train");
      expect(r.fitHorizon).toBeUndefined();
    }
    expect(kb.getSimulation("s1")!.metrics.terminalFitSkipped).toBe(1);
  });

  it("still fits (unpinned is impossible) when admissionHorizon IS present", async () => {
    const reqs: any[] = [];
    await scoreHeldOutTest(kbWith(FIT_CODE, 16), recording(reqs), "d1");
    expect(reqs[0].splits).toContain("train");
    expect(reqs[0].fitHorizon).toBe(16);
  });

  it("records explicit held-out test statuses: scored_fitted, scored_unfitted (normal vs fallback), not_run, and failed", async () => {
    // 1. scored_fitted when fit() actually executed
    const kbFitted = kbWith(FIT_CODE, 16);
    const fittedEval: EvalClient = {
      async evaluate() {
        return EvalResponse.parse({
          ran: true, shapeOk: true, finite: true, testRmse: 0.25, rolloutHorizon: 16,
          fitDefined: true, fitStaged: true, fitExecuted: true,
        });
      },
    };
    await scoreHeldOutTest(kbFitted, fittedEval, "d1");
    expect(readRecordedHeldOutTest(kbFitted.getSimulation("s1"))).toEqual({
      status: "scored_fitted", testRmse: 0.25, fitFallback: false, reason: null,
    });

    // 2. scored_unfitted (normal) when candidate defines no fit()
    const kbNoFit = kbWith(NO_FIT_CODE, 16);
    const noFitEval: EvalClient = {
      async evaluate() {
        return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, testRmse: 0.35, rolloutHorizon: 16 });
      },
    };
    await scoreHeldOutTest(kbNoFit, noFitEval, "d1");
    expect(readRecordedHeldOutTest(kbNoFit.getSimulation("s1"))).toEqual({
      status: "scored_unfitted", testRmse: 0.35, fitFallback: false, reason: "candidate defines no fit()",
    });

    // 3. scored_unfitted (fallback) when admissionHorizon is missing
    const kbFallback = kbWith(FIT_CODE);
    await scoreHeldOutTest(kbFallback, noFitEval, "d1");
    expect(readRecordedHeldOutTest(kbFallback.getSimulation("s1"))).toMatchObject({
      status: "scored_unfitted", testRmse: 0.35, fitFallback: true,
    });

    // 4. scored_unfitted (fallback) when fit() was defined but did not execute
    const kbContract = kbWith(FIT_CODE, 16);
    const contractEval: EvalClient = {
      async evaluate() {
        return EvalResponse.parse({
          ran: true, shapeOk: true, finite: true, testRmse: 0.45, rolloutHorizon: 16,
          fitDefined: true, fitStaged: false, fitExecuted: false,
          fitContractViolation: "fit() defined but train_fit.npz not staged",
        });
      },
    };
    await scoreHeldOutTest(kbContract, contractEval, "d1");
    expect(readRecordedHeldOutTest(kbContract.getSimulation("s1"))).toEqual({
      status: "scored_unfitted", testRmse: 0.45, fitFallback: true,
      reason: "fit() defined but train_fit.npz not staged",
    });

    // 5. not_run when dataset has no test split
    const kbNoTest = kbWith(NO_FIT_CODE, 16);
    const noTestEval: EvalClient = {
      async evaluate() {
        return EvalResponse.parse({ ran: false, shapeOk: false, finite: false, message: "dataset has no test split" });
      },
    };
    await scoreHeldOutTest(kbNoTest, noTestEval, "d1");
    expect(readRecordedHeldOutTest(kbNoTest.getSimulation("s1"))).toEqual({
      status: "not_run", testRmse: null, fitFallback: false, reason: "dataset has no test split",
    });

    // 6. failed when evaluator returns no testRmse with error
    const kbFailMsg = kbWith(NO_FIT_CODE, 16);
    const failEval: EvalClient = {
      async evaluate() {
        return EvalResponse.parse({ ran: false, shapeOk: false, finite: false, message: "test rollout timed out" });
      },
    };
    await scoreHeldOutTest(kbFailMsg, failEval, "d1");
    expect(readRecordedHeldOutTest(kbFailMsg.getSimulation("s1"))).toEqual({
      status: "failed", testRmse: null, fitFallback: false, reason: "test rollout timed out",
    });

    // 7. failed when evaluator throws (never silently swallowed)
    const kbThrow = kbWith(NO_FIT_CODE, 16);
    const throwEval: EvalClient = {
      async evaluate() { throw new Error("evaluator subprocess exited 137"); },
    };
    await scoreHeldOutTest(kbThrow, throwEval, "d1");
    expect(readHeldOutTest(kbThrow.getSimulation("s1"))).toEqual({
      status: "failed", testRmse: null, fitFallback: false, reason: "evaluator subprocess exited 137",
    });
  });
});

// The confirm-seeds re-eval must request `train` beside `val` when it fits. `fit()` runs only when
// `train` is among the requested splits (runner.py writes train_fit.npz only then;
// simulation_runner.py gates on the file), so with `splits:["val"]` the multi-seed re-validation
// would grade the UNFITTED fallback: `confirmations` (⇒ the `confirmed` flag) and
// `seedValMean`/`seedValStd` (the confidence bound) would describe a different program than the one
// admitted. `rescoreAtWindow` uses the same rule (`definesFit ? ["val","train"]`).
describe("confirm-seeds must actually fit", () => {
  const FIT_CODE = "def fit(train):\n    pass\ndef rollout(w, s, dt, n):\n    return w";
  const NO_FIT_CODE = "def rollout(w, s, dt, n):\n    return w";

  /** Emits a FIXED candidate. `StubAnalysis` synthesises its own runCode, so it can never carry a
   *  `def fit(` and could not reach the branch under test — the fixture must supply the source. */
  const fixedCandidate = (runCode: string): AnalysisMethod => ({
    name: "fixed",
    async run() {
      return {
        candidate: { runCode, language: "python", tags: ["agent"], notes: "fixture" },
        comparedSimulationIds: [], findings: "fixture", parents: [], 
      };
    },
  });

  /** Records every request; the candidate's source is whatever StubAnalysis emits. */
  function recorder(reqs: any[]): EvalClient {
    return {
      async evaluate(req) {
        reqs.push(req);
        return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse: 0.01, rolloutHorizon: 4 });
      },
    };
  }
  const confirmReqs = (reqs: any[]) => reqs.filter((r) => typeof r.seed === "number");

  it("requests the train split on every confirm seed when the candidate defines fit()", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "wave" });
    const reqs: any[] = [];
    await runIteration({ kb, evalClient: recorder(reqs), method: fixedCandidate(FIT_CODE) }, {
      datasetId: "d1", agent: "a",
      iteration: 0, confirmSeeds: 2,
    });
    const confirms = confirmReqs(reqs);
    expect(confirms.length).toBe(2);
    for (const r of confirms) {
      expect(r.splits, "fit() cannot run without the train split").toContain("train");
      expect(r.splits).toContain("val");
    }
  });

  it("keeps `val` in the confirm splits so the selection split stays val", async () => {
    // Split precedence is val > test > first, and the `val*Penalty` facets + `rollout_horizon`
    // are computed on the SELECTION split. `["val","train"]` keeps sel=val, which is what the confirm
    // path scores. (The neighbouring scoreHeldOutTest path needs `val` ABSENT, for the opposite reason.)
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "wave" });
    const reqs: any[] = [];
    await runIteration({ kb, evalClient: recorder(reqs), method: fixedCandidate(FIT_CODE) }, {
      datasetId: "d1", agent: "a",
      iteration: 0, confirmSeeds: 1,
    });
    expect(confirmReqs(reqs)[0].splits[0]).toBe("val");
  });

  it("does NOT request train when the candidate defines no fit() — train would be dead weight", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "wave" });
    const reqs: any[] = [];
    await runIteration({ kb, evalClient: recorder(reqs), method: fixedCandidate(NO_FIT_CODE) }, {
      datasetId: "d1", agent: "a",
      iteration: 0, confirmSeeds: 2,
    });
    for (const r of confirmReqs(reqs)) expect(r.splits).toEqual(["val"]);
  });

});

// The rule lives in ONE place (`reEvalSplits`), because four call sites need it. Pin it directly;
// the call-site tests above pin that they USE it.
describe("reEvalSplits: the one place the fit-needs-train rule lives", () => {
  const FIT = "def fit(train):\n    pass\ndef rollout(w,s,dt,n):\n    return w";
  const NO_FIT = "def rollout(w,s,dt,n):\n    return w";

  it("asks for train only when the candidate defines fit()", () => {
    expect(reEvalSplits(FIT)).toEqual(["val", "train"]);
    expect(reEvalSplits(NO_FIT)).toEqual(["val"]);
  });

  const JULIA_FIT = "function fit(train)\n    return \"\"\nend\nfunction rollout(w,s,dt,n)\n    return w\nend";
  const JULIA_NO_FIT = "function rollout(w,s,dt,n)\n    return w\nend";

  it("asks for train for a JULIA fit hook exactly as it does for a python one", () => {
    expect(reEvalSplits(JULIA_FIT)).toEqual(["val", "train"]);
    expect(reEvalSplits(JULIA_NO_FIT)).toEqual(["val"]);
  });

  it("always puts `val` FIRST and always includes it", () => {
    // Selection is val > test > first; rollout_horizon and the val*Penalty facets are computed on the
    // selection split, which is the split these re-eval paths score.
    for (const code of [FIT, NO_FIT]) expect(reEvalSplits(code)[0]).toBe("val");
  });

  it("never requests test or ood — a re-eval scores the selection split, nothing else", () => {
    for (const code of [FIT, NO_FIT]) {
      expect(reEvalSplits(code)).not.toContain("test");
      expect(reEvalSplits(code)).not.toContain("ood");
    }
  });
});

// Make the silent skip IMPOSSIBLE. Without these fields the only witness that `fit()` ran is the
// incidental non-null `eval.trainRmse`, so a run whose every fit hook was starved by a
// language-blind detector would be indistinguishable on disk from one where all of them executed.
describe("fit lifecycle telemetry: fitRequested / fitDefined / fitStaged / fitExecuted", () => {
  const PY_FIT = "def fit(train):\n    return 'k'\ndef rollout(w, s, dt, n):\n    return w";
  const JL_FIT = "function fit(train)\n    return \"k\"\nend\nfunction rollout(w, s, dt, n)\n    return w\nend";
  const NO_FIT = "def rollout(w, s, dt, n):\n    return w";

  const fixedCandidate = (runCode: string, language: "python" | "julia" = "python"): AnalysisMethod => ({
    name: "fixed",
    async run() {
      return {
        candidate: { runCode, language, tags: ["agent"], notes: "fixture" },
        comparedSimulationIds: [], findings: "fixture", parents: [], 
      };
    },
  });

  /** Echoes the child's fit lifecycle back: staged iff `train` was requested, executed iff staged. */
  const echoingClient: EvalClient = {
    async evaluate(req) {
      const staged = req.splits.includes("train") && req.fit === true;
      return EvalResponse.parse({
        ran: true, shapeOk: true, finite: true, valRmse: 0.01, rolloutHorizon: 4,
        fitRequested: req.fit === true,
        fitDefined: /\b(?:def|function)\s+fit\s*\(/.test(req.runCode),
        fitStaged: staged, fitExecuted: staged,
      });
    },
  };

  /** Same, plus the fit EFFECT the child now reports (see py/autosim_eval/fit_witness.py). */
  const witnessingClient = (over: Record<string, unknown>): EvalClient => ({
    async evaluate(req) {
      const base = await echoingClient.evaluate(req);
      return EvalResponse.parse({ ...base, ...over });
    },
  });

  async function traceFor(runCode: string, opts: {
    language?: "python" | "julia"; client?: EvalClient;
  } = {}) {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "wave" });
    const traces: TraceEvent[] = [];
    await runIteration(
      { kb, evalClient: opts.client ?? echoingClient, method: fixedCandidate(runCode, opts.language ?? "python") },
      {
        datasetId: "d1", agent: "a",
        iteration: 0, emitTrace: (e) => traces.push(e),
      },
    );
    return traces[0]!.eval;
  }

  it("records the full lifecycle for a python fit that ran", async () => {
    const ev = await traceFor(PY_FIT);
    expect(ev.fitRequested).toBe(true);
    expect(ev.fitDefined).toBe(true);
    expect(ev.fitStaged).toBe(true);
    expect(ev.fitExecuted).toBe(true);
  });

  it("records the SAME lifecycle for a julia fit", async () => {
    const ev = await traceFor(JL_FIT, { language: "julia" });
    expect(ev.fitDefined).toBe(true);
    expect(ev.fitStaged, "a julia hook must get its train split staged too").toBe(true);
    expect(ev.fitExecuted).toBe(true);
  });

  it("distinguishes a candidate with no hook from one whose hook never ran", async () => {
    const none = await traceFor(NO_FIT);
    expect(none.fitDefined).toBe(false);
    expect(none.fitExecuted).toBe(false);
  });

  // THE FIT EFFECT. Everything above answers "did the hook run"; a hook that ran and changed nothing
  // the rollout reads is otherwise indistinguishable from one that recalibrated every constant.
  it("carries the fit EFFECT — the hook's report, and whether it moved any state", async () => {
    const ev = await traceFor(PY_FIT, {
      client: witnessingClient({
        fitReturn: "coefficients fixed by generator provenance",
        fitMutatedState: false,
        fitStateDigestBefore: "abc123", fitStateDigestAfter: "abc123",
      }),
    });
    expect(ev.fitExecuted, "the lifecycle still says the callable ran...").toBe(true);
    expect(ev.fitMutatedState, "...and the effect says it changed nothing").toBe(false);
    // The candidate's own account of what it fitted, on the eval record as well as in the KB.
    expect(ev.fitReturn).toContain("generator provenance");
    expect(ev.fitStateDigestBefore).toBe(ev.fitStateDigestAfter);
  });

  it("keeps 'not established' distinct from 'inert' on the trace", async () => {
    // The asymmetry that governs the whole feature: a false "inert" would license re-executing this
    // candidate without its fit and reporting a differently-calibrated program under the run's
    // label. `null` must survive the trip to the record as `null`.
    const ev = await traceFor(PY_FIT, { client: witnessingClient({ fitMutatedState: null }) });
    expect(ev.fitExecuted).toBe(true);
    expect(ev.fitMutatedState).toBeNull();
  });
});

// THE CALIBRATION-COUNT WITNESS, pinned structurally.
//
// Under fit=on, `calibrations == fit definitions` holds exactly. That equality is what makes the
// calibration count a clean execution witness.
//
// The equality is NOT free. `definesFit` decides whether the train split is requested; `extractFit`
// decides whether a calibration is harvested. They are separate functions in separate modules, and
// each must handle both languages (the `def` spelling, the Julia spellings, indentation-delimited
// and `end`-delimited bodies). If they disagree, the count that depends on the equality is wrong:
//   detect-but-not-harvest → train staged, fit runs, no calibration recorded (undercounts fitting)
//   harvest-but-not-detect → calibration recorded for a hook that was never staged or called.
// Pin the coupling directly so neither can drift from the other again.
describe("definesFit and extractFit must agree — the calibration-count witness", () => {
  // THE SHARED CORPUS. The same file drives `py/autosim_eval/tests/test_fit_detection_parity.py`, so the
  // THREE detector sites — this one, `extractFit` and `defines_fit`, in two languages — are pinned
  // against one source of truth instead of three independently-drifting regexes.
  it("agrees with the corpus the python data plane is pinned to", () => {
    const corpus = JSON.parse(
      readFileSync(new URL("../../fixtures/fit-detection-cases.json", import.meta.url), "utf8"),
    ) as { cases: Array<{ name: string; language: string; definesFit: boolean; code: string }> };
    expect(corpus.cases.length).toBeGreaterThanOrEqual(8);
    const langs = new Set(corpus.cases.map((c) => c.language));
    expect(langs.has("python") && langs.has("julia")).toBe(true);
    for (const c of corpus.cases) {
      expect(definesFit(c.code), `${c.name}: TS detector disagrees with the shared corpus`)
        .toBe(c.definesFit);
      // The harvester must agree too, or calibrations stop tracking definitions and the
      // witness (`calibrations == fit definitions`) silently stops holding.
      expect(extractFit(c.code) !== null, `${c.name}: harvester disagrees with the detector`)
        .toBe(c.definesFit);
    }
  });

  const DEFINES = [
    "def fit(train):\n    return 'k'\ndef rollout(w,s,dt,n):\n    return w",
    "function fit(train)\n    return \"k\"\nend\nfunction rollout(w,s,dt,n)\n    return w\nend",
    "function  fit ( train )\n    return \"k\"\nend",
    "fit(train) = begin\n    global K = 1.0\n    \"k\"\nend",
    "fit(train)::String = \"noop\"",
  ];
  const DEFINES_NOT = [
    "def rollout(d,s,dt,n):\n    return d",
    "function rollout(w,s,dt,n)\n    p = fit(w)\n    return w\nend",
    "bestfit(x) = x",
    "function rollout(w,s,dt,n)\n    return curvefit(w)\nend",
  ];

  it("every source the detector accepts is one the harvester can extract", () => {
    for (const code of DEFINES) {
      expect(definesFit(code), `detector missed: ${code.split("\n")[0]}`).toBe(true);
      expect(extractFit(code), `harvester missed: ${code.split("\n")[0]}`).not.toBeNull();
    }
  });

  it("neither fires on a source that merely CALLS fit or names something fit-ish", () => {
    for (const code of DEFINES_NOT) {
      expect(definesFit(code), `detector false-positive: ${code.split("\n")[0]}`).toBe(false);
      expect(extractFit(code), `harvester false-positive: ${code.split("\n")[0]}`).toBeNull();
    }
  });

  it("the harvested julia block stops at its own `end` — never swallowing rollout", () => {
    // If it over-ran, the calibration would carry the whole program and the KB's "reusable fitting
    // code" entity would silently become "the entire candidate".
    for (const code of DEFINES.filter((c) => c.includes("function rollout") || c.includes("def rollout"))) {
      expect(extractFit(code)).not.toContain("rollout");
    }
  });
});

// A language dimension in the loop's OWN suite. Three predicates over candidate TEXT must handle
// both languages: `extractRollout` (code fences), `hasRecipe` (solver vocabulary, which drives
// guard C1), and `definesFit` (the fit definition).
//
// One parameterised fixture pair covers all three. The pairs below are the SAME PROGRAM written in
// each language, so any assertion that holds for one and not the other is a language leak by
// construction — you cannot write this block and still ship a python-only predicate.
describe.each(["python", "julia"] as const)("candidate-text predicates under %s", (language) => {
  const jl = language === "julia";
  // A solver-wrapping candidate with a fit hook, emitted inside a MISTAGGED fence — the exact shape
  // a julia agent produced after being shown three ```python-fenced context blocks.
  const agentOutput = [
    "Here is the simulation.",
    "",
    "```python",                                   // wrong tag in BOTH languages when jl; the point
    ...(jl
      ? [
          "using WaterLily",
          "function fit(train)",
          "    return \"nu calibrated\"",
          "end",
          "function rollout(w, s, dt, n)",
          "    sim = Simulation((64, 64), (1.0, 0.0), 64; ν = 0.001)",
          "    for _ in 1:n",
          "        sim_step!(sim)",
          "    end",
          "    return w",
          "end",
        ]
      : [
          "from scipy.integrate import solve_ivp",
          "def fit(train):",
          "    return 'nu calibrated'",
          "def rollout(w, s, dt, n):",
          "    return solve_ivp(f, (0, dt * n), w.ravel()).y",
        ]),
    "```",
  ].join("\n");
  const source = extractRollout(agentOutput, language)!;

  it("extracts a runnable program from a mistagged fence, with no fence marker in it", () => {
    expect(source).not.toBeNull();
    // A ``` reaching run_code.jl is parsed by julia as a backtick Cmd literal and the attempt dies
    // at compile, before `rollout` exists. In Python it is a SyntaxError. Neither is
    // recoverable, and neither is visible as anything but "the agent could not write runnable code".
    expect(source).not.toContain("```");
    expect(source).toContain(jl ? "function rollout" : "def rollout");
    expect(source.startsWith(jl ? "using" : "from")).toBe(true);
  });

  it("detects the fit hook, so the train split is staged", () => {
    expect(definesFit(source)).toBe(true);
    expect(reEvalSplits(source)).toContain("train");
  });

  it("reads the wrapped solver, so guard C1 reins it in instead of abandoning it", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "wave" });
    // A blown-up rollout. Guard C1: a real solver that diverges wants `tune` (smaller step,
    // implicit, clamp); only a hand-rolled scheme wants `rewrite`. With a python-only vocabulary
    // every julia candidate wrapping a real solver would take the `rewrite` branch.
    const blowingUp: EvalClient = {
      async evaluate() {
        return EvalResponse.parse({ ran: true, shapeOk: true, finite: false, rolloutHorizon: 4 });
      },
    };
    const method: AnalysisMethod = {
      name: "fixed",
      async run() {
        return {
          candidate: { runCode: source, language, tags: ["agent"], notes: "fixture" },
          comparedSimulationIds: [], findings: "fixture", parents: [], 
        };
      },
    };
    try {
      await runIteration({ kb, evalClient: blowingUp, method }, {
        datasetId: "d1", agent: "a",
        iteration: 0,
      });
      const analysis = kb.listAnalyses({ datasetId: "d1" }).at(-1)!;
      expect(analysis.failureMode).toBe("blowup");
      expect(analysis.recommendedOperator, "guard C1 must not abandon a real solver").toBe("tune");
    } finally {
      kb.close();
    }
  });
});

describe("selection call gating on admitted models", () => {
  it("skips Call 1 while zero simulations are admitted and runs it once a simulation enters the KB", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1", description: "wave dynamics" });
    let candidateEvalCalls = 0;
    const evalClient: EvalClient = {
      async evaluate(req) {
        if (req.simulationId.startsWith("__control_")) {
          return EvalResponse.parse({
            ran: true, shapeOk: true, finite: true, valRmse: 0.5, rolloutHorizon: 4,
          });
        }
        candidateEvalCalls += 1;
        // Iteration 0 fails execution (0 simulations admitted); iterations 1 and 2 admit.
        if (candidateEvalCalls === 1) {
          return EvalResponse.parse({
            ran: false, shapeOk: false, finite: false, valRmse: null, message: "failed on iter 0",
          });
        }
        return EvalResponse.parse({
          ran: true, shapeOk: true, finite: true, valRmse: 0.05 / candidateEvalCalls, rolloutHorizon: 4,
        });
      },
    };
    const selectedOnIterations: number[] = [];
    const selector = {
      name: "spy-selector",
      async select(input: { iteration: number; tree: { id: string }[] }) {
        selectedOnIterations.push(input.iteration);
        return {
          parentId: input.tree.at(-1)?.id ?? null,
          description: null,
          selection: "build on latest",
          call: { prompt: "p", provenance: {}, tokens: null, durationMs: 1, failure: null },
        };
      },
    };
    try {
      await runDiscovery(
        { kb, evalClient, method: new StubAnalysis(), selector },
        RunSpec.parse({ id: "empty-kb-select", datasets: [{ id: "d1" }], agent: "a", iterations: 3 }),
      );
      // Iteration 0 skipped (first iteration), iteration 1 skipped (0 admitted in KB),
      // iteration 2 ran Call 1 because iteration 1 admitted d1-v1.
      expect(selectedOnIterations).toEqual([2]);
      expect(kb.listSimulations({ datasetId: "d1" })).toHaveLength(2);
    } finally {
      kb.close();
    }
  });
});
