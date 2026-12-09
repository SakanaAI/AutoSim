// The selection horizon at the LOOP level — what each eval request actually carries.
//
// The pure horizon maths live in src/selection/windowSchedule.test.ts. There is no expanding-window
// curriculum, so what is asserted here is: an unpinned run sends no `rolloutHorizon` at all, a pinned run
// sends the same one on every request, the trace records requested-vs-delivered, and confirm-seeds
// re-evaluates at the ADMISSION horizon rather than the baked one.

import { describe, it, expect, beforeEach } from "vitest";
import { KB } from "../kb/store.js";
import { StubAnalysis } from "../analysis/stub.js";
import { runDiscovery, type LoopDeps } from "./discovery.js";
import type { EvalClient } from "../eval/client.js";
import { EvalResponse, type EvalRequest } from "../protocol/evalProtocol.js";
import { RunSpec } from "../protocol/runspec.js";

/** Echoes the REQUESTED rolloutHorizon back as the achieved one (a well-behaved access code), and
 *  falls back to `baked` when none is requested — exactly what the seed-baked horizon does. */
class RecordingEval implements EvalClient {
  requests: EvalRequest[] = [];
  constructor(private readonly baked = 16) {}
  async evaluate(req: EvalRequest): Promise<EvalResponse> {
    this.requests.push(req);
    const achieved = req.rolloutHorizon ?? this.baked;
    // Longer horizons score worse — so a re-score at a bigger window visibly changes valRmse.
    const base = 0.1 + 0.001 * req.simulationId.length;
    return EvalResponse.parse({
      ran: true, shapeOk: true, finite: true,
      valRmse: Number((base * achieved).toFixed(6)),
      rolloutHorizon: achieved,
      message: "recording stub",
    });
  }
  /** Only the selection/re-score evals (the end-of-run test pass requests splits:["test"]). The
   *  in-band controls also request the val split, once per dataset, under fixed `__control_*__` sim
   *  ids — they are neither selection nor re-score, so exclude them from the curriculum count. */
  valRequests() {
    return this.requests.filter(
      // Candidate evals only: the controls and the confirmation re-evals (a fresh `seed`) are excluded.
      (r) => (r.splits ?? []).includes("val") && !r.simulationId.startsWith("__control_") && r.seed === undefined,
    );
  }
}

const deps = (kb: KB, ev: EvalClient): LoopDeps => ({ kb, evalClient: ev, method: new StubAnalysis() });

const spec = (over: Record<string, unknown>) =>
  RunSpec.parse({
    id: "r1", agent: "a", datasets: [{ id: "d1" }],
    iterations: 7, ...over,
  });


describe("the default (fixed) schedule stays byte-identical", () => {
  let kb: KB;
  beforeEach(() => { kb = new KB(":memory:"); kb.addDataset({ id: "d1", description: "waves" }); });

  it("NEVER sends rolloutHorizon, so the seed-baked horizon (and RP_HORIZON_OVERRIDE) apply", async () => {
    const ev = new RecordingEval(16);
    await runDiscovery(deps(kb, ev), spec({}));
    expect(ev.valRequests().length).toBe(7);
    for (const r of ev.valRequests()) expect(r.rolloutHorizon).toBeUndefined();
  });

  it("never re-scores incumbents (no advance ⇒ no extra evals)", async () => {
    const ev = new RecordingEval(16);
    await runDiscovery(deps(kb, ev), spec({}));
    expect(ev.valRequests().length).toBe(7); // exactly one per iteration, zero re-scores
  });

  it("records admissionHorizon from the ACHIEVED horizon even when nothing was requested", async () => {
    const ev = new RecordingEval(16);
    const res = await runDiscovery(deps(kb, ev), spec({}));
    const sim = kb.getSimulation(res.iterations[0]!.simulationId)!;
    expect(sim.metrics.admissionHorizon).toBe(16); // the baked horizon, not a requested one
    expect(sim.metrics.valRmseAtH16).toBeCloseTo(sim.metrics.valRmse!, 6);
  });

  it("an explicit fixed pin IS sent on every request", async () => {
    const ev = new RecordingEval(16);
    await runDiscovery(deps(kb, ev), spec({ windowHorizon: 32 }));
    for (const r of ev.valRequests()) expect(r.rolloutHorizon).toBe(32);
  });
});

describe("trace records requested AND delivered horizon (onset-vs-window derivable per iteration)", () => {
  it("emits selectionHorizon (requested) alongside rolloutHorizon (delivered)", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1" });
    const ev = new RecordingEval();
    const events: { eval: { rolloutHorizon: number; selectionHorizon?: number } }[] = [];
    await runDiscovery(deps(kb, ev), spec({ windowHorizon: 8 }), {
      onTrace: (e) => events.push(e as unknown as (typeof events)[number]),
    });
    expect(events.length).toBe(7);
    // The pin is CONSTANT across the dataset's iterations — that is what retiring the curriculum
    // means, and recording it per iteration is what keeps a future divergence auditable.
    expect(events.map((e) => e.eval.selectionHorizon)).toEqual([8, 8, 8, 8, 8, 8, 8]);
    // delivered == requested here (a well-behaved access code); a divergence would be auditable.
    expect(events.map((e) => e.eval.rolloutHorizon)).toEqual([8, 8, 8, 8, 8, 8, 8]);
  });

  it("selectionHorizon is undefined under the default fixed/baked schedule", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1" });
    const ev = new RecordingEval(16);
    const events: { eval: { rolloutHorizon: number; selectionHorizon?: number } }[] = [];
    await runDiscovery(deps(kb, ev), spec({}), { onTrace: (e) => events.push(e as unknown as (typeof events)[number]) });
    for (const e of events) {
      expect(e.eval.selectionHorizon).toBeUndefined(); // nothing requested
      expect(e.eval.rolloutHorizon).toBe(16);          // baked, delivered
    }
  });
});

describe("terminal pass: clamped to maxHorizon, and NEVER silently absent", () => {
  /** Full-featured eval: returns testRmse (so the terminal pass is reached) and optionally a
   *  terminal metric. `terminalRmse: null` simulates an access-code failure at the long horizon. */
  class TerminalEval implements EvalClient {
    requests: EvalRequest[] = [];
    constructor(private readonly opts: { terminal: number | null; throwOnTerminal?: boolean } = { terminal: 0.5 }) {}
    async evaluate(req: EvalRequest): Promise<EvalResponse> {
      this.requests.push(req);
      if (req.rolloutHorizon !== undefined && this.opts.throwOnTerminal) throw new Error("well too short");
      return EvalResponse.parse({
        ran: true, shapeOk: true, finite: true, valRmse: 0.3, testRmse: 0.4,
        testTerminalRmse: req.rolloutHorizon !== undefined ? this.opts.terminal : null,
        rolloutHorizon: req.rolloutHorizon ?? 16, message: req.rolloutHorizon ? "terminal" : "ok",
      });
    }
    terminalRequests() { return this.requests.filter((r) => (r.splits ?? []).includes("test") && r.rolloutHorizon !== undefined); }
  }

  const runWith = async (ev: EvalClient, maxHorizon: number | null) => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1", maxHorizon });
    const res = await runDiscovery(deps(kb, ev), spec({ iterations: 1 }));
    return { kb, res };
  };

  it("steps the terminal roll DOWN the doubling ladder (256 -> 64 on a max-95 dataset)", async () => {
    // NOT 95: the raw ceiling leaves a 101-frame dataset with 9 windows against a 24-window draw, so the TEST
    // split is empty and the terminal eval returns nothing. 64 keeps the draw healthy (288 windows).
    const ev = new TerminalEval({ terminal: 0.5 });
    const { kb, res } = await runWith(ev, 95);
    expect(ev.terminalRequests().at(-1)!.rolloutHorizon).toBe(64);
    const sim = kb.getSimulation(res.iterations[0]!.simulationId)!;
    expect(sim.metrics.terminalHorizon).toBe(64); // recorded, so it can't be read as a @256 number
    expect(sim.metrics.terminalFailed).toBe(0);
    expect(sim.metrics.testTerminalRmse).toBe(0.5);
  });

  it("does NOT clamp when the dataset declares no ceiling", async () => {
    const ev = new TerminalEval({ terminal: 0.5 });
    await runWith(ev, null);
    expect(ev.terminalRequests().at(-1)!.rolloutHorizon).toBe(256);
  });

  it("persists terminalFailed=1 when the terminal eval returns no metric", async () => {
    const ev = new TerminalEval({ terminal: null }); // access code failed at the long horizon
    const { kb, res } = await runWith(ev, null);
    const sim = kb.getSimulation(res.iterations[0]!.simulationId)!;
    expect(sim.metrics.terminalFailed).toBe(1);
    expect(sim.metrics.testTerminalRmse).toBeUndefined();
    expect(sim.metrics.terminalHorizon).toBe(256); // the horizon it FAILED at
  });

  it("persists terminalFailed=1 when the terminal eval throws, and the run still completes", async () => {
    const ev = new TerminalEval({ terminal: 0.5, throwOnTerminal: true });
    const { kb, res } = await runWith(ev, null);
    expect(res.iterations).toHaveLength(1); // best-effort: the run did not abort
    const sim = kb.getSimulation(res.iterations[0]!.simulationId)!;
    expect(sim.metrics.terminalFailed).toBe(1);
    expect(sim.metrics.testTerminalRmse).toBeUndefined();
  });

  it("a val-only probe (no test split) is NOT a failure — no marker, no false alarm", async () => {
    // RecordingEval never returns testRmse, so scoreHeldOutTest skips this sim entirely. That is a
    // dataset without a test split, not a broken terminal pass; it must not set terminalFailed.
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1" });
    const res = await runDiscovery(deps(kb, new RecordingEval(16)),
      spec({ iterations: 1 }));
    const sim = kb.getSimulation(res.iterations[0]!.simulationId)!;
    expect(sim.metrics.terminalFailed).toBeUndefined();
    expect(sim.metrics.testTerminalRmse).toBeUndefined();
  });
});

describe("the vision render is fed the RUN's channel layout (agent.ts has no KB handle)", () => {
  it("discovery threads dataset.fieldNames onto AnalysisContext as visionFieldNames", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1", fieldNames: ["u", "v", "p", "mask"] });
    let seen: string[] | undefined;
    const base = new StubAnalysis();
    const method: LoopDeps["method"] = {
      async run(ctx) {
        seen = ctx.visionFieldNames;
        return base.run(ctx);
      },
    };
    await runDiscovery(
      { kb, evalClient: new RecordingEval(16), method },
      spec({ iterations: 1 }),
    );
    // Without this the vision error-map would be built on the dataset RULE DEFAULT, so a
    // fields-override run would show the agent a fabricated-layout picture.
    expect(seen).toEqual(["u", "v", "p", "mask"]);
  });
});

describe("confirm-seeds re-evaluates at the ADMISSION horizon, not the baked one", () => {
  it("each confirm eval carries the same rolloutHorizon as the candidate eval", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1" });
    const ev = new RecordingEval(16);
    await runDiscovery(deps(kb, ev), spec({ iterations: 4, windowHorizon: 4 }));
    const confirms = ev.requests.filter((r) => r.seed !== undefined);
    expect(confirms.length).toBe(4); // 4 iterations x 1 seed (CONFIRM_SEEDS)

    // Every confirm runs at the candidate's own admission horizon — the PIN, not the seed-baked 16.
    for (const r of confirms) expect(r.rolloutHorizon).toBe(4);
    // A confirm at the seed-baked 16 would measure `confirmations` and seedValMean/Std against a
    // different horizon than `admissionHorizon`.
    expect(confirms.some((r) => r.rolloutHorizon === 16)).toBe(false);
  });

  it("under the default fixed schedule the confirm eval omits rolloutHorizon (byte-identical)", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1" });
    const ev = new RecordingEval(16);
    await runDiscovery(deps(kb, ev), spec({ iterations: 1 }));
    const confirms = ev.requests.filter((r) => r.seed !== undefined);
    expect(confirms).toHaveLength(1);
    for (const r of confirms) expect(r.rolloutHorizon).toBeUndefined();
  });
});

/** Deeper rolls score WORSE — the physical situation on every run. */
class HorizonPricedEval implements EvalClient {
  async evaluate(req: EvalRequest): Promise<EvalResponse> {
    const achieved = req.rolloutHorizon ?? 16;
    return EvalResponse.parse({
      ran: true, shapeOk: true, finite: true,
      valRmse: Number((0.001 * achieved).toFixed(9)),
      rolloutHorizon: achieved, message: "stub",
    });
  }
}

describe("the headline number of a run", () => {
  // A `min(valRmse)` over the run's iterations is a CROSS-HORIZON min whenever the window moves per
  // iteration, and it then selects the shallowest candidate. With a fixed horizon every iteration
  // of a dataset is scored at the SAME horizon, so the min is comparable — but the authoritative
  // number stays `kb.bestSimulation`, because that is the only one that
  // ranges over ACTIVE sims and therefore can never report a gate-rejected candidate.
  it("a fixed-horizon run's min equals the carrier — the cross-horizon defect is unreachable", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1" });
    const res = await runDiscovery({ kb, evalClient: new HorizonPricedEval(), method: new StubAnalysis() },
      spec({ windowHorizon: 32 }));
    const scored = res.iterations.filter((i) => i.valRmse != null);
    // every iteration measured at ONE depth ⇒ one distinct value ⇒ nothing for a min to flatter
    expect(new Set(scored.map((i) => i.valRmse)).size).toBe(1);
    const minOverIterations = Math.min(...scored.map((i) => i.valRmse as number));
    expect(minOverIterations).toBeCloseTo(kb.bestSimulation("d1")!.metrics.valRmse as number, 9);
  });

  it("every active sim carries the horizon its score reflects", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1" });
    await runDiscovery({ kb, evalClient: new HorizonPricedEval(), method: new StubAnalysis() },
      spec({ windowHorizon: 32 }));
    const active = kb.listSimulations({ datasetId: "d1" });
    const depths = new Set(active.map((s) => s.metrics.scoredHorizon));
    expect(depths).toEqual(new Set([32]));
    const best = kb.bestSimulation("d1")!;
    expect(best.metrics.valRmse).toBeCloseTo(0.001 * (best.metrics.scoredHorizon as number), 9);
  });
});
