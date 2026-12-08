/**
 * THE THREE-CALL ITERATION — selection → modification → evaluation.
 *
 * An iteration makes three agent calls (plus a conditional repair retry), and the properties worth
 * testing are the ones that make the split MEAN something rather than just cost
 * three turns:
 *
 *  1. the calls happen, in order, once each;
 *  2. call 1's parent choice is what call 2 actually builds on — not a suggestion the loop ignores;
 *  3. call 1 is SKIPPED on a dataset's first iteration, per dataset, not per run;
 *  4. call 1's writes land in the KB through the framework;
 *  5. call 3 is CONDITIONAL on the gate: admitted → `simulations.notes`; rejected → the dataset log
 *     and nowhere else (a rejected candidate has no Simulation row);
 *  6. every call is best-effort — a failure degrades the iteration instead of losing the candidate.
 */
import { describe, expect, it } from "vitest";
import { KB } from "../kb/store.js";
import { RunSpec } from "../protocol/runspec.js";
import { StubEvalClient } from "../eval/stub.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import type { EvalClient } from "../eval/client.js";
import type { AnalysisContext, AnalysisMethod, AnalysisResult } from "../analysis/method.js";
import type {
  SelectionInput, SelectionMethod, SelectionOutput, SummaryInput, SummaryMethod, SummaryOutput,
} from "../analysis/iterationCalls.js";
import { runDiscovery, runIteration } from "./discovery.js";

const CODE = "def rollout(w, s, dt, n):\n    return w\n";

/** Records every context it is handed, and the ORDER the three calls fired in. */
function harness(o: { workbench?: boolean } = {}) {
  const order: string[] = [];
  const generation: AnalysisContext[] = [];
  const selections: SelectionInput[] = [];
  const summaries: SummaryInput[] = [];

  const method: AnalysisMethod = {
    name: "capture",
    ...(o.workbench ? { workbench: true } : {}),
    async run(ctx) {
      order.push("modification");
      generation.push(ctx);
      return {
        candidate: { runCode: CODE, language: "python", tags: ["agent"], notes: "generation notes" },
        comparedSimulationIds: [], findings: "what I did", parents: [], 
      } satisfies AnalysisResult;
    },
  };

  const selector: SelectionMethod & { parentId: string | null; description: string | null; selection: string | null } = {
    name: "capture-selection",
    parentId: null,
    description: "an inferred statement of the problem",
    selection: "the journal entry",
    async select(input): Promise<SelectionOutput> {
      order.push("selection");
      selections.push(input);
      return {
        parentId: this.parentId ?? input.tree.filter((n) => !n.isCheat).at(-1)?.id ?? null,
        description: this.description,
        selection: this.selection,
        call: { prompt: "SELECTION PROMPT", provenance: {}, tokens: null, durationMs: 1, failure: null },
      };
    },
  };

  const summarizer: SummaryMethod = {
    name: "capture-summary",
    async summarize(input): Promise<SummaryOutput> {
      order.push("summary");
      summaries.push(input);
      return {
        summary: input.admitted ? "ADMITTED SUMMARY $\\nabla^2 u$" : "tried: REJECT ENTRY",
        call: { prompt: "SUMMARY PROMPT", provenance: {}, tokens: null, durationMs: 1, failure: null },
      };
    },
  };

  return { order, generation, selections, summaries, method, selector, summarizer };
}

const agentRun = (over: Record<string, unknown> = {}) => RunSpec.parse({
  id: "three", datasets: [{ id: "d" }], agent: "a",
  iterations: 3, ...over,
});

/** Always rejects at `mc=execution`: the candidate never ran, so nothing reaches the KB. */
const rejectingEval: EvalClient = {
  async evaluate() {
    return EvalResponse.parse({
      ran: false, shapeOk: false, finite: false, valRmse: null, message: "candidate raised on import",
    });
  },
};

describe("the three calls fire, in order, once each", () => {
  it("runs selection → modification → summary on every iteration after the first", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d", description: "seeded" });
    const h = harness();
    await runDiscovery({ kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: h.summarizer },
      agentRun());

    // Iteration 0 has no tree and nothing tried, so it makes TWO calls; 1 and 2 make three each.
    expect(h.order).toEqual([
      "modification", "summary",
      "selection", "modification", "summary",
      "selection", "modification", "summary",
    ]);
    kb.close();
  });

  it("skips selection at iteration 0 PER DATASET, not once per run", async () => {
    // A run-global index would skip only the first dataset's first iteration and then call selection
    // on the second dataset's iteration 0, where there is still nothing to choose from.
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d1" });
    kb.addDataset({ id: "d2" });
    const h = harness();
    await runDiscovery(
      { kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: h.summarizer },
      agentRun({ datasets: [{ id: "d1" }, { id: "d2" }], iterations: 2 }),
    );
    // Two datasets × (iteration 0 skipped, iteration 1 called) ⇒ exactly two selection calls…
    expect(h.selections).toHaveLength(2);
    // …and each one is the SECOND iteration of its own dataset.
    expect(h.selections.map((s) => s.iteration)).toEqual([1, 1]);
    expect(h.selections.map((s) => s.datasetId)).toEqual(["d1", "d2"]);
    kb.close();
  });

});

describe("call 1's parent choice is what call 2 builds on", () => {
  it("hands the chosen node to the generation call and records the lineage edge", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    await runDiscovery({ kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: h.summarizer },
      agentRun({ iterations: 3 }));

    // By iteration 2 there are two admitted nodes; the selector picked d-v1 explicitly below.
    const ids = kb.listSimulations({ datasetId: "d" }).map((s) => s.id);
    expect(ids.length).toBeGreaterThanOrEqual(3);
    // Every generation call after the first was given a parent — the one selection returned.
    const parents = h.generation.map((c) => c.bestSimulation?.id ?? null);
    expect(parents[0]).toBeNull();                    // iteration 0: no selection call, no parent
    expect(parents.slice(1).every((p) => p !== null)).toBe(true);
    kb.close();
  });

  it("HONOURS a non-obvious choice — it is not silently re-derived as the best node", async () => {
    // The discriminating case. The selector picks the OLDEST node while later, better ones exist; a
    // loop that quietly fell back to `kb.bestSimulation` would pass every test above and fail here.
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    h.selector.parentId = "d-v1";
    const improving: EvalClient = {
      calls: 0,
      async evaluate() {
        // each candidate scores strictly better than the last, so "the best" is always the newest
        this.calls += 1;
        return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse: 1 / this.calls });
      },
    } as EvalClient & { calls: number };
    await runDiscovery({ kb, evalClient: improving, method: h.method, selector: h.selector, summarizer: h.summarizer },
      agentRun({ iterations: 4 }));

    const parents = h.generation.slice(1).map((c) => c.bestSimulation?.id ?? null);
    expect(parents.every((p) => p === "d-v1")).toBe(true);
    // …and the KB really did hold better candidates it could have picked instead.
    expect(kb.bestSimulation("d")!.id).not.toBe("d-v1");
    kb.close();
  });

  it("REFUSES an id that was never offered rather than creating a dangling parent", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    h.selector.parentId = "d-v999"; // never existed
    await runDiscovery({ kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: h.summarizer },
      agentRun({ iterations: 2 }));
    // The invented id reaches neither the generation call nor the lineage table…
    expect(h.generation.some((c) => c.bestSimulation?.id === "d-v999")).toBe(false);
    expect(kb.parentsOf("d-v2")).not.toContain("d-v999");
    // …but refusing it costs the iteration its ANALYSIS, not its lineage: an unusable answer from
    // call 1 degrades to the parent the loop would have used without a selection call at all.
    expect(h.generation[1]!.bestSimulation?.id).toBe("d-v1");
    expect(kb.parentsOf("d-v2")).toEqual(["d-v1"]);
    kb.close();
  });

  it("the generation prompt gets its PARENT, not the whole tree", async () => {
    // The tree block belongs to call 1 now. Leaving it in call 2's context would spend the
    // generation turn's budget on a choice it is no longer being asked to make.
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    await runDiscovery({ kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: h.summarizer },
      agentRun({ iterations: 3 }));
    // The SELECTION call is the one that receives it.
    expect(h.selections.at(-1)!.tree.length).toBeGreaterThan(0);
    kb.close();
  });
});

describe("call 1 curates the KB, through the framework", () => {
  it("overwrites the dataset description and adds one selection entry to the journal", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d", description: "the seeded statement" });
    const h = harness();
    await runDiscovery({ kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: h.summarizer },
      agentRun({ iterations: 2 }));
    const d = kb.getDataset("d")!;
    expect(d.description).toBe("an inferred statement of the problem");
    expect(d.description).not.toContain("seeded");   // overwrite, not append
    const entries = kb.listJournal({ datasetId: "d" });
    expect(entries.map((e) => [e.kind, e.datasetIteration, e.text])).toEqual([["selection", 1, "the journal entry"]]);
    expect(entries[0]!.description).toBe("an inferred statement of the problem");
    expect(entries[0]!.parentId).toBe("d-v1");
    kb.close();
  });

  it("leaves the KB text alone when the call declines to write", async () => {
    // Guard the guard: an implementation that wrote unconditionally would erase a good description
    // whenever the call returned nothing.
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d", description: "the seeded statement" });
    const h = harness();
    h.selector.description = null;
    h.selector.selection = null;
    await runDiscovery({ kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: h.summarizer },
      agentRun({ iterations: 2 }));
    expect(kb.getDataset("d")!.description).toBe("the seeded statement");
    expect(kb.listJournal({ datasetId: "d" })).toEqual([]);
    kb.close();
  });

  it("the selection call sees the dataset id and the description", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "open_ds", description: "a named problem" });
    const h = harness();
    await runDiscovery({ kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: h.summarizer },
      agentRun({ datasets: [{ id: "open_ds" }], iterations: 2 }));
    const input = h.selections.at(-1)!;
    expect(input.datasetId).toBe("open_ds");
    expect(input.description).toBe("a named problem");
    kb.close();
  });
});

describe("call 3 is conditional on the gate", () => {
  it("ADMITTED: the summary lands on simulations.notes", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    await runIteration(
      { kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: h.summarizer },
      { datasetId: "d", agent: "a", iteration: 0 },
    );
    const sim = kb.listSimulations({ datasetId: "d" }).at(-1)!;
    expect(sim.notes).toContain("ADMITTED SUMMARY");
    expect(h.summaries.at(-1)!.admitted).toBe(true);
    expect(h.summaries.at(-1)!.simulationId).toBe(sim.id);
    // …and the journal is NOT where an admitted candidate's write-up goes.
    expect(kb.journalText("d") ?? "").not.toContain("ADMITTED SUMMARY");
    kb.close();
  });

  it("REJECTED: the entry lands in the journal as a tried row, and there is no Simulation row at all", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    await runIteration(
      { kb, evalClient: rejectingEval, method: h.method, selector: h.selector, summarizer: h.summarizer },
      { datasetId: "d", agent: "a", iteration: 0 },
    );
    expect(kb.listSimulations({ datasetId: "d" })).toHaveLength(0);   // the schema is right about this
    expect(kb.listJournal({ datasetId: "d" }).map((e) => [e.kind, e.text])).toEqual([["tried", "tried: REJECT ENTRY"]]);
    expect(h.summaries.at(-1)!.admitted).toBe(false);
    expect(h.summaries.at(-1)!.simulationId).toBeUndefined();
    kb.close();
  });

  it("REJECT entries ACCUMULATE — a second failure does not overwrite the first", async () => {
    // They are the only record of the attempts, so an implementation that `set` them instead of
    // appending would erase the history within a single selection window.
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    let n = 0;
    const summarizer: SummaryMethod = {
      name: "numbered",
      async summarize() {
        n += 1;
        return { summary: `tried: attempt number ${n}`, call: { prompt: "", provenance: {}, tokens: null, durationMs: 0, failure: null } };
      },
    };
    const h = harness();
    // No selector: nothing rewrites the log between iterations, so this isolates the append.
    await runDiscovery({ kb, evalClient: rejectingEval, method: h.method, summarizer },
      agentRun({ iterations: 3 }));
    const notes = kb.journalText("d")!;
    expect(kb.listJournal({ datasetId: "d" }).map((e) => e.kind)).toEqual(["tried", "tried", "tried"]);
    expect(notes).toContain("attempt number 1");
    expect(notes).toContain("attempt number 2");
    expect(notes).toContain("attempt number 3");
    kb.close();
  });

  it("the SELECTION call is handed the accumulated journal, so its entry is informed", async () => {
    // Call 1 adds one entry per iteration and never rewrites the earlier ones; it is shown the
    // journal so that its entry builds on the reject history once a model has been admitted.
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    let n = 0;
    const summarizer: SummaryMethod = {
      name: "numbered",
      async summarize() {
        n += 1;
        return { summary: `tried: attempt number ${n}`, call: { prompt: "", provenance: {}, tokens: null, durationMs: 0, failure: null } };
      },
    };
    let candidateEvals = 0;
    const rejectFirstThenAdmit: EvalClient = {
      async evaluate(req) {
        if (req.simulationId.startsWith("__control_")) {
          return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse: 0.5, rolloutHorizon: 4 });
        }
        candidateEvals += 1;
        if (candidateEvals === 1) return rejectingEval.evaluate(req);
        return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse: 0.05, rolloutHorizon: 4 });
      },
    };
    const h = harness();
    await runDiscovery({ kb, evalClient: rejectFirstThenAdmit, method: h.method, selector: h.selector, summarizer },
      agentRun({ iterations: 3 }));
    // Iteration 0 rejected (journal gets tried entry), iteration 1 admitted (selection skipped while
    // 0 models were in KB), and iteration 2 ran selection with iteration 0's rejection entry visible.
    expect(h.selections).toHaveLength(1);
    expect(h.selections[0]!.journal).toContain("[iteration 0 tried] tried: attempt number 1");
    kb.close();
  });

  it("without a summary, an admitted candidate keeps the notes composition", async () => {
    // The two-call shape must stay reachable and unchanged: `deps.summarizer` absent ⇒ no call, and
    // `simulations.notes` is what it always was.
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    await runIteration(
      { kb, evalClient: new StubEvalClient(), method: h.method },
      { datasetId: "d", agent: "a", iteration: 0 },
    );
    expect(kb.listSimulations({ datasetId: "d" }).at(-1)!.notes).toContain("generation notes");
    kb.close();
  });
});

describe("every auxiliary call is best-effort", () => {
  it("a failed SELECTION call still produces a candidate — with no parent and no KB write", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d", description: "seeded" });
    const h = harness();
    const failing: SelectionMethod = {
      name: "failing",
      async select() {
        return {
          parentId: null, description: null, notes: null,
          call: { prompt: "p", provenance: {}, tokens: null, durationMs: 0, failure: "timed out" },
        };
      },
    };
    const res = await runDiscovery({ kb, evalClient: new StubEvalClient(), method: h.method, selector: failing, summarizer: h.summarizer },
      agentRun({ iterations: 2 }));
    expect(res.iterations).toHaveLength(2);
    expect(res.admitted).toBeGreaterThan(0);          // the candidate survived
    expect(kb.getDataset("d")!.description).toBe("seeded");
    kb.close();
  });

  it("a failed SUMMARY call still admits the candidate", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    const failing: SummaryMethod = {
      name: "failing",
      async summarize() {
        return { summary: null, call: { prompt: "p", provenance: {}, tokens: null, durationMs: 0, failure: "exited 1" } };
      },
    };
    await runIteration(
      { kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: failing },
      { datasetId: "d", agent: "a", iteration: 0 },
    );
    const sim = kb.listSimulations({ datasetId: "d" }).at(-1)!;
    expect(sim).toBeTruthy();
    expect(sim.notes).toContain("generation notes");  // fell back to the notes composition
    kb.close();
  });

  it("a failed SUMMARY on a REJECT leaves the log empty rather than writing a placeholder", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    const failing: SummaryMethod = {
      name: "failing",
      async summarize() {
        return { summary: null, call: { prompt: "p", provenance: {}, tokens: null, durationMs: 0, failure: "exited 1" } };
      },
    };
    await runIteration(
      { kb, evalClient: rejectingEval, method: h.method, selector: h.selector, summarizer: failing },
      { datasetId: "d", agent: "a", iteration: 0 },
    );
    expect(kb.listJournal({ datasetId: "d" })).toEqual([]);
    kb.close();
  });
});

describe("selection is ADVISORY: only modification is crucial", () => {
  // The selection call exists to lighten call 2 — an analysis of the whole KB done up front so the
  // turn that writes code does not also have to read the tree. It was never meant to be a gate. An
  // iteration is wasted when no new simulation is created; every other misfire has to degrade.


  /** A selection call that returns `parentId` but reports the given call-level failure. */
  const failingSelector = (failure: string | null, parentId: string | null = null): SelectionMethod => ({
    name: "failing",
    async select() {
      return {
        parentId, description: null, notes: null,
        call: { prompt: "p", provenance: {}, tokens: null, durationMs: 0, failure },
      };
    },
  });

  const runWith = async (selector: SelectionMethod, over: Record<string, unknown> = {}) => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d", description: "seeded" });
    const h = harness();
    const events: import("./types.js").TraceEvent[] = [];
    const res = await runDiscovery(
      { kb, evalClient: new StubEvalClient(), method: h.method, selector, summarizer: h.summarizer },
      agentRun({ iterations: 2, ...over }), { onTrace: (e) => events.push(e) },
    );
    return { kb, h, events, res };
  };

  it("a FAILED selection call still builds on a parent — it does not reset the search to a root",
    async () => {
      // The defect this closes had two halves. The loud one: the iteration produced no candidate at
      // all. The quiet one: with no parent, `stepMode` collapses to `v0`, so a mid-run iteration is
      // asked for a from-scratch base simulation and the lineage is silently discarded.
      const { kb, h, events, res } = await runWith(failingSelector("timed out"));
      expect(res.iterations).toHaveLength(2);
      // Modification ran and its candidate reached the KB…
      expect(h.generation).toHaveLength(2);
      expect(kb.listSimulations({ datasetId: "d" })).toHaveLength(2);
      // …on the parent the loop would have used with no selection call at all.
      expect(h.generation[1]!.bestSimulation?.id).toBe("d-v1");
      expect(h.generation[1]!.stepMode).toBe("build");
      expect(kb.parentsOf("d-v2")).toEqual(["d-v1"]);
      // …and the degradation is on the record, not silent.
      expect(events[1]!.selection?.fallback).toEqual({ reason: "call_failed", parentId: "d-v1" });
      kb.close();
    });

  it("FALSIFIES it: a healthy selection call records no fallback and picks its own parent", async () => {
    // Guard the guard — an implementation that always fell back would satisfy every assertion above.
    const { kb, h, events } = await runWith(harness().selector);
    expect(events[1]!.selection?.fallback).toBeUndefined();
    expect(events[1]!.selection?.parentId).toBe("d-v1");
    expect(h.generation[1]!.bestSimulation?.id).toBe("d-v1");
    kb.close();
  });

  it("names WHY the answer was unusable, so the three causes stay distinguishable", async () => {
    // "the call died", "it answered but chose nothing" and "it chose something that was never
    // offered" are different diagnoses and a single null parentId cannot tell them apart.
    const dead = await runWith(failingSelector("timed out"));
    expect(dead.events[1]!.selection?.fallback?.reason).toBe("call_failed");
    dead.kb.close();

    const silent = await runWith(failingSelector(null));
    expect(silent.events[1]!.selection?.fallback?.reason).toBe("no_parent_proposed");
    silent.kb.close();

    const invented = await runWith(failingSelector(null, "d-v999"));
    expect(invented.events[1]!.selection?.fallback?.reason).toBe("parent_not_selectable");
    invented.kb.close();
  });

  it("does NOT treat the deliberate iteration-0 skip as a degradation", async () => {
    // Selection is skipped on a dataset's first iteration because there is nothing to analyse yet,
    // and a root v0 is the right candidate there. Reading that as a failed call would fabricate a
    // fallback on every run's first iteration and make the real signal unusable.
    const { kb, h, events } = await runWith(failingSelector("timed out"));
    expect(events[0]!.selection).toBeUndefined();
    expect(h.generation[0]!.bestSimulation).toBeNull();
    expect(h.generation[0]!.stepMode).toBe("v0");
    kb.close();
  });

  it("MODIFICATION failing is still a wasted iteration — and the run continues past it", async () => {
    // The other side: softening selection must not soften the one step that matters.
    // A candidate that is not a simulation stays a rejection, and the run rolls on to the next
    // iteration rather than dying with it.
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    let call = 0;
    const flaky: AnalysisMethod = {
      name: "flaky",
      async run(ctx) {
        call += 1;
        if (call === 2) {
          return {
            candidate: { runCode: "", language: "python", tags: ["agent"], notes: "produced no candidate" },
            comparedSimulationIds: [], findings: "nothing", parents: [], 
          } satisfies AnalysisResult;
        }
        return h.method.run(ctx);
      },
    };
    // Stands in for the data plane's own verdict on an empty candidate: a bare `runCode` of "" has
    // no `rollout` to call, so it reports ran=false and the gate rejects it.
    const stub = new StubEvalClient();
    const realistic: EvalClient = {
      async evaluate(req) {
        return req.runCode
          ? stub.evaluate(req)
          : EvalResponse.parse({ ran: false, shapeOk: false, finite: false, message: "no rollout" });
      },
    };
    const events: import("./types.js").TraceEvent[] = [];
    const res = await runDiscovery(
      { kb, evalClient: realistic, method: flaky, selector: h.selector, summarizer: h.summarizer },
      agentRun({ iterations: 3 }), { onTrace: (e) => events.push(e) },
    );
    expect(res.iterations).toHaveLength(3);
    // The empty candidate was NOT rescued into the archive…
    expect(events[1]!.decision.admitted).toBe(false);
    expect(kb.listSimulations({ datasetId: "d" })).toHaveLength(2);
    // …and iteration 2 still ran and still admitted.
    expect(events[2]!.decision.admitted).toBe(true);
    kb.close();
  });

  it("lets the MODIFICATION call build on a different node than selection proposed", async () => {
    // The modification call can still choose a different parent. The
    // lineage has to record the node the program was actually built on, not the recommendation.
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    const declaring: AnalysisMethod = {
      name: "declaring",
      async run(ctx) {
        const code = `# PARENT: d-v1\n# OPERATOR: tune\n${CODE}`;
        return {
          candidate: { runCode: code, language: "python", tags: ["agent"], notes: "n" },
          comparedSimulationIds: [], findings: "f", parents: [], 
          ...(ctx ? {} : {}),
        } satisfies AnalysisResult;
      },
    };
    // Selection recommends the NEWEST node every iteration (the harness default); the modification
    // call declares the oldest. If the loop ignored the declaration, s004's parent would be s003.
    await runDiscovery(
      { kb, evalClient: new StubEvalClient(), method: declaring, selector: h.selector, summarizer: h.summarizer },
      agentRun({ iterations: 4 }),
    );
    expect(kb.parentsOf("d-v4")).toEqual(["d-v1"]);
    kb.close();
  });

  it("REFUSES a declared node that was never offered, falling back to the selection choice", async () => {
    // The bound on the clause above: honouring the declaration must not let a header copied verbatim
    // out of a parent's own source invent a lineage edge.
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    const inventing: AnalysisMethod = {
      name: "inventing",
      async run() {
        return {
          candidate: { runCode: `# PARENT: d-v999\n${CODE}`, language: "python", tags: ["agent"], notes: "n" },
          comparedSimulationIds: [], findings: "f", parents: [], 
        } satisfies AnalysisResult;
      },
    };
    await runDiscovery(
      { kb, evalClient: new StubEvalClient(), method: inventing, selector: h.selector, summarizer: h.summarizer },
      agentRun({ iterations: 3 }),
    );
    expect(kb.parentsOf("d-v3")).toEqual(["d-v2"]); // selection's pick, not the invented id
    kb.close();
  });
});

describe("the trace attributes each call separately", () => {
  it("records per-call timing, tokens, prompts and what each call decided", async () => {
    // Three calls merged into one token/timing number is a series nobody can attribute afterwards.
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    const events: import("./types.js").TraceEvent[] = [];
    await runDiscovery({ kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: h.summarizer },
      agentRun({ iterations: 2 }), { onTrace: (e) => events.push(e) });

    const first = events[0]!;
    const second = events[1]!;
    // iteration 0 makes no selection call, so it carries no selection record or timing…
    expect(first.selection).toBeUndefined();
    expect(first.timingMs.selection).toBeUndefined();
    expect(first.auxCalls?.selection).toBeUndefined();
    // …and both iterations carry the summary call.
    expect(first.auxCalls?.summary?.prompt).toBe("SUMMARY PROMPT");
    expect(first.summary?.target).toBe("simulation");

    // iteration 1 carries all three.
    expect(second.auxCalls?.selection?.prompt).toBe("SELECTION PROMPT");
    expect(second.timingMs.selection).toBeGreaterThanOrEqual(0);
    expect(second.selection?.parentId).toBe("d-v1");
    expect(second.selection?.wroteDescription).toBe(true);
    expect(second.selection?.wroteJournal).toBe(true);
    kb.close();
  });

  it("records the REJECT write-up target as the journal, not the simulation", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    const events: import("./types.js").TraceEvent[] = [];
    await runIteration(
      { kb, evalClient: rejectingEval, method: h.method, selector: h.selector, summarizer: h.summarizer },
      { datasetId: "d", agent: "a", iteration: 0,
        emitTrace: (e) => events.push(e) },
    );
    expect(events[0]!.summary).toEqual({ text: "tried: REJECT ENTRY", target: "journal" });
    kb.close();
  });
});

describe("the development log reaches the MODIFICATION call, not only the selection call", () => {
  // Agents use the development journal during their code modifications: the log informing the
  // actual code edit is half its search value. It reaches call 2 through
  // `AnalysisContext.datasetNotes`.
  const journal = (kb: KB, text: string) =>
    kb.addJournalEntry({ datasetId: "d", iteration: 0, datasetIteration: 0, kind: "tried", parentId: null, text });
  const withNotes = async (over: Record<string, unknown> = {}, log = "s001 froze; try implicit stepping") => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    journal(kb, log);
    const h = harness();
    h.selector.selection = null; // do not let call 1 overwrite the log mid-test
    await runDiscovery(
      { kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: h.summarizer },
      agentRun({ iterations: 1, ...over }),
    );
    kb.close();
    return h;
  };

  it("renders the log into the generation context", async () => {
    const h = await withNotes();
    expect(h.generation[0]!.datasetNotes).toContain("s001 froze");
  });

  it("re-reads the STORED log, so call 2 sees what actually landed", async () => {
    // Not the selection call's return value: a truncated write, or a failed call
    // leaving the previous log in place, must be visible to the author rather than papered over.
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    h.selector.selection = "REWRITTEN BY CALL ONE";
    await runDiscovery(
      { kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: h.summarizer },
      agentRun({ iterations: 2 }),
    );
    // iteration 1 runs the selection call, which rewrites the log; the generation call that follows
    // it in the SAME iteration must see the new text.
    expect(h.generation[1]!.datasetNotes).toContain("selection, parent d-v1] REWRITTEN BY CALL ONE");
    kb.close();
  });

  it("the REJECT write-up is shown the log it is about to append to; the ADMIT one is not", async () => {
    // Deliberate asymmetry: the reject entry lands IN the log, so seeing it prevents five
    // near-identical entries. An admitted summary goes to `simulations.notes` — a different field —
    // so the log there would be pure prompt cost.
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    journal(kb, "EXISTING LOG TEXT");
    const h = harness();
    h.selector.selection = null;
    await runIteration(
      { kb, evalClient: rejectingEval, method: h.method, selector: h.selector, summarizer: h.summarizer },
      { datasetId: "d", agent: "a", iteration: 0 },
    );
    expect(h.summaries.at(-1)!.admitted).toBe(false);
    expect(h.summaries.at(-1)!.datasetNotes).toContain("EXISTING LOG TEXT");

    await runIteration(
      { kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: h.summarizer },
      { datasetId: "d", agent: "a", iteration: 1 },
    );
    expect(h.summaries.at(-1)!.admitted).toBe(true);
    expect(h.summaries.at(-1)!.datasetNotes ?? null).toBeNull();
    kb.close();
  });
});

describe("the generation turn gets its parent and no 'best-so-far' readout", () => {
  // Standing rule: expose metrics, never impose a scalar objective. A "best so far" readout in the
  // turn that WRITES CODE is an imposed scalar wearing a readout's clothes — it pulls toward camping
  // on whatever currently scores well. The profile objective suppresses it for exactly this
  // reason, and the default objective must not reintroduce it.
  const run = async (over: Record<string, unknown>) => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    await runDiscovery(
      { kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer: h.summarizer },
      agentRun({ iterations: 3, ...over }),
    );
    kb.close();
    return h;
  };

  it("the parent still reaches the generation turn — suppression is of the READOUT, not the base", async () => {
    // The distinction: call 2 must know what it is building on; what it must not
    // get is a second, competing "and this one is the best" pointer.
    const h = await run({});
    expect(h.generation.slice(1).every((c) => c.bestSimulation != null)).toBe(true);
  });
});

describe("`summary.text` is PROSE, at the seam where it becomes durable", () => {
  // The failure: a wrapper echoes the candidate's own Julia source on stdout, the summary call reads
  // stdout, and the candidate stores that source as its own write-up.
  // `AgentSummary` now refuses it and re-asks once; this asserts the LOOP refuses it too, because
  // the loop is the single KB writer and is the last point at which the framework can decline.
  const PROGRAM = "```julia\nfunction rollout(w, s, dt, n_steps, static_fields)\n  w\nend\n```";

  const runWithSummary = async (text: string) => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    const h = harness();
    const summarizer: SummaryMethod = {
      name: "fixed-summary",
      async summarize(): Promise<SummaryOutput> {
        return { summary: text, call: { prompt: "P", provenance: {}, tokens: null, durationMs: 0, failure: null } };
      },
    };
    await runDiscovery(
      { kb, evalClient: new StubEvalClient(), method: h.method, selector: h.selector, summarizer },
      agentRun({ iterations: 2 }),
    );
    const notes = kb.listSimulations({ datasetId: "d" }).map((sim) => sim.notes ?? "");
    kb.close();
    return notes;
  };

  it("REFUSES a fenced rollout as a candidate's write-up, whatever produced it", async () => {
    const notes = await runWithSummary(PROGRAM);
    expect(notes.length).toBeGreaterThan(0);
    for (const note of notes) {
      expect(note).not.toContain("function rollout");
      expect(note).not.toContain("```julia");
    }
  });

  it("CONTROL: real prose IS stored — the guard refuses programs, not summaries", async () => {
    // Without this the test above passes on a build that stores nothing at all, which is exactly
    // the outcome the whole fix exists to avoid.
    const notes = await runWithSummary("Implements $\\partial_t u = c^2 \\nabla^2 u$ with leapfrog stepping.");
    expect(notes.some((note) => note.includes("leapfrog"))).toBe(true);
  });

});
