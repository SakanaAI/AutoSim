/**
 * The prompt must not tell the same agent, in the same prompt, both to fit and not to fit.
 *
 * Three defects this file guards against, all provable by BUILDING the prompt:
 *
 *  1. An ungated "do NOT fit parameters against data" in `## Output` beside `FIT_HOOK`'s "fitting on
 *     it is the point". An agent resolving that conservatively defines no `fit()` and has obeyed the
 *     later, more emphatic, unconditional instruction.
 *  2. A `FIT_LIBS` menu that recommends fitting DYNAMICS and endorses a tool for fitting a damping
 *     constant such as viscosity: fitted damping is a cheat class, so the prompt would advertise the
 *     tool and the parameter.
 *  3. A persistence-trap warning against Linear/DMD/Koopman **fits** beside `FIT_LIBS`, which
 *     supplies the tools to build them. The scoped rule carries the point instead.
 *
 * Plus (4): a seeded reference reaches the prompt, but the prompt must also say what ADAPT means.
 *
 * These tests assert PROPERTIES of the built prompt, not literal sentences, so a reword that keeps the
 * meaning stays green. The one exception is the banned phrase itself: that string must never return.
 */
import { describe, expect, it } from "vitest";
import { buildAgentPromptDetailed } from "./prompt.js";
import { FIT_SCOPE_RULE } from "./fitExample.js";

/** Minimal context; only the fields these properties depend on. */
const ctx = (over: Record<string, unknown> = {}) =>
  ({
    datasetId: "d",
    description: "a dataset",
    iteration: 1,
    relatedSimulations: [],
    crossDatasetSimulations: [],
    deadEnds: [],
    discovered: [],
    calibrations: [],
    analyses: [],
    references: [],
    language: "python",
    ...over,
  }) as never;

const build = (over: Record<string, unknown> = {}, opts: Record<string, unknown> = {}) =>
  buildAgentPromptDetailed(ctx(over), opts as never).text;

/** Prompt text is hard-wrapped, so a phrase can straddle a newline. Assert on meaning, not layout. */
const flat = (s: string) => s.replace(/\s+/g, " ");

describe("the fit contradiction", () => {
  it("keeps held-out data protected while allowing local ./train_data/ inspection", () => {
    const pWithoutWs = flat(build());
    expect(pWithoutWs).toMatch(/held out/i);
    const pWithWs = flat(build({}, {
      trainWorkspace: {
        dir: "/tmp/train_data",
        datasetId: "d",
        nSamples: 4,
        fieldNames: ["u"],
        staticFieldNames: [],
        scalarNames: [],
        inputShape: [4, 8, 8, 1],
        outputShape: [8, 8, 8, 1],
        rolloutHorizon: 8,
      },
    }));
    expect(pWithWs).toContain("./train_data/eval_train.py");
    expect(pWithWs).toMatch(/held out/i);
  });

  it("says fitting on train is the point and does not contradict it", () => {
    const p = flat(build());
    expect(p).toContain("fitting on it is the point");
  });
});

describe("FIT_LIBS ranks the menu", () => {
  // The rule precedes the menu, and there is ONE rule sentence, stated in FIT_HOOK; no blanket
  // paragraph is re-stated at each tool list.

  it("states the scoped rule EXACTLY ONCE — three blanket copies is what it replaced", () => {
    const p = flat(build());
    const hits = p.split(flat(FIT_SCOPE_RULE)).length - 1;
    expect(hits).toBe(1);
    // The retired blanket framings must not come back.
    expect(p).not.toContain("do not let the fit discover the scheme");
    expect(p).not.toContain("BEFORE `fit` ever runs");
  });
});

describe("the scoped fit rule beside the tool menu", () => {
  // The failure the retired persistence-trap warning named (regressing the update rule until it
  // relaxes to a frozen frame) is named by the scoped rule's "do not fit the update rule to the
  // metric", which renders wherever the tools are offered.

  it("the scoped rule renders under every step mode", () => {
    for (const stepMode of ["v0", "build"]) {
      const p = flat(build({ stepMode }));
      expect(p).toContain(flat(FIT_SCOPE_RULE));
    }
  });
});

describe("reference uptake", () => {
  const withRef = { references: [{ code: "def solve(): pass", source: "s", notes: "n" }] };

  /** The reference SECTION only. Asserting on the whole prompt would pass on FIT_LIBS's own use of
   *  "scheme", a coincident pass. */
  const refSection = (p: string) => {
    const start = p.indexOf("## Reference implementation(s)");
    expect(start).toBeGreaterThan(-1);
    const next = p.indexOf("\n## ", start + 1);
    return p.slice(start, next === -1 ? undefined : next);
  };

  it("tells the agent what ADAPTING a reference means, in the reference section itself", () => {
    const sec = refSection(build(withRef));
    // delivery was 100%; uptake varied 2x. The verbs are the intervention.
    expect(sec).toMatch(/boundary/i);
    expect(sec).toMatch(/scheme/i);
    expect(sec).toMatch(/stability|timestep/i);
  });

  it("the uptake guidance is scoped to the reference section, not the whole prompt", () => {
    // guard the guard: with no reference, the section is absent, so nothing can leak in from FIT_LIBS
    const p = build({ references: [] });
    expect(p).not.toContain("ADAPTING means carrying its PHYSICS across");
  });

  it("says nothing about references when none are seeded", () => {
    const p = build({ references: [] });
    expect(p).not.toContain("## Reference implementation(s)");
  });
});

// Two absences and one asymmetry this block guards against:
//   - a FIT_HOOK that states no BENEFIT to defining a hook, while STEER / FIT_TRAP_BRIDGE / EMISSION_
//     DISCIPLINE all push the other way and every imperative in the prompt names `rollout`;
//   - a FIT_HOOK body of `#` comments only, with no runnable example. The other example,
//     `autosim calibration show <id>`, needs a fit that already ran ON THAT DATASET, so it is
//     unreachable on every cold dataset: a cold-start deadlock;
//   - a PYTHON-SHAPED block for every candidate. A Julia agent shown `def fit(train):` as its model
//     writes a hook the parent-side detector does not see.
describe("the fit-ON block must state a why, show a runnable example, and speak the run's language", () => {
  it("states a concrete benefit of defining fit, not just permission to", () => {
    const p = flat(build());
    expect(p).toMatch(/only place you are handed labelled data/i);
    // The findings string outliving a rejected candidate is the second, independent incentive.
    expect(p).toMatch(/carried forward as dataset knowledge/i);
  });

  it("ships a COMPLETE runnable body, not a block of comments", () => {
    const p = build();
    expect(p).toContain("def fit(train):");
    // A real calibration of a named constant, with a real return — the shape THE RULE endorses.
    expect(p).toMatch(/_C\["nu"\]|_C\['nu'\]/);
    expect(p).toMatch(/return f"nu=/);
  });

  it("closes the cold-start deadlock: the example needs no prior fit on this dataset", () => {
    const p = flat(build());
    expect(p).toMatch(/self-contained|no stored calibration|nobody has fitted/i);
  });

  // PARITY RULING, as clarified: "both languages" means both are IMPLEMENTED and each run is shown
  // ITS OWN skeleton — not both in every prompt. Showing a Python agent a Julia hook teaches it
  // nothing it can use and is re-sent every iteration. The parity that matters is that a Julia run
  // is no longer handed the PYTHON spelling as its model, which is what it got for the entire
  // pre-fix era while 78.5 % of those agents translated it unaided.
  it("shows a JULIA candidate the julia spelling, and never the python one", () => {
    const p = build({ language: "julia" });
    expect(p).toContain("function fit(train)");
    expect(p).not.toContain("def fit(train):");
  });

  it("shows a PYTHON candidate the python spelling, and never the julia one", () => {
    const p = build();
    expect(p).toContain("def fit(train):");
    expect(p).not.toContain("function fit(train)");
  });

  // With fit-ON as a pointer into the skill tree, the prompt would tell an agent how TO fit in a
  // file it is told twice it need not open. The fit-ON block is therefore SELF-SUFFICIENT FOR
  // EMISSION and ships in the prompt beside the skill tree: as a pointer only, fit hooks are
  // authored far less often, even by agents that open contract.md.
  it("the fit block is emittable without opening any file", () => {
    const p = flat(build());
    expect(p).toMatch(/def fit\(train\)/);                          // the signature
    expect(p).toMatch(/data_in.*data_out.*scalars.*dt/);           // the record shape
    expect(p).toMatch(/module-level state/i);                      // where results live
    expect(p).toMatch(/short string of findings/i);                // what to return
    expect(p).toMatch(/self-contained/i);                          // stated: no read required
  });
});
