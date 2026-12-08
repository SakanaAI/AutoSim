import { createHash } from "node:crypto";
import { describe, it, expect } from "vitest";

import { buildAgentPromptDetailed } from "./prompt.js";
import { FIT_SCOPE_RULE } from "./fitExample.js";
import type { AnalysisContext } from "./method.js";

/** A dataset's interface contract as an application supplies it (`ProblemSpec.prompt_contract`). */
const CONTRACT = "## Staged-axis contract (MANDATORY)\nThe staged arrays are `[T,H,W,F]`: axis 0 is `H`, axis 1 is `W`.";

const ctx = (over: Partial<AnalysisContext> = {}): AnalysisContext => ({
  datasetId: "d",
  description: null,
  agent: "a",
  bestSimulation: null,
  relatedSimulations: [],
  crossDatasetSimulations: [],
  deadEnds: [],
  iteration: 0,
  language: "python",
  ...over,
});

describe("split allow-list: the default prompt is leak-free", () => {
  const parentWithHeldOut = {
    id: "cyl-s001", runCode: "def rollout(): pass", notes: "",
    metrics: { trainRmse: 0.02, valRmse: 0.03, testRmse: 0.11, oodRmse: 0.40 },
  } as never;

  it("renders train+val but NEVER test/ood in the parent block", () => {
    const p = buildAgentPromptDetailed(ctx({ bestSimulation: parentWithHeldOut })).text;
    expect(p).toContain("val(selection)=0.03");
    expect(p).toContain("feedback(train)=0.02");
    expect(p).not.toContain("test=");           // held-out test never reaches the agent
    expect(p).not.toContain("ood(");            // held-out ood never reaches the agent
    expect(p).not.toContain("0.11");            // the raw test value
    expect(p).not.toContain("0.40");            // the raw ood value
    expect(p).not.toContain("val→ood gap");     // the ood-derived steering hint is gone too
  });

});

describe("buildAgentPromptDetailed — provider prefix boundary", () => {
  it("keeps the exact prefix stable when iteration-only context changes", () => {
    const parent = { id: "sim-1", runCode: "def rollout(): pass", metrics: {}, notes: "" } as never;
    const a = buildAgentPromptDetailed(ctx({ iteration: 1 }), { kbTools: true, availableLibs: ["numpy"] });
    const b = buildAgentPromptDetailed(ctx({ iteration: 2, bestSimulation: parent, deadEnds: ["x"] }),
      { kbTools: true, availableLibs: ["numpy"] });
    expect(a.text).not.toBe(b.text);
    expect(a.providerPrefix).toBe(b.providerPrefix);
    expect(a.text.startsWith(a.providerPrefix)).toBe(true);
    // The safe boundary is intentionally conservative: all vision/step-mode/iteration context,
    // including otherwise stable KB docs, stays after it because stepMode affects earlier sections.
    expect(a.providerPrefix).not.toContain("autosim kb query");
  });

  it("stays identical across v0/build and observation-image transitions", () => {
    const v0 = buildAgentPromptDetailed(ctx({ stepMode: "v0" }), { kbTools: true });
    const build = buildAgentPromptDetailed(ctx({ stepMode: "build" }), { kbTools: true });
    const image = buildAgentPromptDetailed(ctx({ stepMode: "build" }), {
      kbTools: true, observationImage: "dataset_observation.png",
    });
    expect(v0.text).not.toBe(build.text);
    expect(build.text).not.toBe(image.text);
    expect(v0.providerPrefix).toBe(build.providerPrefix);
    expect(build.providerPrefix).toBe(image.providerPrefix);
    expect(v0.providerPrefix).not.toContain("First step");
  });
});

describe("optional capability-search prompt contract", () => {
  it("gives active matter an explicit inline-or-author choice when enabled without inventory", () => {
    const prompt = buildAgentPromptDetailed(ctx({
      datasetId: "tensor_ds",
      description: "active nematic trajectories",
      availableCapabilities: [],
    })).text;
    expect(prompt).toContain("Optional simulator-capability implementation");
    expect(prompt).toContain("No reusable capability is available yet");
    expect(prompt).toContain("`inline`");
    expect(prompt).toContain("`author`");
    expect(prompt).toContain("candidate.json");
  });

  it("combines acoustic static context with configure/fork inventory without changing scoring", () => {
    const capabilityHash = "a".repeat(64);
    const instanceHash = "b".repeat(64);
    const prompt = buildAgentPromptDetailed(ctx({
      datasetId: "maze_ds",
      description: "wave scattering through material maps",
      staticFieldNames: ["density", "speed_of_sound"],
      staticFieldsEnabled: true,
      availableCapabilities: [{
        bundle: {
          capabilityHash,
          instanceHash,
          manifest: {
            id: "wave-integrator",
            runtime: { language: "python" },
            parameters: { cfl: {} },
          },
        },
        originDatasetId: "tensor_ds",
        useCount: 3,
      } as never],
    })).text;
    expect(prompt).toContain("static_fields");
    expect(prompt).toContain("density, speed_of_sound");
    expect(prompt).toContain(`available_capabilities/${capabilityHash}`);
    expect(prompt).toContain("parameters=cfl");
    expect(prompt).toContain("same hidden evaluator");
  });
});

describe("buildAgentPromptDetailed — image steps", () => {
  const parent = { id: "sim-1", runCode: "def rollout(w,s,dt,n):\n    return w", metrics: {}, notes: "" } as never;

  it("names the candidate residual as evidence from the exact scored rollout, not a re-render", () => {
    const p = buildAgentPromptDetailed(ctx(), {
      observationImage: "dataset_observation.png",
      candidateResidualImage: "candidate_residual.png",
    }).text;
    expect(p).toContain("STEP 1 — inspect the train-only visual dataset observation");
    expect(p).toContain("STEP 2 — inspect the exact candidate residual");
    expect(p).toContain("exact retained selection rollout");
    expect(p).toContain("candidate code was not rerun or refitted");
    expect(p).toContain("RMSE is not a selection instruction");
  });

  it("names no image when none is provided", () => {
    const p = buildAgentPromptDetailed(ctx({ bestSimulation: parent })).text;
    expect(p).not.toContain("REQUIRED");
  });
});

describe("buildAgentPromptDetailed — fit hook", () => {
  it("advertises the fit() hook + pysr when fitting is enabled (default)", () => {
    const p = buildAgentPromptDetailed(ctx()).text;
    expect(p).toContain("def fit(train)");
    expect(p).toContain("The ranked fitting tools available here are in `autosim/references/environment.md`.");
  });

  it("tells the agent to WRAP a real solver (prefer-library over hand-rolling)", () => {
    const p = buildAgentPromptDetailed(ctx()).text;
    expect(p).toContain("FIRST WRAP a real solver");   // prefer-library directive
  });

  it("injects the verified-importable library set when provided (advertise-from-reality)", () => {
    const p = buildAgentPromptDetailed(ctx(), { availableLibs: ["numpy", "scipy", "torch"] }).text;
    expect(p).toContain("Verified importable in THIS env: numpy, scipy, torch");
    // and absent without the list (falls back to the static caveated advertising)
    expect(buildAgentPromptDetailed(ctx()).text).not.toContain("Verified importable in THIS env");
  });

  it("encourages calibration, with the hook documented", () => {
    const p = buildAgentPromptDetailed(ctx()).text;
    expect(p).toContain(FIT_SCOPE_RULE);                            // the one scoped rule
    expect(p).toMatch(/The train-split `fit\(train\)` hook is one place to fit/);
    expect(p).toContain("def fit(train)");                          // the hook
  });

  it("puts the stable KB-tool docs before the volatile per-iteration context (cacheable prefix)", () => {
    const parent: any = {
      id: "m-parent", metrics: { valRmse: 2 }, notes: "",
      runCode: "def rollout(d,s,dt):\n    return d[-1:]", tags: [],
    };
    const p = buildAgentPromptDetailed(ctx({ bestSimulation: parent, iteration: 3 }), { kbTools: true }).text;
    const tools = p.indexOf("## Knowledge base tools");
    const parentIdx = p.indexOf("## Parent simulation for this iteration");
    expect(tools).toBeGreaterThan(-1);
    expect(tools).toBeLessThan(parentIdx); // stable docs precede volatile context
  });

});

describe("buildAgentPromptDetailed — in-context calibrations/analyses + consult step", () => {
  it("surfaces calibrations (code, adapt framing), analyses (findings), and the consult step", () => {
    const p = buildAgentPromptDetailed(
      ctx({
        calibrations: [{ id: "d-c007", code: "def fit(train):\n    return {'k': 1.0}", findings: "fits diffusivity k" }],
        analyses: [{ id: "d-a003", findings: "explicit step blew up at high k", diagnostics: "CFL violated; use implicit" }],
      }),
      {},
    ).text;
    expect(p).toContain("Reusable calibrations");
    expect(p).toContain("ADAPT, don't copy-paste");
    expect(p).toContain("def fit(train)");
    expect(p).toContain("why prior simulations");
    expect(p).toContain("explicit step blew up at high k");
    expect(p).toContain("CFL violated; use implicit");
    expect(p).toContain("Consult the KB before you write");
  });

  it("omits the calibration/analysis sections when none are provided", () => {
    const p = buildAgentPromptDetailed(ctx(), {}).text;
    expect(p).not.toContain("Reusable calibrations");
    expect(p).not.toContain("why prior simulations");
    expect(p).toContain("Consult the KB before you write"); // the consult step is always present
  });
});

describe("buildAgentPromptDetailed — direction-judgment + rubric surface", () => {
  it("surfaces the analysis failureMode", () => {
    const p = buildAgentPromptDetailed(
      ctx({
        analyses: [
          {
            id: "d-a004",
            findings: "persists the last frame",
            failureMode: "frozen",
            recommendedOperator: "add_component",
          },
        ],
      }),
      {},
    ).text;
    expect(p).toContain("[frozen]");
    // No `→ <recommendedOperator>` suffix. The field is recorded on the analysis and read by the
    // SELECTION call as plain tree data; the generation prompt does not carry it as a directive.
    expect(p).not.toContain("→ add_component");
  });

  it("omits the judgment tag when the analysis is unknown/undiagnosed", () => {
    const p = buildAgentPromptDetailed(
      ctx({ analyses: [{ id: "d-a005", findings: "tried SR", failureMode: "unknown", recommendedOperator: "unknown" }] }),
      {},
    ).text;
    expect(p).toContain("d-a005: tried SR");
    expect(p).not.toContain("[unknown");
  });

  it("renders the per-dataset rubric (components + cheat-signatures); omits it when absent", () => {
    const p = buildAgentPromptDetailed(
      ctx({
        rubric: {
          components: ["Incompressibility via a pressure-projection solve"],
          cheatSignatures: ["Whole-frame translation of the previous frame"],
          notes: "a frozen v0 is a valid BASE",
        },
      }),
      {},
    ).text;
    expect(p).toContain("must contain (rubric)");
    expect(p).toContain("Incompressibility via a pressure-projection solve");
    expect(p).toContain("Known CHEATS");
    expect(p).toContain("Whole-frame translation of the previous frame");
    expect(p).toContain("a frozen v0 is a valid BASE");
    expect(buildAgentPromptDetailed(ctx(), {}).text).not.toContain("must contain (rubric)");
  });
});

describe("buildAgentPromptDetailed — step framing", () => {
  it("stepMode=v0 emits the simplest-base directive", () => {
    const p = buildAgentPromptDetailed(ctx({ stepMode: "v0" })).text;
    expect(p).toContain("First step — build the SIMPLEST base");
    expect(p).toContain("stepping stone, not the answer");
  });

  it("stepMode=build emits the incremental-change instruction, with NO operator menu", () => {
    // There is no change-level operator MENU: the instruction renders one way.
    const p = buildAgentPromptDetailed(ctx({ stepMode: "build" })).text;
    expect(p).toContain("Make ONE incremental change");
    expect(p).toContain("do NOT rewrite the whole simulator");
    expect(p).not.toContain("Use one change-level operator");
    expect(p).not.toContain("add_component");
    expect(p).not.toContain("new_branch");
  });

});

describe("the generation prompt over a maximally levered context", () => {
  // This golden pins the rendering across a maximally-levered context, so an unintended change of
  // the prompt fails here rather than in a run. If you INTEND to change the prompt, update the hash
  // below in the same commit and name the change in the history.
  const everything = ctx({
    datasetId: "ds",
    description: "a description",
    language: "julia",
    staticFieldsEnabled: true,
    staticFieldNames: ["c", "rho"],
    availableCapabilities: [],
    promptContract: CONTRACT,
    stepMode: "build",
    rubric: { components: ["advection"], cheatSignatures: ["frozen field"], notes: "note" },
    references: [{ code: "x = 1", source: "ref.py", notes: "n" }],
    calibrations: [{ id: "c1", code: "def fit(t): pass", findings: "f" }],
    analyses: [{ id: "a1", findings: "wrong", diagnostics: "d" }],
    discovered: ["fact"],
    deadEnds: ["dead"],
    relatedSimulations: [{ id: "s1", tags: ["t"] }] as never,
    iteration: 3,
  });
  const options = {
    kbTools: true,
    observationTools: true,
    observationProfile: { status: "complete", summary: "s", measurements: { dimensions: { fieldCount: 2 } } } as never,
    observationImage: "dataset_observation.png",
    automaticObservationIds: ["o1"],
    scoredFieldNames: ["u", "v"],
    availableLibs: ["numpy", "scipy"],
    juliaLibs: { available: ["WaterLily"], unavailable: ["Trixi"] },
  };

  // The hash pins every byte of the prompt for this fixture. A changed hash is a prompt change on
  // the paths it touches: name it with the change, and do not pool results across it.
  it("renders the exact bytes of the full fixture", () => {
    const text = buildAgentPromptDetailed(everything, options).text;
    expect(createHash("sha256").update(text).digest("hex"))
      .toBe("f6127492470bba26969105b5cca9677ca7903cd95ec40d111562cebd92764897");
  });

  it("suggests no Julia package that is not installed in the eval environment", () => {
    // The probed list is the only thing that knows what actually loads, so the override defers to it.
    const jl = buildAgentPromptDetailed(ctx({ language: "julia" }), {
      juliaLibs: { available: ["WaterLily", "Trixi"], unavailable: ["DifferentialEquations", "OrdinaryDiffEq"] },
    }).text;
    expect(jl).toContain("whichever packages the package list below reports as loadable here");
    // ...and the probe's negative list is what names it, in the NOT-AVAILABLE position.
    const absent = jl.slice(jl.indexOf("NOT AVAILABLE here"));
    expect(absent).toContain("`DifferentialEquations`");
    expect(absent).toContain("`OrdinaryDiffEq`");
  });

});

describe("the skill tree replaces the run-stable sections with pointers", () => {
  const on = (over: Partial<AnalysisContext> = {}, o: Record<string, unknown> = {}) =>
    buildAgentPromptDetailed(ctx(over), {
      kbTools: true, availableLibs: ["numpy", "scipy"], ...o,
    }).text;

  it("still lets the agent emit a scoreable candidate with ZERO file reads", () => {
    // Non-negotiable (EMISSION_DISCIPLINE): the coding agent zero-emitted on ~64% of
    // iterations by over-exploring, so a skill that made reading a PREREQUISITE would attack that
    // fix. The signature, the shapes, the language and the output file must all survive in-prompt.
    const p = on();
    expect(p).toContain("def rollout(initial_window, scalars, dt, n_steps)");
    expect(p).toContain("[n_steps, LX, LY, F_dynamic]");
    expect(p).toContain("plus `simulation.py`");
    expect(p).toContain("REFERENCE, NOT PREREQUISITES");
    expect(p).toContain("emit a complete candidate from this prompt alone");
    // The static-fields form keeps its channel names in-prompt (they are per-DATASET, so they can
    // never live in a run-constant file).
    const s = on({ staticFieldsEnabled: true, staticFieldNames: ["density", "speed_of_sound"] });
    expect(s).toContain("def rollout(initial_window, scalars, dt, n_steps, static_fields)");
    expect(s).toContain("density, speed_of_sound");
  });

  it("emits each moved block in exactly ONE place (no two-place drift)", () => {
    const p = on({});
    // The library menus moved to environment.md and the time semantics and eval budget to
    // contract.md. The PROBED PACKAGE LIST is NOT in this list, on the same grounds as FIT_HOOK below. As a
    // pointer only, a curated julia solver is used far less often than with the list inline, and
    // the one non-stdlib package still named inline is used more than every solver package combined.
    // The python path has the same shape: the skill keeps "FIRST WRAP a real solver" while moving the
    // inventory out, so an agent reads "spectral or grid PDEs → dedalus" with nothing adjacent saying
    // dedalus does not import in this environment. So BOTH languages render their probed list in the
    // prompt body; the `environment.md` pointer is kept beside it.
    //
    // TWO PLACES, BUT NOT DRIFT — which is what this test actually guards. `detectLibraries()` is
    // called ONCE per run (`probeAgentEnvironment`) and the single result feeds both the skill tree
    // (`renderAgentSkill({ pythonLibs })`) and the prompt (`AgentAnalysis({ availableLibs })`). The
    // two renderings are the same value formatted twice and cannot disagree; the hazard this list
    // exists to prevent is hand-maintained prose duplicated in two files.
    expect(on({}, { availableLibs: ["numpy"] })).toContain("Verified importable in THIS env");
    // FIT_HOOK is NOT in this list: it ships in-prompt, byte-identical, because as a pointer only it
    // is absent from every delivered prompt and fit hooks are authored far less often. Its presence
    // here is intended.
    expect(p).toContain("PROBE the data here");                            // FIT_HOOK body
    // The KB verbs moved to kb.md. Each moved block has a pointer instead.
    expect(p).toContain("autosim/references/environment.md");
    expect(p).toContain("autosim/references/contract.md");
    expect(p).toContain("autosim/references/kb.md");
  });

  it("keeps the behavioural steers, which must never become durable text", () => {
    const p = on();
    expect(p).toContain("FIRST WRAP a real solver");          // solver-choice steer
    expect(p).toContain(FIT_SCOPE_RULE);   // the ONE scoped fit rule
  });

  // The julia package inventory renders in the prompt body by default, beside the pointer: as a
  // pointer only, julia attempts rarely import a curated solver, and the only non-stdlib package
  // still named inline (FFTW) is used more than every solver combined. The skill's OTHER pointers
  // are unaffected.
  it("keeps the julia package list in the prompt body by default, beside the environment pointer", () => {
    const p = on({ language: "julia" }, { juliaLibs: { available: ["WaterLily"], unavailable: ["Trixi"] } });
    expect(p).toContain("LANGUAGE: JULIA");
    expect(p).toContain("EMIT CODE EVERY TURN");
    expect(p).toContain("using LinearAlgebra");               // stdlib reminder stays
    expect(p).toContain("autosim/references/environment.md"); // the pointer is KEPT, not replaced
    expect(p).toContain("PROBED as loadable");
    expect(p).toContain("NOT AVAILABLE here");                // the negative half travels with it
    expect(p).toContain("stay in native Julia");              // the shell-out ban stays
  });

  it("keeps the per-iteration state that cannot live in a run-constant file", () => {
    const capabilityHash = "a".repeat(64);
    const p = on({
      availableCapabilities: [{
        bundle: {
          capabilityHash, instanceHash: "b".repeat(64),
          manifest: { id: "wave", runtime: { language: "python" }, parameters: { cfl: {} } },
        },
        originDatasetId: "tensor_ds",
        useCount: 3,
      } as never],
    }, {
      observationTools: true,
      observationProfile: { status: "complete", summary: "s", measurements: { dimensions: { fieldCount: 2 } } } as never,
      scoredFieldNames: ["u", "v"],
    });
    expect(p).toContain(`available_capabilities/${capabilityHash}`);   // this iteration's inventory
    expect(p).toContain("parameters=cfl");
    expect(p).toContain("Scoring contract:");                          // per-run field layout
    expect(p).toContain("\"status\":\"complete\"");                    // the profile JSON
    expect(p).toContain("Write `candidate.json`");                     // the terminal Output section
    // The operation semantics and the proposal field list are in the chapters.
    expect(p).toContain("autosim/references/capabilities.md");
    expect(p).toContain("autosim/references/observation.md");
  });

  it("routes only to chapters that this run actually writes", () => {
    const plain = on();
    expect(plain).not.toContain("observation.md");
    expect(plain).toContain("capabilities.md");
    expect(buildAgentPromptDetailed(ctx(), {}).text).not.toContain("kb.md");  // kbTools off
  });

});

describe("buildAgentPromptDetailed — Julia language override", () => {
  it("emits the Julia override (fence + function rollout + simulation.jl) only for language=julia", () => {
    const py = buildAgentPromptDetailed(ctx()).text;
    expect(py).not.toContain("LANGUAGE: JULIA");
    expect(py).toContain("```python code block"); // python keeps its fence tag
    const jl = buildAgentPromptDetailed(ctx({ language: "julia" })).text;
    expect(jl).toContain("LANGUAGE: JULIA");
    expect(jl).toContain("function rollout");
    expect(jl).toContain("simulation.jl");
    // the output-instruction fence tag flips too — no python/julia contradiction in one prompt
    expect(jl).toContain("```julia code block");
    expect(jl).not.toContain("```python code block");
    // The julia override advertises the verified-importable CFD packages + forbids shelling out to
    // Python (a candidate that runs `python` through `Cmd` fails). Julia-only.
    expect(jl).toContain("WaterLily");
    expect(jl).toContain("Trixi");
    expect(jl).toMatch(/shell out to Python|no `` run\(`python/);
    expect(py).not.toContain("WaterLily"); // the CFD advert is julia-only, never in the python prompt
  });

  // The framework READS `simulation.jl` on a julia run (`agent.ts`, the solution-file pick), so every
  // instruction that names a file has to name that one. Three sites named `simulation.py`
  // unconditionally — the Output section, the KB-tools note and the tree's `# PARENT:` declaration —
  // telling a julia agent to write and annotate a file the framework never opens. They now all render
  // the LANGUAGE PROFILE's filename.
  it("names simulation.jl at EVERY site on a julia run, and never simulation.py", () => {
    const jl = buildAgentPromptDetailed(ctx({ language: "julia" }), { kbTools: true }).text;
    expect(jl).toContain("plus `simulation.jl`");
    // THE assertion: the julia prompt must not name the python file anywhere, in any section.
    expect(jl).not.toContain("simulation.py");

    // ...and the python prompt is untouched — same sites, python filename, no julia filename.
    const py = buildAgentPromptDetailed(ctx(), { kbTools: true }).text;
    expect(py).toContain("plus `simulation.py`");
    expect(py).not.toContain("simulation.jl");
  });

  it("forces code emission every julia turn (the codeless-iteration failure) — julia-only", () => {
    const jl = buildAgentPromptDetailed(ctx({ language: "julia" })).text;
    expect(jl).toContain("EMIT CODE EVERY TURN");
    expect(jl).toMatch(/WASTED iteration|wasted iteration/);
    // the directive names both emission channels the framework actually reads
    expect(jl).toMatch(/simulation\.jl/);
    expect(jl).toMatch(/```julia/);
    // agent-agnostic lever, but python (which does not exhibit the silent-turn failure) never gets it
    const py = buildAgentPromptDetailed(ctx()).text;
    expect(py).not.toContain("EMIT CODE EVERY TURN");
  });

  // The OUTPUT instruction is language-correct; a CONTEXT block fenced ```python unconditionally
  // would show a julia agent its own Julia parent, its own Julia calibrations and the julia
  // reference solver all labelled `python`, and the agent mirrors the tag it is shown. An extractor
  // that requires a language-matched tag then finds none and returns the whole output with the
  // fence markers in it. Both halves are needed; this pins the inducement half.
  it("fences EVERY context block with the run's own tag, not a hardcoded python", () => {
    const full = {
      references: [{ code: "using WaterLily\nsim = Simulation(...)", source: "waterlily.jl", notes: "n" }],
      calibrations: [{ id: "c1", code: "function fit(t)\n    return \"k\"\nend", findings: "f" }],
      bestSimulation: {
        id: "d-s001", runCode: "function rollout(w, s, dt, n)\n    return w\nend", metrics: {},
      },
    } as never;
    const jl = buildAgentPromptDetailed(ctx({ language: "julia", ...(full as object) }) as never).text;
    // Every one of the three context blocks is present…
    expect(jl).toContain("using WaterLily\nsim = Simulation(...)");
    expect(jl).toContain("function fit(t)");
    expect(jl).toContain("function rollout(w, s, dt, n)");
    // …and NOT ONE of them is labelled python. This is the whole assertion: a julia prompt must not
    // contain the string "```python" anywhere, in any section.
    expect(jl).not.toContain("```python");
    expect(jl).toContain("```julia");

    // The python path is unchanged — same blocks, python tag, no julia tag anywhere.
    const py = buildAgentPromptDetailed(ctx({
      references: [{ code: "import numpy", source: "ref.py", notes: "n" }],
      calibrations: [{ id: "c1", code: "def fit(t): pass", findings: "f" }],
      bestSimulation: { id: "d-s001", runCode: "def rollout(w, s, dt, n):\n    return w", metrics: {} },
    } as never) as never).text;
    expect(py).toContain("```python");
    expect(py).not.toContain("```julia");
  });

  // A julia prompt carries no PYTHON solver menu, PYTHON import inventory or PYTHON fitting-tool
  // menu: that would be advice for libraries the Julia child cannot load, re-sent every iteration.
  // The julia profile owns julia-appropriate content in their place. This is the explicit negative: no python package name
  // may appear on a julia prompt, in any section.
  it("names NO python package anywhere on the julia path", () => {
    const jl = buildAgentPromptDetailed(ctx({ language: "julia" }), {
      availableLibs: ["numpy", "scipy", "torch"],
      juliaLibs: { available: ["WaterLily"], unavailable: ["Trixi"] },
    }).text;
    for (const name of [
      "solve_ivp", "scipy.integrate", "scipy.sparse", "scipy.fft", "scipy.optimize", "py-pde",
      "pyClaw", "clawpack", "dedalus", "jax-cfd", "diffrax", "pysindy", "pysr", "optuna",
      "Always available (default to these)",          // the python solver menu's own line
      "Verified importable in THIS env",              // the python import inventory
      "Fitting tools for `fit`",                      // the python calibration menu's heading
    ]) {
      expect(jl).not.toContain(name);
    }
    // The ONE surviving mention of the python ecosystem is the override DISOWNING it, which is the
    // point: the contract's `def`/np.ndarray spelling is python-shaped on every path.
    expect(jl).toContain("references below are for the PYTHON path");
  });

  it("reminds the julia agent to load stdlib modules (UndefVarError → no rollout) — julia-only", () => {
    const jl = buildAgentPromptDetailed(ctx({ language: "julia" })).text;
    expect(jl).toContain("using LinearAlgebra");
    expect(jl).toContain("using Statistics");
    expect(jl).toMatch(/UndefVarError/);
    const py = buildAgentPromptDetailed(ctx()).text;
    expect(py).not.toContain("using LinearAlgebra"); // python has these globally; the reminder is julia-only
  });
});

describe("buildAgentPromptDetailed — probed Julia package advertisement", () => {
  // The hard-coded claim this replaces ("Trixi/Gridap/XCALibre are precompiled + verified importable
  // in THIS eval sandbox") had no probe behind it; where it was false, attempts died at `using`. The
  // negative list is load-bearing.
  const probe = {
    available: ["WaterLily", "FFTW", "LinearAlgebra"],
    unavailable: ["Trixi", "Gridap", "XCALibre"],
    project: "/depot/cfd",
    depot: "/depot",
  };

  it("names what loads AND what explicitly does not, and never claims the absent ones are verified", () => {
    const jl = buildAgentPromptDetailed(ctx({ language: "julia" }), { juliaLibs: probe }).text;
    expect(jl).toContain("PROBED as loadable");
    expect(jl).toContain("`WaterLily` — BDIM immersed-boundary incompressible Navier–Stokes");
    expect(jl).toContain("NOT AVAILABLE here");
    for (const absent of probe.unavailable) expect(jl).toContain(`\`${absent}\``);
    // ... and no absent package may appear in the advertised (available) list itself.
    const advertised = jl.slice(jl.indexOf("PROBED as loadable"), jl.indexOf("NOT AVAILABLE here"));
    for (const absent of probe.unavailable) expect(advertised).not.toContain(absent);
    expect(jl).toContain("scores NOTHING");
    expect(jl).toContain("not probed");    // the unprobed-set instruction
  });

  it("stays silent about the sandbox identity in the prompt (that detail belongs in the skill chapter)", () => {
    const jl = buildAgentPromptDetailed(ctx({ language: "julia" }), { juliaLibs: probe }).text;
    expect(jl).not.toContain("/depot/cfd");
  });

  it("handles an all-absent probe without advertising a solver that is not there", () => {
    const jl = buildAgentPromptDetailed(ctx({ language: "julia" }), {
      juliaLibs: { available: [], unavailable: ["WaterLily", "Trixi"] },
    }).text;
    expect(jl).toContain("No curated Julia solver package loads");
    expect(jl).toContain("NOT AVAILABLE here");
    expect(jl).not.toContain("PROBED as loadable");
  });

  it("falls back to naming the packages UNVERIFIED when the probe did not run", () => {
    // An empty/failed probe must not assert that nothing is available (that would strand a julia run
    // in an env we simply failed to inspect) — but it must not repeat the verified claim either.
    for (const opts of [{}, { juliaLibs: { available: [], unavailable: [] } }]) {
      const jl = buildAgentPromptDetailed(ctx({ language: "julia" }), opts).text;
      expect(jl).toContain("NOT verified for this run");
      expect(jl).toContain("WaterLily");
      expect(jl).toContain("Trixi");
      expect(jl).not.toContain("NOT AVAILABLE here");
    }
  });

  it("is julia-only — a python run renders no Julia package advertisement at all", () => {
    const py = buildAgentPromptDetailed(ctx(), { juliaLibs: probe }).text;
    expect(py).not.toContain("WaterLily");
    expect(py).not.toContain("NOT AVAILABLE here");
  });
});

describe("buildAgentPromptDetailed — the dataset's interface contract", () => {
  it("is stated verbatim after the goal and directives and before the rubric", () => {
    const p = buildAgentPromptDetailed(ctx({
      promptContract: CONTRACT,
      rubric: { components: ["advection"], cheatSignatures: [], notes: "" },
    })).text;
    expect(p).toContain(`${CONTRACT}\n`);
    expect(p.indexOf(CONTRACT)).toBeGreaterThan(p.indexOf("## Dataset description"));
    expect(p.indexOf(CONTRACT)).toBeLessThan(p.indexOf("must contain (rubric)"));
  });

  it("is absent when the dataset declares none", () => {
    expect(buildAgentPromptDetailed(ctx()).text).not.toContain("Staged-axis contract");
  });
});

describe("the dataset development log in the generation prompt", () => {
  const LOG = "## Log\n- s001 froze at dt=0.01\n- next: implicit stepping";

  it("renders when present, labelled as the development log", () => {
    const p = buildAgentPromptDetailed(ctx({ datasetNotes: LOG })).text;
    expect(p).toContain("Development log for this problem");
    expect(p).toContain("s001 froze at dt=0.01");
    expect(p).toContain("Read it before you decide what to change");
  });

  it("renders NOTHING when the log is absent or blank", () => {
    for (const notes of [undefined, null, "", "   \n "]) {
      const p = buildAgentPromptDetailed(ctx({ datasetNotes: notes })).text;
      expect(p).not.toContain("Development log for this problem");
    }
  });

  it("sits ABOVE the discovered/dead-end lists it is the narrative for", () => {
    const p = buildAgentPromptDetailed(ctx({
      datasetNotes: LOG, discovered: ["the channels are anti-correlated"], deadEnds: ["pure advection"],
    })).text;
    expect(p.indexOf("Development log for this problem"))
      .toBeLessThan(p.indexOf("What we've discovered about this dataset"));
  });

});

/** The automatic profile of a dataset with the given spatial shape, optionally with a card layout. */
const profileOf = (spatialShape: number[], layout?: string) => ({
  protocol: "autosim.observation/v1" as const, status: "complete" as const, datasetId: "d",
  toolName: "profile" as const, toolVersion: "observation-profile/4", scope: "train" as const,
  parameters: {},
  measurements: {
    dimensions: { spatialShape, spatialRank: spatialShape.length, fieldCount: 1 },
    ...(layout ? { visual: { layout } } : {}),
  },
  summary: "fixture", applicability: { status: "valid" as const, reason: "fixture" },
  artifactRefs: [], provenance: {},
});

describe("buildAgentPromptDetailed — data without two spatial axes", () => {
  const stepOne = (p: string) => p.split("\n")[p.split("\n").indexOf(
    "## STEP 1 — inspect the train-only visual dataset observation (REQUIRED)") + 1];
  const SPATIAL_STEP_ONE =
    "Open `dataset_observation.png` with your image-viewing tool (for example `view_image` or an image-capable " +
    "Read tool) NOW, before writing code. It shows informative measured fields at several permitted training " +
    "frames plus a last-minus-first difference panel. Each row uses its own robust color scale, so compare " +
    "spatial pattern and motion within a row, not colors across rows. State one concrete visual observation " +
    "about spatial structure or evolution, then make the simulator account for it. Do not infer amplitude " +
    "relationships from unmatched row color scales.";

  it("keeps the STEP 1 text of the spatial card byte for byte", () => {
    for (const opts of [{}, { observationProfile: profileOf([8, 6]) }, { observationProfile: profileOf([64]) }]) {
      const p = buildAgentPromptDetailed(ctx(), { observationImage: "dataset_observation.png", ...opts }).text;
      expect(stepOne(p)).toBe(SPATIAL_STEP_ONE);
    }
  });

  it("describes the line card of a time series in STEP 1, without the spatial card's wording", () => {
    for (const shape of [[], [1, 1]]) {
      const p = buildAgentPromptDetailed(ctx(), {
        observationImage: "dataset_observation.png", observationProfile: profileOf(shape, "time series"),
      }).text;
      const line = stepOne(p)!;
      expect(line).toContain("over all its stored frames");
      expect(line).toContain("x[t+1] - x[t]");
      expect(line).not.toContain("last-minus-first");
      expect(line).not.toContain("spatial");
    }
  });

  const contract = (p: string) => p.slice(p.indexOf("## rollout contract"), p.indexOf("You OWN the time loop"));
  const trainRecord = (p: string) => p.split("\n").find((l) => l.startsWith("`train` is a list of"));

  it("writes the contract shapes for the dataset's spatial rank", () => {
    const rank0 = buildAgentPromptDetailed(ctx(), { observationProfile: profileOf([]) }).text;
    expect(contract(rank0)).toContain("# initial_window: [T, F]  (T observed frames");
    expect(contract(rank0)).toContain("# returns:        [n_steps, F_dynamic]  the predicted trajectory");
    expect(contract(rank0)).toContain("This dataset has no spatial axes: every array has the shapes above");
    expect(contract(rank0).split("\n").filter((l) => l.trimStart().startsWith("#")).join("\n")).not.toContain("LX");
    expect(trainRecord(rank0)).toBe('`train` is a list of {"data_in":[T,F], "data_out":[R,F], "scalars":[S], "dt":float}');

    const rank1 = buildAgentPromptDetailed(ctx(), { observationProfile: profileOf([1]) }).text;
    expect(contract(rank1)).toContain("# initial_window: [T, LX, F]  (T observed frames");
    expect(contract(rank1)).toContain("# returns:        [n_steps, LX, F_dynamic]  the predicted trajectory");
    expect(contract(rank1)).toContain("This dataset has one spatial axis (LX):");
    expect(trainRecord(rank1)).toContain('{"data_in":[T,LX,F], "data_out":[R,LX,F]');

    const rank3 = buildAgentPromptDetailed(ctx(), { observationProfile: profileOf([4, 4, 4]) }).text;
    expect(contract(rank3)).toContain("# initial_window: [T, LX, LY, LZ, F]");
    expect(contract(rank3)).toContain("three spatial axes (LX, LY, LZ)");
  });

  it("keeps the two-axis contract byte for byte, with or without a profile", () => {
    const none = buildAgentPromptDetailed(ctx()).text;
    const rank2 = buildAgentPromptDetailed(ctx(), { observationProfile: profileOf([8, 6]) }).text;
    expect(contract(rank2)).toBe(contract(none));
    expect(trainRecord(rank2)).toBe(trainRecord(none));
    expect(contract(none)).toContain("# initial_window: [T, LX, LY, F]  (T observed frames; the last is the most recent)\n");
    expect(contract(none)).toContain("# returns:        [n_steps, LX, LY, F_dynamic]  the predicted trajectory\n\n");
    expect(contract(none)).not.toContain("This dataset has");
    expect(trainRecord(none)).toBe(
      '`train` is a list of {"data_in":[T,LX,LY,F], "data_out":[R,LX,LY,F], "scalars":[S], "dt":float}');
  });

  it("names the static-field shape and the Julia indices for the rank", () => {
    const statics = buildAgentPromptDetailed(
      ctx({ staticFieldsEnabled: true, staticFieldNames: ["depth"] }), { observationProfile: profileOf([]) },
    ).text;
    expect(contract(statics)).toContain("# static_fields:  [F_static] ordered channels [depth];");
    const julia = (shape: number[]) => buildAgentPromptDetailed(
      ctx({ language: "julia" }), { observationProfile: profileOf(shape) },
    ).text;
    expect(julia([])).toContain("`[T, F]` is `w[t, f]`, not transposed");
    expect(julia([12])).toContain("`[T, LX, F]` is `w[t, x, f]`, not transposed");
    expect(julia([8, 6])).toContain("`[T, LX, LY, F]` is `w[t, x, y, f]`, not transposed");
  });
});

describe("parent diagnostics when call 3 replaced simulations.notes", () => {
  it("prefers parentDiagnostics over notes even without a diagnostics: marker", () => {
    const parent = {
      id: "ds-s002",
      runCode: "def rollout(): pass",
      notes: "Narrative summary from call 3.",
      metrics: { valRmse: 0.2 },
    } as never;
    const p = buildAgentPromptDetailed(ctx({
      bestSimulation: parent,
      parentDiagnostics: "worst field: temp (rmse 0.2)",
    })).text;
    expect(p).toContain("diagnostics — worst field: temp (rmse 0.2)");

    const withLegacy = {
      id: "ds-s002",
      runCode: "def rollout(): pass",
      notes: "v0 | diagnostics: stale note diag",
      metrics: { valRmse: 0.2 },
    } as never;
    const preferred = buildAgentPromptDetailed(ctx({
      bestSimulation: withLegacy,
      parentDiagnostics: "fresh analysis diag",
    })).text;
    expect(preferred).toContain("diagnostics — fresh analysis diag");
    expect(preferred).not.toContain("stale note diag");
  });

  it("falls back to notes.split('diagnostics:') when parentDiagnostics is absent", () => {
    const parent = {
      id: "ds-s002",
      runCode: "def rollout(): pass",
      notes: "v0 | diagnostics: legacy diag",
      metrics: { valRmse: 0.2 },
    } as never;
    const p = buildAgentPromptDetailed(ctx({ bestSimulation: parent })).text;
    expect(p).toContain("diagnostics — legacy diag");
  });
});
