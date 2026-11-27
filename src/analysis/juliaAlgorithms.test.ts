// Algorithm reachability: a package that LOADS is not an algorithm you can CALL.
//
// The measured failure this exists for: the curated Julia project
// exposes `SplitODEProblem` from `OrdinaryDiffEq` — the idiomatic way to state a stiff semi-implicit
// PDE — while every IMEX algorithm that solves one lives in `OrdinaryDiffEqBDF`, which is
// Manifest-only and not loadable. A candidate constructs the problem and dies at `solve`, and the
// package-level advertisement reads as if the formulation were supported. With the inline package
// list on by default, the steer and the trap compose.
//
// Every claim below is written so it CAN fail: the trap assertion is re-run on a probe where a split
// solver IS reachable, where the warning must disappear. A one-sided "the text contains the warning"
// test would pass just as well if the condition were hardcoded to true — which is precisely the
// hardcoded-snapshot failure this feature must not reintroduce.

import { describe, it, expect } from "vitest";

import { juliaAlgorithmFacts } from "./libraries.js";
import { buildAgentPromptDetailed } from "./prompt.js";
import { juliaAlgorithmLines } from "./languages/julia.js";
import { renderAgentSkill } from "./skill.js";
import type { JuliaLibraryReport } from "./libraries.js";
import type { AnalysisContext } from "./method.js";

/** The measured environment: OrdinaryDiffEq loads, exposes SplitODEProblem and
 *  the explicit/implicit integrators, and exposes NO IMEX algorithm. */
const TRAP_PROBE: JuliaLibraryReport = {
  available: ["OrdinaryDiffEq", "FFTW"],
  unavailable: ["Gridap"],
  symbols: {
    OrdinaryDiffEq: {
      available: ["ODEProblem", "SplitODEProblem", "Tsit5", "FBDF"],
      unavailable: ["SBDF2", "CNAB2", "KenCarp4", "ETDRK4", "TRBDF2"],
    },
  },
};

/** The same environment AFTER someone adds the missing package — the trap must vanish by itself. */
const FIXED_PROBE: JuliaLibraryReport = {
  available: ["OrdinaryDiffEq", "FFTW"],
  unavailable: ["Gridap"],
  symbols: {
    OrdinaryDiffEq: {
      available: ["ODEProblem", "SplitODEProblem", "Tsit5", "FBDF", "SBDF2"],
      unavailable: ["CNAB2", "KenCarp4", "ETDRK4", "TRBDF2"],
    },
  },
};

/** A data plane that reported no symbols at all — an older probe. Must read as UNPROBED. */
const UNPROBED_SYMBOLS: JuliaLibraryReport = {
  available: ["OrdinaryDiffEq"],
  unavailable: ["Gridap"],
};

const ctx = (over: Partial<AnalysisContext> = {}): AnalysisContext => ({
  datasetId: "d",
  description: null,
  agent: "a",
  bestSimulation: null,
  relatedSimulations: [],
  crossDatasetSimulations: [],
  deadEnds: [],
  iteration: 0,
  language: "julia",
  ...over,
});

describe("juliaAlgorithmFacts — reduce a probe to what is actually callable", () => {
  it("reports the trap when the problem type is constructible and no probed split solver is", () => {
    const f = juliaAlgorithmFacts(TRAP_PROBE);
    expect(f.probed).toBe(true);
    expect(f.splitProblemFrom).toEqual(["OrdinaryDiffEq"]);
    expect(f.splitSolversAvailable).toEqual([]);
    expect(f.splitSolversProbed).toContain("SBDF2");
    expect(f.splitTrap).toBe(true);
  });

  it("STOPS reporting it the moment one becomes reachable — no source edit needed", () => {
    const f = juliaAlgorithmFacts(FIXED_PROBE);
    expect(f.probed).toBe(true);
    expect(f.splitSolversAvailable).toEqual(["SBDF2"]);
    expect(f.splitTrap).toBe(false);
  });

  it("never infers the trap from SILENCE — an unprobed symbol half is not evidence of absence", () => {
    // The whole point: `available: [OrdinaryDiffEq]` with no symbol report says nothing about
    // SBDF2. Claiming the trap here would be a hardcoded snapshot with no probe behind it.
    const f = juliaAlgorithmFacts(UNPROBED_SYMBOLS);
    expect(f.probed).toBe(false);
    expect(f.splitTrap).toBe(false);
    expect(f.perPackage).toEqual([]);
    expect(juliaAlgorithmFacts(undefined).probed).toBe(false);
  });

  it("never reports the trap when the split solvers were not among the probed names", () => {
    // A curated symbol list that asks only about problem types would otherwise make every
    // split solver look 'missing' by never having asked.
    const partial: JuliaLibraryReport = {
      available: ["SciMLBase"], unavailable: [],
      symbols: { SciMLBase: { available: ["SplitODEProblem"], unavailable: ["FunctionOperator"] } },
    };
    const f = juliaAlgorithmFacts(partial);
    expect(f.probed).toBe(true);
    expect(f.splitProblemFrom).toEqual(["SciMLBase"]);
    expect(f.splitSolversProbed).toEqual([]);   // nothing was asked...
    expect(f.splitTrap).toBe(false);            // ...so nothing is claimed
  });

  it("ignores symbols reported for a package that did not load", () => {
    const stale: JuliaLibraryReport = {
      available: [], unavailable: ["OrdinaryDiffEq"],
      symbols: { OrdinaryDiffEq: { available: ["SplitODEProblem"], unavailable: ["SBDF2"] } },
    };
    expect(juliaAlgorithmFacts(stale).probed).toBe(false);
  });
});

describe("the prompt render", () => {
  it("names the reachable and the unreachable algorithms, and the trap, from the probe", () => {
    const lines = juliaAlgorithmLines(TRAP_PROBE).join("\n");
    expect(lines).toContain("a package that loads is not an algorithm you can call");
    expect(lines).toContain("`Tsit5`");
    expect(lines).toContain("NOT reachable");
    expect(lines).toContain("`SBDF2`");
    expect(lines).toContain("`SplitODEProblem` is CONSTRUCTIBLE here but NO solver for it is");
    expect(lines).toContain("throws at `solve`");
  });

  it("drops the trap paragraph on the fixed environment while keeping the inventory", () => {
    const lines = juliaAlgorithmLines(FIXED_PROBE).join("\n");
    expect(lines).toContain("`SBDF2`");                                    // still listed...
    expect(lines).not.toContain("CONSTRUCTIBLE here but NO solver");       // ...but not as a trap
  });

  it("renders NOTHING at all when the symbol half did not run", () => {
    expect(juliaAlgorithmLines(UNPROBED_SYMBOLS)).toEqual([]);
    expect(juliaAlgorithmLines(undefined)).toEqual([]);
  });

  it("reaches the delivered julia prompt, and only the julia one", () => {
    const p = buildAgentPromptDetailed(ctx(), { juliaLibs: TRAP_PROBE }).text;
    expect(p).toContain("`SplitODEProblem` is CONSTRUCTIBLE here but NO solver for it is");
    // Falsification: the python prompt must not carry a Julia algorithm claim.
    const py = buildAgentPromptDetailed(ctx({ language: "python" }), { juliaLibs: TRAP_PROBE }).text;
    expect(py).not.toContain("CONSTRUCTIBLE here but NO solver");
    // Falsification: same prompt, fixed environment, no warning.
    expect(buildAgentPromptDetailed(ctx(), { juliaLibs: FIXED_PROBE }).text)
      .not.toContain("CONSTRUCTIBLE here but NO solver");
  });
});

describe("the skill's environment.md render", () => {
  // This FILE carries the inventory beside the prompt body, so the trap has to be here too.
  const skill = (probe: JuliaLibraryReport | undefined) =>
    renderAgentSkill({ language: "julia", juliaLibs: probe })
      .files.find((f) => f.name.endsWith("environment.md"))!.content;

  it("carries the algorithm reachability and the trap", () => {
    const env = skill(TRAP_PROBE);
    expect(env).toContain("Algorithms inside those packages");
    expect(env).toContain("`Tsit5`");
    expect(env).toContain("NOT reachable");
    expect(env).toContain("`SplitODEProblem` is CONSTRUCTIBLE here but NO solver for it is");
  });

  it("drops the trap on the fixed environment and says nothing when unprobed", () => {
    expect(skill(FIXED_PROBE)).not.toContain("CONSTRUCTIBLE here but NO solver");
    expect(skill(UNPROBED_SYMBOLS)).not.toContain("Algorithms inside those packages");
    expect(skill(undefined)).not.toContain("Algorithms inside those packages");
  });
});
