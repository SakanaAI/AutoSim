// Library usage in the prompt: the probed package lists in the prompt body, the library-adoption
// hatch, and the `# ADOPT:` declaration parsing.

import { describe, it, expect } from "vitest";

import { buildAgentPromptDetailed } from "./prompt.js";
import { renderJuliaPackages } from "./languages/julia.js";
import { adoptionVerdict, loadsPackage, parseAdoptDeclaration, ADOPTION_SOURCE_BYTES } from "./libraryAdoption.js";
import type { AnalysisContext } from "./method.js";
import type { JuliaLibraryReport } from "./libraries.js";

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

const JULIA_PROBE: JuliaLibraryReport = {
  available: ["WaterLily", "Trixi", "OrdinaryDiffEq", "LinearAlgebra"],
  unavailable: ["Gridap"],
};

describe("the probed julia list in the prompt body", () => {
  const base = { juliaLibs: JULIA_PROBE };
  const julia = ctx({ language: "julia" });

  it("the environment.md pointer is KEPT and the probed available + unavailable names are added", () => {
    const p = buildAgentPromptDetailed(julia, base).text;
    expect(p).toContain("autosim/references/environment.md");      // additive, not a replacement
    expect(p).toContain("PROBED as loadable in THIS eval sandbox");
    expect(p).toContain("`WaterLily`");
    expect(p).toContain("`OrdinaryDiffEq`");
    // The negative half is the load-bearing one (attempts are lost to advertised-but-absent
    // packages) and must survive the skill tree.
    expect(p).toContain("NOT AVAILABLE here");
    expect(p).toContain("`Gridap`");
  });

  it("renders EXACTLY what the inline path renders without the skill tree", () => {
    const p = buildAgentPromptDetailed(julia, base).text;
    for (const line of renderJuliaPackages(JULIA_PROBE)) expect(p).toContain(line);
  });

});

describe("the probed python list in the prompt body", () => {
  // The skill tree does the same thing to python as to julia: `## Solver choice` keeps
  // the "FIRST WRAP a real solver" steer and moves the inventory behind
  // `autosim/references/environment.md`. So the python agent reads "spectral or grid PDEs → dedalus"
  // with nothing adjacent saying whether dedalus loads, and it may not.
  const py = ctx();
  const libs = ["numpy", "scipy", "jax", "diffrax"];

  it("skill tree delivered: the probed python list is in the prompt body", () => {
    const p = buildAgentPromptDetailed(py, { availableLibs: libs }).text;
    expect(p).toContain("Verified importable in THIS env: numpy, scipy, jax, diffrax");
    expect(p).toContain("autosim/references/environment.md");   // the skill pointer is KEPT
  });

  it("the inline path without the skill tree renders the list too", () => {
    expect(buildAgentPromptDetailed(py, { availableLibs: libs }).text).toContain("Verified importable in THIS env");
  });

  it("a JULIA run never gets the python list added — the prompt disowns it there", () => {
    // The julia language override says the numpy/scipy references "are for the PYTHON path — IGNORE
    // them"; adding a python inventory under the skill would be noise the prompt already disowned.
    const jl = ctx({ language: "julia" });
    const p = buildAgentPromptDetailed(jl, { availableLibs: libs, juliaLibs: JULIA_PROBE }).text;
    expect(p).not.toContain("Verified importable in THIS env");
    expect(p).toContain("PROBED as loadable in THIS eval sandbox");   // the JULIA list is there
  });
});

describe("the library-adoption hatch (prompt half)", () => {
  const building = ctx({ stepMode: "build" });

  it("adoption is named as ONE sanctioned increment, with the declaration and the once-per-lineage bound", () => {
    const p = buildAgentPromptDetailed(building).text;
    expect(p).toContain("ADOPTING A SOLVER LIBRARY counts as ONE increment");
    expect(p).toContain("# ADOPT: <Package>");
    expect(p).toContain("exempt from the workbench source byte cap");
    expect(p).toContain("ONCE");
    // It must not become a licence to rewrite freely: the base rule is still there.
    expect(p).toContain("do NOT rewrite the whole simulator each iteration");
  });

  it("names the lineages that have already spent it — and says nothing when none have", () => {
    const spent = buildAgentPromptDetailed(
      ctx({ stepMode: "build", adoptionSpentParents: new Set(["d-s004", "d-s002"]) }),
    ).text;
    expect(spent).toContain("Already adopted");
    expect(spent).toContain("`d-s002`, `d-s004`");   // sorted, so the prompt is deterministic
    expect(buildAgentPromptDetailed(building).text).not.toContain("Already adopted");
  });

  it("renders nothing outside a `build` step (v0 has no parent to keep or discard)", () => {
    expect(buildAgentPromptDetailed(ctx({ stepMode: "v0" })).text).not.toContain("ADOPTING A SOLVER LIBRARY");
  });
});

describe("# ADOPT: declaration parsing", () => {
  const julia = (header: string, body = "using WaterLily\nfunction rollout(w, s, dt, n) end\n") =>
    `${header}${body}`;

  it("reads the declaration from the leading comment header, beside # PARENT:", () => {
    expect(parseAdoptDeclaration(julia("# PARENT: d-s003\n# ADOPT: WaterLily\n")).pkg).toBe("WaterLily");
  });

  it("stops at the first code line — a declaration inside an embedded parent program is not fresh", () => {
    const code = "function rollout(w, s, dt, n) end\n# ADOPT: WaterLily\n";
    expect(parseAdoptDeclaration(code).pkg).toBeNull();
  });

  it("reports a declaration-shaped line that misses the contract rather than silently ignoring it", () => {
    const bad = parseAdoptDeclaration("# adopt WaterLily please\nusing WaterLily\n");
    expect(bad.pkg).toBeNull();
    expect(bad.malformed).toEqual(["# adopt WaterLily please"]);
  });

  it("sees a real `using`/`import` and does not count the declaration comment as one", () => {
    expect(loadsPackage("# ADOPT: WaterLily\nusing WaterLily\n", "WaterLily")).toBe(true);
    expect(loadsPackage("using LinearAlgebra, WaterLily\n", "WaterLily")).toBe(true);
    expect(loadsPackage("using OrdinaryDiffEq: Tsit5\n", "OrdinaryDiffEq")).toBe(true);
    expect(loadsPackage("from scipy.integrate import solve_ivp\n", "scipy")).toBe(true);
    expect(loadsPackage("import numpy as np\n", "numpy")).toBe(true);
    // The header alone is a claim, not a load.
    expect(loadsPackage("# ADOPT: WaterLily\nfunction rollout() end\n", "WaterLily")).toBe(false);
  });
});

describe("adoption verdict (what earns the byte-cap exemption)", () => {
  const source = "# PARENT: d-s003\n# ADOPT: WaterLily\nusing WaterLily\n";
  const hatch = { spentParents: new Set(["d-s009"]) };

  it("grants the exemption for a declared package the source actually loads", () => {
    expect(adoptionVerdict(source, ["d-s003"], hatch)).toEqual({ exempt: true, pkg: "WaterLily" });
  });

  it("refuses a marker pasted onto a program that never loads it (not a cap bypass)", () => {
    expect(adoptionVerdict("# ADOPT: WaterLily\nfunction rollout() end\n", ["d-s003"], hatch))
      .toEqual({ exempt: false, reason: "not_loaded", pkg: "WaterLily" });
  });

  it("refuses when the declared parent's lineage has already spent the increment", () => {
    expect(adoptionVerdict(source, ["d-s009"], hatch))
      .toEqual({ exempt: false, reason: "spent", pkg: "WaterLily" });
  });

  it("is still bounded: the exemption has a ceiling of its own", () => {
    const huge = source + "#".repeat(ADOPTION_SOURCE_BYTES);
    expect(adoptionVerdict(huge, ["d-s003"], hatch))
      .toEqual({ exempt: false, reason: "over_ceiling", pkg: "WaterLily" });
  });
});
