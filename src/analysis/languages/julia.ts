// The JULIA prompt profile.
//
// It mixes in the shared blocks from `../promptCommon.ts` and adds Julia's own surfaces: the
// language override that redirects the Python-shaped contract, the PROBED package advertisement, the
// stdlib `using` reminder, the Python↔Julia marshalling facts and the emit-every-turn rule.

import { juliaAlgorithmFacts, JULIA_SPLIT_PROBLEM } from "../libraries.js";
import type { JuliaLibraryReport } from "../libraries.js";
import { fitWorkedExample } from "../fitExample.js";
import { contractAxes, profileSpatialRank } from "../promptCommon.js";
import type { LanguageProfile, LanguageRenderParams } from "./profile.js";

/** What each curated Julia package is FOR — one neutral capability line, never a
 *  "use X for this problem" steer (the agent chooses; the analysis classifies). Names not
 *  listed here still render, without a gloss. */
const JULIA_LIB_PURPOSE: Record<string, string> = {
  WaterLily: "BDIM immersed-boundary incompressible Navier–Stokes",
  Trixi: "high-order hyperbolic / discontinuous-Galerkin",
  Gridap: "finite elements",
  XCALibre: "finite-volume CFD",
  DifferentialEquations: "ODE/DAE/SDE time integration (stiff + explicit)",
  OrdinaryDiffEq: "the ODE integrators of DifferentialEquations, standalone",
  SciMLBase: "SciML problem/solution interfaces",
  StaticArrays: "fixed-size stack-allocated arrays",
  FFTW: "fft, ifft, rfft",
  LinearAlgebra: "norm, dot, mul!, ldiv!, I, factorize (stdlib)",
  Statistics: "mean, std, var (stdlib)",
};

/** The Julia package advertisement, rendered FROM A PROBE of the eval sandbox rather than from a
 *  hard-coded snapshot. The negative list is the load-bearing half: an absent package throws at
 *  `using`, `rollout` never defines, and the attempt scores nothing — so a stale "verified
 *  importable" claim costs whole attempts. An unprobed run (no juliacall, probe failed) falls back to
 *  naming the packages WITHOUT claiming verification; the false certainty is what costs attempts, not
 *  the names. */
export function renderJuliaPackages(probe?: JuliaLibraryReport): string[] {
  const probed = Boolean(probe && (probe.available.length > 0 || probe.unavailable.length > 0));
  const wrap =
    "Wrap one as your `rollout` — build its Simulation/discretisation, step it, return the field " +
    "trajectory — the wrap-a-solver move, in Julia. Do NOT " +
    "shell out to Python (no `` run(`python …`) ``): Python is unavailable here and a backtick " +
    "command mis-parses; stay in native Julia.";
  if (!probed) {
    return [
      "**Julia CFD solvers commonly present in this eval sandbox — NOT verified for this run**: " +
      "`WaterLily` (BDIM immersed-boundary incompressible Navier–Stokes), `Trixi` (high-order " +
      "hyperbolic / discontinuous-Galerkin), `Gridap` (finite elements), `XCALibre` " +
      "(finite-volume CFD). The package probe did not run, so treat every one of these as " +
      "UNCONFIRMED: an absent package throws at `using` and your candidate scores nothing. " + wrap,
    ];
  }
  const lines: string[] = [];
  const available = probe!.available;
  const unavailable = probe!.unavailable;
  if (available.length > 0) {
    lines.push(
      "**Julia packages PROBED as loadable in THIS eval sandbox — `using` these rather than " +
      "hand-rolling or shelling to Python**:",
    );
    for (const name of available) {
      const purpose = JULIA_LIB_PURPOSE[name];
      lines.push(`- \`${name}\`${purpose ? ` — ${purpose}` : ""}`);
    }
    lines.push(wrap);
  } else {
    lines.push(
      "**No curated Julia solver package loads in THIS eval sandbox.** Write the scheme in native " +
      "Julia with the built-in arrays. Do NOT shell out to Python (no `` run(`python …`) ``): " +
      "Python is unavailable here and a backtick command mis-parses.",
    );
  }
  if (unavailable.length > 0) {
    lines.push(
      `**NOT AVAILABLE here — probed and failed to load: ${unavailable.map((n) => `\`${n}\``).join(", ")}.** ` +
      "A `using` of any of them throws at load, your `rollout` never defines, and the attempt " +
      "scores NOTHING. Do not reach for them and do not try to install them.",
    );
  }
  for (const line of juliaAlgorithmLines(probe)) lines.push(line);
  lines.push(
    "Any Julia package not named above was not probed — treat it as absent unless you guard the " +
    "`using` and fall back.",
  );
  return lines;
}

/** The algorithm half of the advertisement: a package that LOADS is not an algorithm you can CALL.
 *  Rendered only from what the probe measured — silent when the data plane did not report symbols,
 *  because "no algorithms reachable" inferred from silence is the same fabrication the package
 *  probe exists to prevent. The trap paragraph appears only where the probe FOUND it, and
 *  disappears by itself the moment the environment gains a split solver. */
export function juliaAlgorithmLines(probe?: JuliaLibraryReport): string[] {
  const facts = juliaAlgorithmFacts(probe);
  if (!facts.probed) return [];
  const lines: string[] = [
    "**Algorithms probed INSIDE those packages — a package that loads is not an algorithm you can " +
    "call.** Reachability was checked with `isdefined` in this same sandbox:",
  ];
  for (const pkg of facts.perPackage) {
    const yes = pkg.available.length > 0 ? pkg.available.map((s) => `\`${s}\``).join(", ") : "none of the probed names";
    const no = pkg.unavailable.length > 0
      ? ` — NOT reachable: ${pkg.unavailable.map((s) => `\`${s}\``).join(", ")}`
      : "";
    lines.push(`- \`${pkg.name}\`: ${yes}${no}`);
  }
  if (facts.splitTrap) {
    lines.push(
      `⚠️ **\`${JULIA_SPLIT_PROBLEM}\` is CONSTRUCTIBLE here but NO solver for it is** — ` +
      `${facts.splitSolversProbed.map((s) => `\`${s}\``).join(", ")} were all probed and none is ` +
      "reachable. A split / IMEX formulation therefore builds fine and then throws at `solve`, so " +
      "the attempt scores NOTHING. Use one of the integrators listed as reachable above, or write " +
      "the semi-implicit update by hand in native Julia.",
    );
  }
  lines.push(
    "A name not listed above was not probed — treat it as absent rather than assuming the package " +
    "exports it.",
  );
  return lines;
}

/** The Julia notes, rendered FIRST so they override the Python-shaped contract that follows.
 *
 *  Deliberately a redirect rather than a rewrite: the rollout contract, the physics goal and the
 *  calibration guidance are shared and stay in force; what this voids is the `def`/numpy/scipy
 *  wording and the Python library menu. */
function juliaHeader(p: LanguageRenderParams): string[] {
  const { opts, rolloutArgs } = p;
  const lines: string[] = [];
  // The array shape and its index names follow the dataset's spatial rank (`[T, LX, LY, F]` is
  // `w[t, x, y, f]`; LX, LY, LZ index as x, y, z and numbered axes as i1, i2, ...).
  const axes = contractAxes(profileSpatialRank(opts.observationProfile));
  const index = `w[${["t", ...axes.map((a) => (/^L[XYZ]$/.test(a) ? a.slice(1).toLowerCase() : `i${a.slice(1)}`)), "f"].join(", ")}]`;
  const shape = `[${["T", ...axes, "F"].join(", ")}]`;
  lines.push("## LANGUAGE: JULIA — write Julia, NOT Python");
  lines.push(
    "Write this simulation in the **Julia** language. Define `function rollout(" +
    rolloutArgs + ")` returning the trajectory, in Julia syntax (`function … end`, 1-based " +
    "indexing, `zeros(…)`, broadcasting). " +
    "For an inline choice write `simulation.jl`; for a capability choice put the Julia entry " +
    "point under `capability/` as declared by its manifest. " +
    "The `def`/numpy/scipy/library references below are for the PYTHON path — " +
    // No package is named here: a fixed name may not be installed in the eval environment, and a
    // suggestion a candidate cannot load is worse than none. The probed
    // inventory is the only thing that knows what is there.
    "IGNORE them and use Julia's own ecosystem: built-in arrays, plus whichever packages the " +
    "package list below reports as loadable here. Everything else — the rollout contract, the " +
    "physics goal, `fit()` — applies unchanged, just written in Julia.");
  // The advertisement is PROBED per run (`autosim_eval julia-libraries`), never hard-coded, and stated
  // NEUTRALLY: a factual capability line per package, no "use X for this problem" steer. Under the
  // skill the `environment.md` pointer is KEPT and the probed names render beside it, because
  // demoting the inventory to a pointer measurably stops agents reaching for the curated solvers.
  lines.push(
    "**Which Julia packages actually load in this eval sandbox is listed in " +
    "`autosim/references/environment.md`** — check it there before you `using` a CFD package; an " +
    "absent one throws at load and your `rollout` never defines. Do NOT shell out to Python (no " +
    "`` run(`python …`) ``): Python is unavailable here and a backtick command mis-parses; stay in " +
    "native Julia.");
  for (const line of renderJuliaPackages(opts.juliaLibs)) lines.push(line);
  // Julia stdlib `using` reminder: unlike Python, `norm`/`mean`/`fft` are not global, so a bare call
  // throws `UndefVarError` at first call and NO rollout is defined — which reads downstream as
  // "emitted nothing" rather than as a missing import.
  lines.push(
    "**Load Julia's standard-library modules explicitly** — unlike Python, `norm`, `mean`, `fft` are " +
    "NOT global; a bare call throws `UndefVarError` and your `rollout` never defines. Put the `using` " +
    "lines you need at the TOP of the file: `using LinearAlgebra` (norm, dot, mul!, ldiv!, I, factorize), " +
    "`using Statistics` (mean, std, var), `using FFTW` (fft, ifft, rfft). WaterLily/Trixi/Gridap re-export " +
    "much of this, but load `LinearAlgebra`/`Statistics` yourself whenever you call them directly.");
  // MARSHALLING FACTS, measured against the eval env's own juliacall. A marshalled python list
  // arrives as `PyList` and a numpy array as `PyArray`, both implementing Julia's AbstractArray
  // interface with `firstindex == 1`: the 1-based rule holds all the way in, an off-by-one raises a
  // loud `BoundsError` rather than returning the wrong data, and — the part an agent cannot guess —
  // PyArray PRESERVES the numpy dimension ORDER rather than reversing it. Stated because a wrong
  // guess on the dimension-order half is silent.
  lines.push(
    "**Indexing across the Python↔Julia boundary — 1-based, and the dimensions are NOT reversed.** " +
    "`initial_window` and the other array arguments arrive as `PyArray`, which implements Julia's " +
    `AbstractArray interface: index them \`w[1]\` / \`${index}\` with 1-based indices, use \`end\` ` +
    "for the last, and read `size(w)` in the SAME dimension order the contract states — " +
    `\`${shape}\` is \`${index}\`, not transposed. Indexing at 0 throws a \`BoundsError\`, so ` +
    "an off-by-one fails loudly rather than silently reading the wrong cell." +
    " The same holds for `fit`'s `train`: it is a 1-based vector, so `train[1]` IS the first " +
    "record, and each record is a dictionary you index by name (`s[\"data_in\"]`, `s[\"dt\"]`, " +
    "with `haskey` to test for an optional key). RETURN A `String` from `fit` — a String is " +
    "recorded verbatim as your findings, while any other type is stringified into a quoted " +
    "blob of its Julia repr.");
  // FORCE code emission every turn. On hard tasks the coding agent returns prose/analysis with NO
  // fenced block for most of the iteration budget; the framework scores ONLY emitted code, so a
  // codeless turn is a wasted iteration. Agent-agnostic — it only binds the silent case.
  lines.push(
    "**EMIT CODE EVERY TURN — this is mandatory, not optional.** Each iteration you MUST " +
    "emit one complete candidate artifact using the capability-search output contract below. " +
    "Even a small change, a partial solver, or a repeat of your last attempt is required — a turn that " +
    "returns only prose, a plan, or analysis with NO code is a WASTED iteration: the framework " +
    "scores nothing and you lose the turn. Do the thinking briefly, then always commit runnable code.");
  lines.push("");
  return lines;
}

export const juliaProfile: LanguageProfile = {
  id: "julia",
  displayName: "Julia",
  fenceTag: "julia",
  solutionFile: "simulation.jl",
  fitSignature: "function fit(train)",
  contractIntro: "a Julia `function`",
  capabilityImportPath: "`LOAD_PATH`",
  capabilityImportPhrase: "`using` a package laid out under it",
  rolloutSignature: (rolloutArgs) => `function rollout(${rolloutArgs})`,
  fitWorkedExample: () => fitWorkedExample(true),
  headerLines: juliaHeader,
  // NOTHING here. The Julia inventory is the PROBED package list in the header above, which is the
  // only statement of what loads in this sandbox; `opts.availableLibs` is the PYTHON import probe and
  // naming it on the julia path advertises libraries the Julia child cannot reach.
  inventoryLines: () => [],
};
