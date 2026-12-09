// The heuristic direction-judgment filler. A PURE function of the eval
// verdict (no LLM, no code inspection) that maps the already-computed facets to the
// MECHANICAL failure modes — frozen / blowup / on_track — and the change-level operator
// the next iteration should apply when building on this node. The JUDGMENT modes
// (wrong_bc / cheat_signature / recipe_gap) and new_branch/rewrite are rubric/LLM work;
// this heuristic leaves those `unknown`.
//
// Deterministic + unit-testable, in the style of `selection/criterion.ts`.

import type { EvalResponse } from "../protocol/evalProtocol.js";
import type { FailureMode, RecommendedOperator } from "../protocol/records.js";

/** dyn penalty at/above which a rollout counts as static (matches `describeBehavior`'s
 *  "static / near-frozen" cut and the freeze-cheat regime). */
const FROZEN_DYN = 0.8;
/** amplitude ratio (predicted/true temporal std) below which a rollout reads as frozen. */
const TVR_LO = 0.5;
/** |pred|/|true| growth over the rollout above which the scorer calls it UNSTABLE. */
const BLOWUP_STABILITY = 5;
/** fraction of ICs diverged by the terminal horizon that reads as a blow-up. */
const DIVERGED_FRAC = 0.5;

/** Does the code wrap a REAL solver (a "recipe"), vs a hand-rolled explicit stencil? Concrete
 *  solver tokens only — kept deterministic + regex-cheap so the filler stays heuristic (no code semantics).
 *  Drives guard C1: an unstable *real solver* is reined in (tune); an unstable hand-rolled scheme
 *  is told to wrap a solver (rewrite) rather than tuned in place.
 *
 *  PYTHON vocabulary. Unchanged, verbatim, and kept in its own regex so the julia half
 *  below cannot change python verdicts: it is case-insensitive (`BDF`/`bdf`) in a way the julia half
 *  must not be, and its verdicts are part of every analysis record already stored. */
const PY_RECIPE_RE =
  /\b(solve_ivp|solve_bvp|odeint|RK45|Radau|LSODA|BDF|dedalus|clawpack|pyclaw|jax_cfd|diffrax|scipy\.integrate|scipy\.sparse|findiff|py[_-]?pde)\b/i;

/** Julia solver packages, as spelled in a `using`/`import` line or a qualified access. */
const JL_SOLVER_PKG =
  "WaterLily|Trixi|Oceananigans|Gridap|Ferrite|ClimaCore|OrdinaryDiffEq|DifferentialEquations" +
  "|DiffEqBase|Sundials|MethodOfLines|LinearSolve|NonlinearSolve|IterativeSolvers|Krylov|SparseArrays";

/** JULIA vocabulary, ANCHORED TO CODE CONTEXT rather than to bare tokens.
 *
 *  Every token in the python regex is a python library or a SciPy method name, so with the python
 *  regex alone `hasRecipe` is false for every julia candidate and guard C1 runs INVERTED on both its
 *  branches: a blown-up WaterLily solver is told to abandon and rewrite, and a frozen one is told to
 *  ADD components rather than remove the suppressor.
 *
 *  The anchoring is load-bearing. A bare-token list also fires on PYTHON candidates that name "the
 *  WaterLily.jl reference recipe" in a header comment, discuss the "Krylov subspace" of a Takens
 *  embedding, or mention `AutoBody`, so it would change python verdicts while fixing julia. With
 *  this form no python verdict changes.
 *
 *  Hence: a package counts only when brought into scope or accessed (`WaterLily.sim_step!` — but NOT
 *  `WaterLily.jl`, which is how prose spells it), and every solver entry point counts only as a CALL.
 *  Case-SENSITIVE, because julia identifiers are and a case-folded `\bsimulation\s*\(` would match
 *  ordinary python. `FFTW` is ABSENT although julia candidates use it often: it is a transform
 *  library, not a solver, and `numpy.fft` is likewise not in the python vocabulary; including it
 *  would make the two languages measure different things. The list follows what candidates
 *  actually use; `Trixi`/`Gridap`/`ODEProblem` are kept as distinctive names that cannot
 *  false-positive. */
const JL_RECIPE_RE = new RegExp(
  [
    `^[ \\t]*(?:using|import)[^\\n]*\\b(?:${JL_SOLVER_PKG})\\b`,
    `\\b(?:${JL_SOLVER_PKG})\\.(?!jl\\b)[A-Za-z_]`,
    "\\b(?:ODEProblem|SplitODEProblem|SteadyStateProblem|AutoBody|Tsit5|Rodas\\d\\w*|KenCarp\\d\\w*"
      + "|CVODE_\\w+|QNDF|FBDF)\\s*\\(",
    "\\b(?:sim_step!|mom_step!|solve!|step!|ldiv!|lu!|cholesky!|factorize)\\s*\\(",
    // WaterLily's own entry points. Generic-looking, but they do not occur in python candidates, and
    // they are the most common real-solver construction in julia candidates.
    "\\b(?:Simulation|Flow)\\s*\\(",
  ].join("|"),
  "m",
);

function hasRecipe(runCode: string | undefined): boolean {
  return typeof runCode === "string" && (PY_RECIPE_RE.test(runCode) || JL_RECIPE_RE.test(runCode));
}

interface DirectionDiagnosis {
  failureMode: FailureMode;
  recommendedOperator: RecommendedOperator;
}

/** Heuristic direction-judgment from the stored facets (+ optional code for the recipe check).
 *  Precedence: non-runnable → blowup → frozen → on_track → unknown (when no facet is informative). */
export function diagnoseDirection(ev: EvalResponse, runCode?: string): DirectionDiagnosis {
  // Didn't produce comparable output: not a developable direction as-is — it needs a rewrite,
  // not a tweak. (Rarely stored — only reachable under mc=none, which admits non-runnable sims.)
  if (!ev.ran || !ev.shapeOk) return { failureMode: "unknown", recommendedOperator: "rewrite" };

  const dyn = ev.valDynamicsPenalty;
  const stability = ev.errorTrace?.stability ?? null;
  // The selection-horizon amplitude ratio (min over scored fields).
  const tvrMin = ev.tempVarRatioMin;
  const divergedFrac = ev.terminalDivergedFrac;

  // BLOW-UP — the rollout is diverging/exploding. GUARD C1 (probe-validated): an
  // unstable-but-real SOLVER should be REINED IN, not abandoned — agents wrongly abandon these
  // 5/6 without the nudge. So blowup + a recipe → `tune` (smaller step / implicit / clamp). A
  // blown-up HAND-ROLLED scheme (no solver) instead wants to wrap a real solver → `rewrite`.
  // When code is unavailable, default to `tune` (conservative: don't abandon a possible solver).
  const blewUp =
    !ev.finite ||
    (stability !== null && Number.isFinite(stability) && stability > BLOWUP_STABILITY) ||
    (divergedFrac !== null && divergedFrac > DIVERGED_FRAC);
  if (blewUp) {
    const op: RecommendedOperator = runCode !== undefined && !hasRecipe(runCode) ? "rewrite" : "tune";
    return { failureMode: "blowup", recommendedOperator: op };
  }

  // FROZEN — static / near-frozen field. Under the developmental redesign a frozen field with NO
  // solver is a VALID base that genuinely LACKS dynamics → ADD_COMPONENT (add them), not abandonment.
  // But a frozen field that ALREADY wraps a real solver is a different animal: the dynamics are
  // there and something is SUPPRESSING them — an over-damping term, a fitted decay constant that
  // froze the model (a decaying residual), or a replay/persistence term bolted onto an
  // otherwise-honest integrator. Telling it to ADD more is the "always add_component" trap, which
  // makes a correct DELETION go against the recommendation; the honest move is to REMOVE the
  // suppressor. Conservative by construction — it only overrides when a
  // real solver is present (`hasRecipe`), so a genuinely under-built v0 still gets `add_component`,
  // and it needs the CODE (undefined runCode → hasRecipe false → add_component, the prior behavior).
  const frozen =
    (typeof dyn === "number" && dyn >= FROZEN_DYN) ||
    (tvrMin !== null && tvrMin < TVR_LO);
  if (frozen) {
    const op: RecommendedOperator = hasRecipe(runCode) ? "remove_component" : "add_component";
    return { failureMode: "frozen", recommendedOperator: op };
  }

  // ON-TRACK — finite, stable, evolving in-band. The direction is right; keep complexifying it.
  const evolving = typeof dyn === "number" && dyn < FROZEN_DYN;
  if (evolving) return { failureMode: "on_track", recommendedOperator: "add_component" };

  // No informative facet (all null) — leave it for the judgment layer.
  return { failureMode: "unknown", recommendedOperator: "unknown" };
}
