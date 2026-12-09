// The one runnable `fit(train)` example, shared by the in-prompt FIT_HOOK block and the skill tree's
// contract chapter so the two can never drift into describing different hooks.
//
// WHY IT EXISTS AT ALL. The other source of an example is `autosim calibration show <id>`, which
// requires a fit that has ALREADY run on that dataset. On a cold dataset there is nothing to show,
// so that example is unreachable exactly when a candidate most needs it. This one is inline and
// self-contained: a first fit never depends on a prior fit.
//
// WHAT IT DEMONSTRATES. Deliberately the shape THE RULE endorses — calibrate the named constants of
// a scheme you already derived from physics, never let the fit discover the scheme. A demonstration
// that regressed an update rule would contradict `FIT_LIBS` and `FIT_TRAP_BRIDGE` in the same
// prompt.
//
// Both languages are IMPLEMENTED here and the caller passes the RUN's language, so a Julia candidate
// is shown Julia and a Python candidate Python — that is what "both languages" means for this
// contract; no prompt carries both skeletons. Showing a Python
// agent a Julia hook teaches nothing it can use and costs tokens on every iteration.
//
// The Julia spelling is load-bearing: a Julia candidate shown only the Python spelling to copy
// writes a hook the parent-side detector does not see, and is scored on its unfitted fallback.

/** THE scoped fit rule. One sentence, identical in every surface.
 *
 *  It replaces three separate BLANKET warnings that between them outnumbered the fit encouragement
 *  4:1 in a prompt with the skill tree: `FIT_TRAP_BRIDGE`'s persistence-trap reconciliation, `FIT_LIBS`'s
 *  "do not let the fit discover the scheme … `rollout` must encode the dynamics BEFORE `fit` ever
 *  runs", and the skill contract chapter's copy of the same — which was the ONLY fit sentence an
 *  agent reading the skill tree saw. Each was defensible alone; together they read as "fitting is suspect",
 *  and agents authored far fewer hooks.
 *
 *  Exported as a CONSTANT rather than retyped so the prompt and the skill tree cannot drift into
 *  saying different things — drift between those two surfaces is the defect to avoid. */
export const FIT_SCOPE_RULE =
  "Fit constants and coefficients from `train`; do not fit the update rule to the metric.";

/** What the `fit(train)` hook covers. Stated everywhere the hook is described.
 *
 *  The hook is one place to fit. Nothing forbids deriving constants from the observed window inside
 *  `rollout`: the child sees that window by contract. Left implicit, "authored no hook"
 *  reads as "did not fit" in run summaries and in analyses built on them. */
export const FIT_FLAG_SEMANTICS =
  "The train-split `fit(train)` hook is one place to fit. Calibrating coefficients inside `rollout` "
  + "from the observed input window is ALWAYS legal: it is part of the rollout contract. "
  + "\"No `fit` hook\" therefore never means \"nothing was fitted\".";

/** A complete, runnable ~9-line `fit` that calibrates one named physical constant. */
export function fitWorkedExample(isJulia: boolean): string {
  return isJulia
    ? `    const _C = Dict{String,Float64}("nu" => 0.0)

    function fit(train)   # rollout already encodes u_t = nu*lap(u); fit supplies nu
        num = 0.0; den = 0.0
        for s in train
            u = s["data_in"][end, :, :, 1]
            d = (s["data_out"][1, :, :, 1] .- u) ./ s["dt"]
            L = circshift(u,(1,0))+circshift(u,(-1,0))+circshift(u,(0,1))+circshift(u,(0,-1))-4u
            num += sum(L .* d); den += sum(L .* L)
        end
        _C["nu"] = den > 0 ? num/den : 0.0
        return "nu=$(round(_C["nu"], sigdigits=4)) from lstsq of du/dt on lap(u)"
    end`
    : `    _C = {"nu": 0.0}

    def fit(train):   # rollout already encodes u_t = nu*lap(u); fit supplies nu
        import numpy as np
        num = den = 0.0
        for s in train:
            u = np.asarray(s["data_in"])[-1, ..., 0]
            d = (np.asarray(s["data_out"])[0, ..., 0] - u) / float(s["dt"])
            L = np.roll(u,1,0)+np.roll(u,-1,0)+np.roll(u,1,1)+np.roll(u,-1,1)-4*u
            num += float((L*d).sum()); den += float((L*L).sum())
        _C["nu"] = num/den if den > 0 else 0.0
        return f"nu={_C['nu']:.4g} from lstsq of du/dt on lap(u)"`;
}
