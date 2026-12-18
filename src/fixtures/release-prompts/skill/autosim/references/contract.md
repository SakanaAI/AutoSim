# The candidate contract

## Signature

```python
def rollout(initial_window, scalars, dt, n_steps):
    # initial_window: [T, LX, LY, F]  T observed frames; the last index is the most recent.
    #                 LX, LY are POSITIONAL array axes, NOT physical x/y — the physical mapping
    #                 is dataset-specific and is stated in your prompt where it matters.
    # scalars:        [S]     per-trajectory constants
    # dt:             float   the stored-frame time interval
    # n_steps:        int     how many future frames to produce
    # returns:        [n_steps, LX, LY, F_dynamic]  the predicted trajectory
```

You OWN the time loop. Wrap a real solver or write the scheme yourself, then emit the state at
`t0 + k·dt` for `k = 1..n_steps`.

## Time semantics — the #1 cause of silent blow-ups

`dt` is the spacing between consecutive OUTPUT frames, in the DATASET's native time units. It is
NOT your solver's internal step. An explicit integrator MUST SUBDIVIDE `dt` internally to satisfy
its CFL limit (choose the internal step from max|u|, the grid spacing and the viscosity; take as
many substeps as needed), then emit ONLY at the `dt` cadence. If your solver works in a
dimensionless time (e.g. tU/L), YOU must map `dt` into that unit from `scalars` and the geometry
in the window. A wrong dt→time scale on a marginally stable solver is a CFL blow-up, not a small
error.

## The `fit` hook

Fitting is ENABLED this run. `fit` receives the TRAIN split WITH ground-truth targets inside
the evaluator: fitting on it is the point. When `./train_data/` is mounted, it exposes those
same training trajectories read-only for local inspection and verification with
`./train_data/eval_train.py`; neither surface exposes validation or test targets. A scheme with
the right form and wrong constants scores worse than persistence, and the input window has
no targets to read them off. Your findings string is carried to the next iteration, so a
measurement survives even if this candidate is rejected.

A complete, runnable one — copy the shape, not the physics. Self-contained, so a first fit
never waits on `autosim calibration show` having something to show:

```python
_C = {"nu": 0.0}

def fit(train):   # rollout already encodes u_t = nu*lap(u); fit supplies nu
    import numpy as np
    num = den = 0.0
    for s in train:
        u = np.asarray(s["data_in"])[-1, ..., 0]
        d = (np.asarray(s["data_out"])[0, ..., 0] - u) / float(s["dt"])
        L = np.roll(u,1,0)+np.roll(u,-1,0)+np.roll(u,1,1)+np.roll(u,-1,1)-4*u
        num += float((L*d).sum()); den += float((L*L).sum())
    _C["nu"] = num/den if den > 0 else 0.0
    return f"nu={_C['nu']:.4g} from lstsq of du/dt on lap(u)"
```

You MAY additionally define `fit(train)`, called ONCE before
`rollout`. `train` is a list of `{data_in, data_out, scalars, dt}` records WITH targets; store
what you learn in module globals and return a SHORT findings string. PROBE the data here:
measure spectra, dominant balances, which operators explain dt-derivatives, conservation.
`observation.md` works that instruction through, with `autosim observe operator`.

The rule: Fit constants and coefficients from `train`; do not fit the update rule to the metric.

The train-split `fit(train)` hook is one place to fit. Calibrating coefficients inside `rollout` from the observed input window is ALWAYS legal: it is part of the rollout contract. "No `fit` hook" therefore never means "nothing was fitted".

## Output

This run uses the capability-search output contract: write `candidate.json` plus exactly one
matching artifact. Your prompt's Output section is authoritative; `capabilities.md` explains
the operations.

## Wall cap

Your rollout is KILLED if it exceeds the eval wall cap (default ~1h, `AUTOSIM_EVAL_WALL_SECONDS`),
and a killed rollout scores nothing. The harness names the cap when it fires; it does not ask you
to trade fidelity for termination in advance.

## What you are scored on

The framework scores your trajectory against hidden ground truth. The metric families it reports
are: pointwise error, temporal-variance (motion) ratio against truth, spectral / band-resolved
error, rate (e.g. shed-frequency) ratio where a rate exists, conservation drift, and numerical
stability. No single one of them is the objective, and none is designated the thing to minimise —
`evaluation.md` states what is actually required for admission.
