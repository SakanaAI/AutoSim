"""Seed dataset access code: a hermetic synthetic rotation problem.

The exact next-step update is a point-wise rotation by ``omega*dt`` — the
hermetic test dataset of the suite. A
correct rotation model reaches ~0 rollout error, so this exercises the whole
data plane with no the_well install or downloaded data.

This is a *dataset KB instance*: `load_samples()` is what the runner exec()s for
this dataset. Real Well datasets ship an analogous access snippet that imports
`the_well` instead (see the_well_access.py).

Contract: load_samples() -> {"train": [sample, ...], "val": [sample, ...]}
where sample = {"data_in","data_out","scalars","dt"} of numpy arrays.
"""

from __future__ import annotations

import os

import numpy as np

OMEGA = 0.3
DT = 0.4


def _samples(n, T=4, LX=8, LY=6, R=3, omega=OMEGA, dt=DT, seed=0):
    rng = np.random.default_rng(seed)
    th = omega * dt
    c, s = np.cos(th), np.sin(th)
    out = []
    for _ in range(n):
        cur = rng.standard_normal((LX, LY, 2))
        data_in = np.stack([cur] * T, axis=0)
        truth = []
        st = cur.copy()
        for _ in range(R):
            re, im = st[..., 0], st[..., 1]
            st = np.stack([c * re + s * im, -s * re + c * im], axis=-1)
            truth.append(st.copy())
        out.append({
            # float32 era: field arrays decode at float32 on every dataset, hermetic ones included,
            # so the hermetic smoke exercises the same dtype contract as a real decode. `scalars`
            # stays float64 — control parameters are not data (see README "Data decode precision").
            "data_in": data_in.astype(np.float32),
            "data_out": np.array(truth, dtype=np.float32),
            "scalars": np.array([omega], dtype=np.float64),
            "dt": dt,
        })
    return out


def load_samples():
    # AUTOSIM_INTERNAL_EVAL_SEED override: a different base seed draws different
    # initial conditions, so re-validation re-checks the model on fresh samples.
    base = int(os.environ.get("AUTOSIM_INTERNAL_EVAL_SEED", "0"))
    # Runtime rollout-horizon override: honored by EVERY access code, so the eval can ask
    # for a longer roll (rmse@T, or an expanding selection window) without re-baking the seed.
    # The truth here is analytic, so any horizon is feasible — which makes this the hermetic
    # dataset a horizon-curriculum smoke runs on. Unset = the baked default.
    horizon = int(os.environ.get("AUTOSIM_INTERNAL_RP_HORIZON", "3"))
    return {"train": _samples(8, R=horizon, seed=base),
            "val": _samples(16, R=horizon, seed=base + 1)}
