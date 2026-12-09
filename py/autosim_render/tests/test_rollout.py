"""viz rollout renderer must call fit(train) before rollout (data-calibrated sims).

Regression for the bug where animate rendered the UNFIT sim — rollout() with uninitialized
globals collapses to a static/default fallback, so distinct sims rendered identically.
"""
from autosim_render.rollout import rollout_compare

# data_out is a constant 5.0 field; a sim that calls fit() learns that constant.
ACCESS = """
import numpy as np
def load_samples():
    def mk():
        return {"data_in": np.ones((2, 4, 4, 1)), "data_out": np.full((3, 4, 4, 1), 5.0),
                "scalars": np.zeros(1), "dt": 1.0}
    return {"train": [mk()], "val": [mk()]}
"""

# fit() learns the target constant; rollout() emits it. UNFIT, _C stays 0.0 → rmse 5.0.
SIM_FIT = """
import numpy as np
_C = 0.0
def fit(train):
    global _C
    _C = float(np.mean(train[0]["data_out"]))
    return "learned"
def rollout(window, scalars, dt, n_steps):
    return np.full((n_steps,) + window.shape[1:], _C)
"""

SIM_NOFIT = """
import numpy as np
def rollout(window, scalars, dt, n_steps):
    return np.full((n_steps,) + window.shape[1:], 5.0)
"""


def test_fit_is_called_before_rollout():
    r = rollout_compare({"accessCode": ACCESS, "runCode": SIM_FIT, "framesFrom": 0})
    assert r["ok"], r["message"]
    # fitted rollout emits the learned 5.0 → ~0 rmse. The pre-fix unfit path emits 0.0 → rmse 5.0.
    assert r["meanRmse"] is not None and r["meanRmse"] < 1e-6, f"fit() not applied (meanRmse={r['meanRmse']})"
    assert "fitWarning" not in r


def test_sim_without_fit_still_renders():
    r = rollout_compare({"accessCode": ACCESS, "runCode": SIM_NOFIT})
    assert r["ok"], r["message"]
    assert r["meanRmse"] < 1e-6
