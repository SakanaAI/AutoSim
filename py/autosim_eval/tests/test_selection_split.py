"""The SELECTION split must prefer `test` over an arbitrary first key.

**The bug.** `scoreHeldOutTest` (`discovery.ts`) sent `splits:["test"], fit:true`. `fit()` only runs
when `"train"` is among the requested splits — `runner.py` writes `train_fit.npz` only then, and
`simulation_runner.py` gates `fit()` on that file. So `fit: true` there was a **silent no-op**, and
`testRmse` / `testTerminalRmse` graded the candidate's UNFITTED fallback. It is the same defect
that the gate guards against (`discovery.ts` carries that warning comment).

**Why simply adding `train` is not enough — measured, not assumed.** The access codes build `by_split`
in a FIXED order (`train`, `val`, `test`) regardless of request order, and `sel_name` was
`"val" if "val" in by_split else next(iter(by_split))`. So `["test","train"]` selected **train**, and the
selection split determines two things:

  * `rollout_horizon` — measured on a `{train@3, test@8}` pair it reported **3**, the FIT depth, not the
    roll depth. `_horizon_mismatch` would then reject the entire response.
  * the `val_*_penalty` **facets** — which `discovery.ts` persists as `testDyn`/`testSpectral`/`testVar`
    precisely because `sel == test`. On that same pair the spectral facet read **3.99 (train)** against
    **0.82 (test)**: a 4.9x silent corruption of a published number.

**What is NOT true** (checked before writing the fix): `test_rmse` is populated by its own branch and
survives `sel != test`. Adding `"val"` instead would be worse than adding `train` — it makes `sel == val`
and corrupts the facets in the same way, with no compensating benefit.

**The fix.** `sel_name` prefers `val`, then `test`, then the first split. Every existing request shape is
unchanged: `["val", …]` still selects val (admission), a lone `["test"]` still selects test, `["ood"]`
still falls back to first.

Hermetic: drives the SHIPPED scorer with fabricated splits. No dataset, no child process.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PY = Path(__file__).resolve().parents[2]  # py/
sys.path.insert(0, str(PY))

_NS: dict = {}
exec((PY / "autosim_eval" / "seed" / "rollout_rmse.py").read_text(), _NS)  # the SHIPPED scorer
score_splits = _NS["score_splits"]

H, W, F = 3, 3, 2


def _split(steps: int, offset: float, seed: int):
    """One sample + its rollout, offset from truth by a constant so each split has a DISTINCT rmse.

    Truth must be VARIED, not constant: `_clip_rolled` clamps predictions into
    `[gt_min - range, gt_max + range]`, and a constant truth has `range == 0`, which collapses every
    prediction onto the truth and makes all splits score identically. (That degenerate fixture made an
    earlier version of this file pass for the wrong reason.)

    `_score_split` requires `preds.shape[1:] == (1,) + data_out.shape[1:]`.
    """
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=(steps, H, W, F))
    preds = (truth + offset)[:, None, ...]
    rolled = [{"preds": preds, "shape_ok": True, "finite": True}]
    samples = [{"data_out": truth, "data_in": truth[:1], "scalars": np.zeros(1), "dt": 1.0}]
    return rolled, samples


def _fixed_order(**named):
    """Build `by_split` in the ACCESS CODE's order (train, val, test) — never the request order."""
    return {n: named[n] for n in ("train", "val", "test", "ood") if n in named}


@pytest.mark.parametrize("split", ["test", "ood"])
@pytest.mark.parametrize("reverse", [False, True])
def test_partial_curves_retain_all_available_leads_without_a_terminal_score(split, reverse):
    short, s = _split(8, 0.0, 1)
    short[0].update(preds=short[0]["preds"][:2], finite=False)
    full, f = _split(8, 1.0, 2)
    pair = (full + short, f + s) if reverse else (short + full, s + f)
    out = score_splits({split: pair})
    assert not out["finite"]
    assert (out["val_n_scored_ic"], out["val_n_total_ic"]) == (1, 2)
    assert out[split + "_per_step_rmse"] == pytest.approx([0.5, 0.5] + [1.0] * 6)
    assert out[split + "_rmse"] is None
    assert out.get(split + "_terminal_rmse") is None
    assert out.get("terminal_rmse") is None


@pytest.mark.parametrize("steps", [(2, 8), (8, 2)])
def test_terminal_requires_a_common_horizon(steps):
    (a, s), (b, t) = [_split(k, 1.0, k) for k in steps]
    out = score_splits({"test": (a + b, s + t)})
    assert out["rollout_horizon"] == 8
    assert out["val_n_scored_ic"] == 1
    assert out.get("test_terminal_rmse") is None


def test_clamp_does_not_hide_nonfinite_predictions():
    rolled, samples = _split(8, 0.0, 1)
    rolled[0]["preds"][-1] = np.nan
    out = score_splits({"test": (rolled, samples)})
    assert out["val_n_scored_ic"] == 0
    assert out.get("test_terminal_rmse") is None


def test_finite_prefix_alone_cannot_certify_completion():
    rolled, samples = _split(8, 0.0, 1)
    rolled[0]["preds"] = rolled[0]["preds"][:2]
    out = score_splits({"test": (rolled, samples)})
    assert out["val_n_scored_ic"] == 0
    assert out["test_per_step_rmse"] == [0.0, 0.0]
    assert out.get("test_terminal_rmse") is None
    mixed = score_splits({"val": _split(8, 1.0, 2), "test": (rolled, samples)})
    assert mixed["finite"] and mixed["terminal_rmse"] == pytest.approx(1.0)
    assert mixed["test_rmse"] is None


# --- the shapes that must not change --------------------------------------------------------------

def test_lone_test_split_still_selects_test():
    out = score_splits(_fixed_order(test=_split(8, 1.0, 2)))
    assert out["rollout_horizon"] == 8
    assert out["test_rmse"] is not None


def test_val_still_wins_on_the_admission_path():
    """`["val","train"]` is the admission request. val must keep selecting."""
    out = score_splits(_fixed_order(train=_split(3, 2.0, 1), val=_split(8, 4.0, 3)))
    assert out["rollout_horizon"] == 8          # val's depth, not train's
    assert out["train_rmse"] is not None
    assert out["test_rmse"] is None


def test_ood_only_still_falls_back_to_the_first_split():
    out = score_splits(_fixed_order(ood=_split(6, 3.0, 4)))
    assert out["rollout_horizon"] == 6
    assert out["ood_rmse"] is not None


# --- the repro: train + test, in the access code's fixed order -------------------------------------

TRAIN_AT_3 = dict(train=_split(3, 2.0, 1))   # supervision truncated to the admission depth
TEST_AT_8 = dict(test=_split(8, 1.0, 2))     # the roll we actually want reported


def test_rollout_horizon_reports_the_roll_depth_not_the_fit_depth():
    """THE REPRO. Pre-fix `sel == train` => rollout_horizon 3; `_horizon_mismatch` rejects the pass."""
    out = score_splits(_fixed_order(**TRAIN_AT_3, **TEST_AT_8))
    assert out["rollout_horizon"] == 8, "must report the TEST roll depth, not the train/fit depth"


def test_facets_are_computed_on_the_test_split():
    """`discovery.ts` persists `val_*_penalty` as `test*`; that is only sound while sel == test."""
    both = score_splits(_fixed_order(**TRAIN_AT_3, **TEST_AT_8))
    test_only = score_splits(_fixed_order(**TEST_AT_8))
    for k in ("val_variance_penalty", "val_spectral_penalty", "val_dynamics_penalty"):
        assert both[k] == pytest.approx(test_only[k]), f"{k} must describe TEST, not TRAIN"


def test_the_facets_actually_differ_between_the_splits():
    """Guard the guard: if train and test scored the same facets, the test above could not fail."""
    train_only = score_splits(_fixed_order(**TRAIN_AT_3))
    test_only = score_splits(_fixed_order(**TEST_AT_8))
    assert train_only["val_spectral_penalty"] != pytest.approx(test_only["val_spectral_penalty"]), (
        "fixture is degenerate — the two splits must carry different facets for the corruption to show"
    )


def test_test_rmse_survives_either_selection():
    """Recorded because it was ASSUMED otherwise: `test_rmse` has its own branch."""
    both = score_splits(_fixed_order(**TRAIN_AT_3, **TEST_AT_8))
    assert both["test_rmse"] is not None
    assert len(both["test_per_step_rmse"]) == 8
