"""Constraint-residual facets (bars B5/B6) on a DATASET-DECLARED identity set.

Where a dataset's channels satisfy exact algebraic and elliptic identities, "does the emitted state
lie on the manifold" is a cheap physics test the pointwise metrics cannot make. On `tensor_ds`
eight of eleven channels are recoverable from the nematic tensor `D`, and both best candidates of two runs break
the Stokes slaving `u = s*(-Lap)^-1 P[div D]` by 5-6x the truth's own closure floor while enforcing
the algebraic constraints exactly — because `u` and `D` are advanced by independently-estimated
per-mode gains. Nothing else in the metric set noticed.

Not gameable by projection alone: freezing `D` and deriving the rest scores only 1.7 % better than
raw persistence, so a model has to get `D`'s evolution right. Hence the residuals are REPORTED (with
the truth's own residual beside them as the floor), never an objective.
"""
import numpy as np
import pytest

from autosim_eval.runner import _to_response
from autosim_eval.seed.rollout_rmse import score_splits

# A miniature active-matter-shaped set: c, u, v, D_xx, D_xy, D_yx, D_yy.
NAMES = ["concentration", "velocity_x", "velocity_y", "D_xx", "D_xy", "D_yx", "D_yy"]
IDX = {n: i for i, n in enumerate(NAMES)}

IDENTITIES = [
    {"name": "trace_D_minus_c", "kind": "linear",
     "terms": [["D_xx", 1.0], ["D_yy", 1.0], ["concentration", -1.0]]},
    {"name": "D_symmetry", "kind": "linear", "terms": [["D_yx", 1.0], ["D_xy", -1.0]]},
    {"name": "divergence_u", "kind": "gradient",
     "terms": [["velocity_x", 1.0, 0], ["velocity_y", 1.0, 1]]},
    {"name": "u_minus_stokes_D", "kind": "stokes",
     "velocity": ["velocity_x", "velocity_y"],
     "tensor": [["D_xx", "D_xy"], ["D_yx", "D_yy"]]},
]
PROFILE = {"constraintIdentities": IDENTITIES}


def _truth(steps=3, n=16, seed=3):
    """A field that satisfies trace(D)=c, D symmetric, div u = 0 and the Stokes slaving exactly."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n) * 2 * np.pi
    kx, ky = np.meshgrid(k, k, indexing="ij")
    k2 = kx ** 2 + ky ** 2
    k2[0, 0] = 1.0
    out = np.zeros((steps, n, n, len(NAMES)))
    for t in range(steps):
        # A smooth symmetric traceless-free tensor D.
        d_xx = _smooth(rng, n, k2)
        d_xy = _smooth(rng, n, k2)
        d_yy = _smooth(rng, n, k2)
        out[t, ..., IDX["D_xx"]] = d_xx
        out[t, ..., IDX["D_xy"]] = d_xy
        out[t, ..., IDX["D_yx"]] = d_xy          # symmetric by construction
        out[t, ..., IDX["D_yy"]] = d_yy
        out[t, ..., IDX["concentration"]] = d_xx + d_yy   # trace(D) = c
        u, v = _stokes(np.stack([[d_xx, d_xy], [d_xy, d_yy]]), kx, ky, k2)
        out[t, ..., IDX["velocity_x"]] = u
        out[t, ..., IDX["velocity_y"]] = v
    return out


def _smooth(rng, n, k2):
    f = np.fft.fft2(rng.standard_normal((n, n)))
    f = f / (1.0 + 8.0 * k2)          # low-pass so the field is resolved
    return np.real(np.fft.ifft2(f))


def _stokes(tensor, kx, ky, k2):
    """u = (-Lap)^-1 P[div D] on a periodic unit grid — the reference the facet reproduces."""
    kvec = [kx, ky]
    f_hat = []
    for i in range(2):
        acc = np.zeros_like(kx, dtype=complex)
        for j in range(2):
            acc = acc + 1j * kvec[j] * np.fft.fft2(tensor[i][j])
        f_hat.append(acc)
    kdotf = sum(kvec[i] * f_hat[i] for i in range(2))
    proj = [f_hat[i] - kvec[i] * kdotf / k2 for i in range(2)]
    proj[0][0, 0] = 0.0
    proj[1][0, 0] = 0.0
    return [np.real(np.fft.ifft2(proj[i] / k2)) for i in range(2)]


def _split(pred, truth):
    steps = truth.shape[0]
    rolled = [{"preds": pred.reshape(steps, 1, *truth.shape[1:]), "shape_ok": True, "finite": True}]
    return {"val": (rolled, [{"data_out": truth}])}


def test_no_identities_declared_leaves_the_facet_absent():
    truth = _truth()
    out = score_splits(_split(truth.copy(), truth), field_names=NAMES)
    assert out["val_constraint_residuals"] is None
    assert out["val_constraint_residual_max_ratio"] is None


def test_a_state_on_the_manifold_matches_its_own_floor():
    """When the prediction IS the truth, every residual equals the truth's own floor exactly, so the
    worst pred/floor ratio is 1 — whatever discretization error the finite-difference operators carry
    is charged to BOTH sides and cancels in the ratio."""
    truth = _truth()
    out = score_splits(_split(truth.copy(), truth), field_names=NAMES, scoring_profile=PROFILE)
    res, floor = out["val_constraint_residuals"], out["val_constraint_residuals_truth"]
    for name in ("trace_D_minus_c", "D_symmetry", "divergence_u", "u_minus_stokes_D"):
        assert res[name] == pytest.approx(floor[name])
    assert out["val_constraint_residual_max_ratio"] == pytest.approx(1.0, abs=1e-6)


def test_the_purely_algebraic_floors_are_machine_zero():
    """The exact algebraic identities (no derivative, no elliptic solve) sit at machine zero on a
    field built to satisfy them — those are the ones with a meaningful absolute floor."""
    truth = _truth()
    floor = score_splits(_split(truth.copy(), truth), field_names=NAMES,
                         scoring_profile=PROFILE)["val_constraint_residuals_truth"]
    assert floor["trace_D_minus_c"] < 1e-8
    assert floor["D_symmetry"] < 1e-8


def test_the_truths_own_residual_is_reported_beside_the_prediction():
    truth = _truth()
    out = score_splits(_split(truth.copy(), truth), field_names=NAMES, scoring_profile=PROFILE)
    assert set(out["val_constraint_residuals_truth"]) == set(out["val_constraint_residuals"])


def test_breaking_the_algebraic_identity_is_caught():
    truth = _truth()
    pred = truth.copy()
    pred[..., IDX["concentration"]] *= 1.5      # trace(D) no longer equals c
    out = score_splits(_split(pred, truth), field_names=NAMES, scoring_profile=PROFILE)
    assert out["val_constraint_residuals"]["trace_D_minus_c"] > 0.1
    assert out["val_constraint_residuals"]["D_symmetry"] < 1e-8   # the others still hold


def test_breaking_the_stokes_slaving_is_caught_and_the_algebra_still_passes():
    """The measured active-matter failure: u and D advanced by independent per-mode gains."""
    truth = _truth()
    pred = truth.copy()
    pred[..., IDX["velocity_x"]] = np.roll(pred[..., IDX["velocity_x"]], 3, axis=1)
    pred[..., IDX["velocity_y"]] = np.roll(pred[..., IDX["velocity_y"]], 3, axis=1)
    out = score_splits(_split(pred, truth), field_names=NAMES, scoring_profile=PROFILE)
    res = out["val_constraint_residuals"]
    assert res["trace_D_minus_c"] < 1e-8      # the algebraic constraints are untouched...
    assert res["D_symmetry"] < 1e-8
    assert res["u_minus_stokes_D"] > 0.2      # ...and the slaving relation is broken
    assert out["val_constraint_residual_max_ratio"] > 10.0


def test_an_identity_naming_an_unknown_channel_is_skipped_loudly():
    truth = _truth()
    out = score_splits(_split(truth.copy(), truth), field_names=NAMES, scoring_profile={
        "constraintIdentities": [{"name": "bogus", "kind": "linear",
                                  "terms": [["not_a_channel", 1.0]]}]})
    assert "bogus" not in (out["val_constraint_residuals"] or {})
    assert "CONSTRAINT_IDENTITY" in out["message"] and "not_a_channel" in out["message"]


def test_the_facets_reach_the_wire_response():
    truth = _truth()
    pred = truth.copy()
    pred[..., IDX["concentration"]] *= 1.5
    wire = _to_response(score_splits(_split(pred, truth), field_names=NAMES, scoring_profile=PROFILE))
    assert wire["valConstraintResiduals"]["trace_D_minus_c"] > 0.1
    assert wire["valConstraintResidualsTruth"]["trace_D_minus_c"] < 1e-8
    assert wire["valConstraintResidualMaxRatio"] > 1.0


