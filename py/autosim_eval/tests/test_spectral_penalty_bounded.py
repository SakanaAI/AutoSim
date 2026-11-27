"""The spectral facet, bounded in BOTH directions.

A visual review found `val_spectral_penalty` values of 3.15e8 and 1.72e10 on two
`tensor_ds` runs of comparable fidelity. The facet was `mean |1 - E_pred/E_true|` over radial
bands x channels: bounded by 1 for collapsing energy (the failure it was written to detect) and
UNBOUNDED for excess energy, so a handful of high-k bands where the truth holds almost nothing and
the candidate injects a lot set the whole mean. The 55x gap between those two runs said WHICH
nematic-tensor channels tripped, not how unphysical either run was — and the facet is a MAP-Elites
behaviour axis and a `structure`-objective term, so that is not a usable coordinate.
"""
import numpy as np

from autosim_eval.seed.rollout_rmse import (
    _spectral_penalty, _spectral_penalty_unbounded, score_splits,
)

K, H, W, F = 8, 16, 16, 2


def _pair(pred, truth):
    """(rolled, samples) for the facet helpers, shaped as the scorer delivers them."""
    return ([{"preds": pred.reshape(K, 1, H, W, F), "shape_ok": True, "finite": True}],
            [{"data_out": truth}])


def _val_split(pred, truth):
    rolled, samples = _pair(pred, truth)
    return {"val": (rolled, samples)}


def _excess_high_k(rng):
    """A candidate that reproduces the truth's large scales and injects high-wavenumber energy into
    bands where the truth has essentially none — the `tensor_ds` failure, and the
    direction the old `|1 - E_pred/E_true|` was unbounded in."""
    truth = np.zeros((K, H, W, F))
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    for k in range(K):
        truth[k, ..., 0] = np.sin(2 * np.pi * (xx + k) / W)   # pure low-k: high bands ~ empty
        truth[k, ..., 1] = np.cos(2 * np.pi * yy / H)
    pred = truth + 40.0 * rng.standard_normal((K, H, W, F))   # broadband noise = huge high-k energy
    return pred, truth


def test_spectral_penalty_is_bounded_in_the_excess_energy_direction():
    rng = np.random.default_rng(7)
    pred, truth = _excess_high_k(rng)
    rolled, samples = _pair(pred, truth)

    old = _spectral_penalty_unbounded(rolled, samples)
    new = _spectral_penalty(rolled, samples)

    # The old facet explodes: this is the artifact the review measured, reproduced in miniature.
    assert old > 50.0
    # The new one cannot leave [0, 1) no matter how much energy is injected.
    assert 0.0 <= new < 1.0
    # And it is decisively high — bounded must not mean insensitive.
    assert new > 0.9


def test_spectral_penalty_saturates_instead_of_scaling_with_excess():
    """Two candidates differing only in HOW MUCH excess high-k energy they inject must not be
    separated by orders of magnitude. Under the old facet the ratio tracks the injected amplitude;
    under the new one both saturate near 1, which is what makes it usable as a shared axis."""
    rng = np.random.default_rng(11)
    base_pred, truth = _excess_high_k(rng)
    mild = truth + (base_pred - truth) * 0.05
    wild = truth + (base_pred - truth) * 50.0

    old_ratio = (_spectral_penalty_unbounded(*_pair(wild, truth))
                 / _spectral_penalty_unbounded(*_pair(mild, truth)))
    new_ratio = (_spectral_penalty(*_pair(wild, truth))
                 / _spectral_penalty(*_pair(mild, truth)))
    assert old_ratio > 100.0        # unbounded: the number is about the amplitude, not the fidelity
    assert new_ratio < 2.0          # bounded: both read "wrong spectrum", comparably


def test_spectral_penalty_matches_the_old_facet_in_the_collapse_direction():
    """The regime the facet was DESIGNED for — predicted band energy at or below the truth's, over a
    truth that actually occupies its bands — must be preserved EXACTLY, so nothing that used to rank
    correctly starts ranking differently."""
    rng = np.random.default_rng(13)
    truth = rng.standard_normal((K, H, W, F))   # broadband: every band carries real energy
    for shrink in (0.9, 0.5, 0.1, 0.01):
        pred = truth * shrink       # every band's energy scaled by shrink**2, i.e. r <= 1 everywhere
        old = _spectral_penalty_unbounded(*_pair(pred, truth))
        new = _spectral_penalty(*_pair(pred, truth))
        assert abs(new - old) < 1e-12, (shrink, old, new)
        assert abs(new - (1.0 - shrink ** 2)) < 1e-9    # and it is the analytically right number


def test_negligible_bands_are_dropped_rather_than_reporting_round_off():
    """Where the two facets DO diverge in the collapse direction, the old one was reading round-off.

    Over a pure-low-k truth the high bands hold only float noise; the old facet still divided one
    round-off number by another and folded the result into its mean. A uniform 0.9x shrink has the
    analytic answer 1 - 0.81 = 0.19 in every band that carries energy — which the bounded facet
    returns, and the old one does not."""
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    truth = np.zeros((K, H, W, F))
    for k in range(K):
        truth[k, ..., 0] = np.sin(2 * np.pi * (xx + k) / W)
        truth[k, ..., 1] = np.cos(2 * np.pi * yy / H)
    pred = truth * 0.9

    assert abs(_spectral_penalty(*_pair(pred, truth)) - 0.19) < 1e-9
    assert abs(_spectral_penalty_unbounded(*_pair(pred, truth)) - 0.19) > 0.2


def test_spectral_penalty_ordering_preserved_under_collapse():
    rng = np.random.default_rng(17)
    truth = rng.standard_normal((K, H, W, F))
    vals = [_spectral_penalty(*_pair(truth * s, truth)) for s in (0.99, 0.8, 0.4, 0.05)]
    assert vals == sorted(vals)     # more collapse → strictly larger penalty, still →1


def test_spectral_penalty_zero_on_a_perfect_match():
    rng = np.random.default_rng(19)
    truth = rng.standard_normal((K, H, W, F))
    assert _spectral_penalty(*_pair(truth.copy(), truth)) < 1e-9


def test_score_splits_emits_both_spectral_readings():
    rng = np.random.default_rng(23)
    pred, truth = _excess_high_k(rng)
    out = score_splits(_val_split(pred, truth), objective="rmse")
    assert 0.0 <= out["val_spectral_penalty"] < 1.0
    assert out["val_spectral_penalty_unbounded"] > out["val_spectral_penalty"]


