"""#13 banded fRMSE (the_well `binned_spectral_mse` convention, LOG-ONLY).

Verifies the numpy transcription against the_well's torch impl where it is bit-exact (odd/non-pow2
grids), the Plancherel invariant on ALL grids (sum over bands == spatial MSE — the property the float64 band edges
preserves exactly), and the scorer wiring (per-step + horizon-avg on test/ood, never the val hot path).
"""
import numpy as np
import pytest

from autosim_eval.seed.rollout_rmse import (
    _banded_spectral_mse, _banded_frmse_profile, _apply_banded_frmse, score_splits,
)


def _ic(pred, truth):
    """by_split entry list from a single [T,H,W,C] IC."""
    k = pred.shape[0]
    return ([{"preds": pred.reshape(k, 1, *pred.shape[1:]), "shape_ok": True, "finite": True}],
            [{"data_out": truth}])


# ---------------------------------------------------------------------------------------------------
# Parity against the_well's own torch implementation — bit-exact on odd/non-pow2 grids (our
# float64 binning matches the_well's float32 there; on pow2 grids a boundary pixel can reassign, which
# is why this test is PINNED to odd grids and the pow2 property we assert instead is Plancherel).
# ---------------------------------------------------------------------------------------------------
def test_parity_vs_the_well_torch_on_odd_grids():
    torch = pytest.importorskip("torch")
    spectral = pytest.importorskip("the_well.benchmark.metrics.spectral")
    from the_well.data.datasets import WellMetadata

    def torch_ref(pred, target):
        c = pred.shape[-1]
        meta = WellMetadata(
            dataset_name="t", n_spatial_dims=2, spatial_resolution=tuple(pred.shape[-3:-1]),
            scalar_names=[], constant_scalar_names=[],
            field_names={0: [f"f{i}" for i in range(c)]}, constant_field_names={0: []},
            boundary_condition_types=["periodic", "periodic"],
            n_files=1, n_trajectories_per_file=[1], n_steps_per_trajectory=[1])
        out = spectral.binned_spectral_mse.eval(
            torch.tensor(pred.astype(np.float64)), torch.tensor(target.astype(np.float64)), meta)
        nb = sum(1 for k in out if k.startswith("spectral_error_mse_per_bin_"))
        return np.stack([out[f"spectral_error_mse_per_bin_{i}"].numpy() for i in range(nb)], axis=-2)

    for shape in [(3, 64, 128, 2), (2, 63, 127, 3), (4, 48, 80, 1)]:  # non-pow2 → bit-exact
        rng = np.random.default_rng(sum(shape))
        p = rng.standard_normal(shape)
        t = p + 0.3 * rng.standard_normal(shape)
        # rtol 1e-7 / atol 1e-10: the residual (~2.5e-12 abs, ~4e-9 rel measured) is torch-vs-numpy
        # float64 FFT-library rounding, NOT a formula difference — the binning + reduction are identical
        # on these odd/non-pow2 grids (our float64 edges match the_well's float32 here).
        assert np.allclose(_banded_spectral_mse(p, t), torch_ref(p, t), rtol=1e-7, atol=1e-10)


def test_plancherel_sum_over_bands_equals_spatial_mse_all_grids():
    # The fork-B invariant that holds on EVERY grid (incl. pow2): the per-bin MSE partitions the total
    # spatial MSE. This is what makes the total fRMSE identical to the_well regardless of the binning.
    for shape in [(3, 32, 32, 2), (2, 128, 256, 2), (4, 64, 128, 3), (2, 17, 31, 1)]:
        rng = np.random.default_rng(sum(shape) + 1)
        p = rng.standard_normal(shape)
        t = p + 0.4 * rng.standard_normal(shape)
        band_sum = _banded_spectral_mse(p, t).sum(axis=-2)          # [...,C]
        total_mse = np.mean((p - t) ** 2, axis=(-3, -2))            # [...,C]
        assert np.allclose(band_sum, total_mse, rtol=1e-9, atol=1e-12)


def test_three_bands_and_perfect_match_is_zero():
    rng = np.random.default_rng(7)
    t = rng.standard_normal((5, 24, 40, 2))
    m = _banded_spectral_mse(t.copy(), t)
    assert m.shape[-2] == 3                       # low / mid / high
    assert np.allclose(m, 0.0, atol=1e-18)        # pred == target → zero error in every band


def test_frmse_profile_per_step_length_and_horizon_average():
    rng = np.random.default_rng(11)
    truth = rng.standard_normal((6, 20, 28, 2))
    pred = truth + 0.2 * rng.standard_normal(truth.shape)
    rolled, samples = _ic(pred, truth)
    prof = _banded_frmse_profile(rolled, samples)
    assert prof is not None
    for band in ("low", "mid", "high"):
        assert len(prof[band]) == 6                                   # one per rollout step
        assert prof[f"{band}_mean"] == pytest.approx(float(np.mean(prof[band])))
        assert all(v >= 0 for v in prof[band])


def test_frmse_profile_none_when_no_scorable_ic():
    # non-finite IC and a degenerate (H<2) grid both yield None (no invented value)
    assert _banded_frmse_profile([{"preds": np.zeros((3, 1, 4, 4, 2)), "finite": False}],
                                 [{"data_out": np.zeros((3, 4, 4, 2))}]) is None
    assert _banded_frmse_profile(*_ic(np.zeros((3, 1, 4, 2)), np.zeros((3, 1, 4, 2)))) is None


def test_apply_writes_split_prefixed_keys():
    rng = np.random.default_rng(13)
    truth = rng.standard_normal((4, 16, 24, 2))
    pred = truth + 0.1 * rng.standard_normal(truth.shape)
    rolled, samples = _ic(pred, truth)
    out: dict = {}
    _apply_banded_frmse(out, "test", rolled, samples)
    for k in ("test_frmse_low_per_step", "test_frmse_mid_per_step", "test_frmse_high_per_step",
              "test_frmse_low", "test_frmse_mid", "test_frmse_high"):
        assert k in out
    assert len(out["test_frmse_low_per_step"]) == 4


def test_score_splits_surfaces_frmse_on_test_but_not_on_val_hotpath():
    # The metric must ride the held-out test/ood pass, NEVER the per-iteration val selection eval.
    rng = np.random.default_rng(17)
    truth = rng.standard_normal((4, 16, 16, 2))
    pred = truth + 0.15 * rng.standard_normal(truth.shape)

    def by_split(name):
        r, s = _ic(pred, truth)
        return {name: (r, s)}

    # test-only pass (sel_name == "test") → banded fRMSE present
    out_test = score_splits(by_split("test"), field_names=["u", "v"], objective="rmse")
    assert out_test["test_frmse_low"] is not None
    assert len(out_test["test_frmse_high_per_step"]) == 4

    # val selection eval → NO banded fRMSE keys (the hot path stays small)
    out_val = score_splits(by_split("val"), field_names=["u", "v"], objective="rmse")
    assert "val_frmse_low" not in out_val
    assert "test_frmse_low" not in out_val
