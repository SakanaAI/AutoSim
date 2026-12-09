"""Per-channel metrics on the scored record — NAME-KEYED, additive, and never a scored quantity.

The pooled `val_rmse` reduces over space AND channels, so it cannot distinguish a candidate that is
uniformly mediocre from one that is excellent on the structured channel and catastrophic on the quiet
one. That second shape is real: a candidate can beat a spatially-uniform predictor on the transverse
channel while running ~1.8x worse than one on the streamwise channel, and read as unremarkable in
every pooled number. These tests fix three properties:

  1. the per-channel values are present and keyed by FIELD NAME (never index, never position);
  2. the pooled values are unmoved — this is additive, so `val_rmse` must be bit-for-bit what it was
     without the per-channel readout;
  3. the degraded-channel shape above is visible per channel while the pooled value alone hides it.
"""
import numpy as np

from autosim_eval.seed.rollout_rmse import (
    _name_channels, _score_split, _scored_field_names, score_splits,
)

K, H, W = 8, 16, 16
NAMES = ["u", "v"]


def _pair(pred, truth):
    """(rolled, samples) shaped as the scorer delivers them."""
    k, f = truth.shape[0], truth.shape[-1]
    return ([{"preds": pred.reshape(k, 1, H, W, f), "shape_ok": True, "finite": True}],
            [{"data_out": truth}])


def _val_split(pred, truth):
    rolled, samples = _pair(pred, truth)
    return {"val": (rolled, samples)}


# --- 1. present and NAME-keyed -------------------------------------------------------------------

def test_val_rmse_per_channel_is_keyed_by_field_name_not_index():
    rng = np.random.default_rng(11)
    truth = rng.standard_normal((K, H, W, 2))
    pred = truth + rng.standard_normal((K, H, W, 2)) * 0.1
    out = score_splits(_val_split(pred, truth), field_names=NAMES, objective="rmse")
    assert set(out["val_rmse_per_channel"]) == {"u", "v"}
    assert out["scored_field_names"] == ["u", "v"]
    # No positional key survives anywhere in the map — the whole point of naming them.
    assert not any(k.isdigit() for k in out["val_rmse_per_channel"])


def test_names_come_from_the_scored_prefix_the_slice_keeps():
    """A never-scored trailing mask channel is dropped from scoring, so it must not be named either —
    a per-channel number published against `mask` would be a number for a channel nobody scored."""
    rng = np.random.default_rng(13)
    truth = rng.standard_normal((K, H, W, 3))
    truth[..., 2] = (truth[..., 2] > 0).astype(float)      # a mask-like channel
    pred = truth + rng.standard_normal((K, H, W, 3)) * 0.1
    out = score_splits(_val_split(pred, truth), field_names=["u", "v", "mask"], objective="rmse")
    assert out["scored_field_names"] == ["u", "v"]
    assert set(out["val_rmse_per_channel"]) == {"u", "v"}
    assert "mask" not in out["val_rmse_per_channel"]


def test_unknown_or_short_names_publish_nothing_rather_than_a_positional_guess():
    """Absence is self-announcing; a wrong label is not. With no names, no per-channel map."""
    rng = np.random.default_rng(17)
    truth = rng.standard_normal((K, H, W, 2))
    out = score_splits(_val_split(truth.copy(), truth), field_names=None, objective="rmse")
    assert out["scored_field_names"] == []
    assert out["val_rmse_per_channel"] is None
    # …and a name list too short for the scored channels is refused, not padded.
    assert _scored_field_names(["u"], 2) == []
    assert _name_channels([0.1, 0.2], []) is None


def test_a_length_mismatch_is_refused_not_zipped():
    """`_energy_fraction` compacts zero-energy channels out of its positional list. Zipping a shorter
    list against the names would shift every label by one — the exact defect this readout exists to
    prevent — so a mismatch publishes nothing."""
    assert _name_channels([0.5], ["u", "v"]) is None
    assert _name_channels([0.5, 0.25], ["u", "v"]) == {"u": 0.5, "v": 0.25}


# --- 2. the pooled value does not move -----------------------------------------------------------

def test_pooled_val_rmse_is_bit_identical_to_the_pooled_reduction():
    """The additive requirement, stated as an independent recomputation of the pooled scalar: RMS over
    space AND channels per step, mean over steps, mean over samples. If the per-channel accumulation
    had perturbed the pooled arithmetic, this equality fails."""
    rng = np.random.default_rng(19)
    truth = rng.standard_normal((K, H, W, 2))
    pred = truth + rng.standard_normal((K, H, W, 2)) * 0.3
    out = score_splits(_val_split(pred, truth), field_names=NAMES, objective="rmse")
    expected = float(np.mean([
        float(np.sqrt(np.mean((pred[j] - truth[j]) ** 2))) for j in range(K)
    ]))
    assert out["val_rmse"] == expected
    # …and the objective is still exactly the pooled RMSE, not anything per-channel.
    assert out["objective_score"] == out["val_rmse"]


def test_per_channel_values_are_not_folded_into_any_scored_quantity():
    """Degrading ONE channel must move the pooled RMSE only through the pointwise error it already
    caused — never through an extra per-channel term. Recomputed pooled value stays exact."""
    rng = np.random.default_rng(23)
    truth = rng.standard_normal((K, H, W, 2))
    pred = truth.copy()
    pred[..., 0] += 0.5                                    # channel `u` degraded alone
    out = score_splits(_val_split(pred, truth), field_names=NAMES, objective="rmse")
    expected = float(np.mean([
        float(np.sqrt(np.mean((pred[j] - truth[j]) ** 2))) for j in range(K)
    ]))
    assert out["val_rmse"] == expected
    assert out["objective_score"] == expected


# --- 3. the regression shape: one channel catastrophic, the pooled value hides it -----------------

def test_a_degraded_channel_is_visible_per_channel_where_the_pooled_value_hides_it():
    """The recorded failure shape: `v` is reproduced almost exactly while `u` is badly wrong. The
    pooled RMSE reports a single middling number that looks like "somewhat wrong everywhere"; the
    per-channel map names `u` as the channel carrying essentially all of the error."""
    rng = np.random.default_rng(29)
    truth = rng.standard_normal((K, H, W, 2))
    pred = truth.copy()
    pred[..., 0] += rng.standard_normal((K, H, W)) * 1.0   # u: badly wrong
    pred[..., 1] += rng.standard_normal((K, H, W)) * 0.01  # v: nearly exact
    out = score_splits(_val_split(pred, truth), field_names=NAMES, objective="rmse")

    per = out["val_rmse_per_channel"]
    assert per["u"] > 50 * per["v"], (per, "u must dominate")

    # The pooled scalar cannot express that: it sits between the two, far above `v`, and a reader
    # holding only this number cannot tell which channel to fix.
    pooled = out["val_rmse"]
    assert per["v"] < pooled < per["u"]

    # A uniformly-mediocre candidate with the SAME pooled RMSE is indistinguishable pooled and
    # obviously different per channel — the falsifying comparison, not a restatement.
    scale = np.sqrt((per["u"] ** 2 + per["v"] ** 2) / 2.0)
    uniform = truth + rng.standard_normal((K, H, W, 2)) * scale
    out_u = score_splits(_val_split(uniform, truth), field_names=NAMES, objective="rmse")
    assert abs(out_u["val_rmse"] - pooled) / pooled < 0.05          # same pooled reading
    per_u = out_u["val_rmse_per_channel"]
    assert per_u["u"] / per_u["v"] < 2.0                            # …but a flat per-channel profile


def test_per_channel_amplitude_facet_names_an_over_energized_channel():
    """The amplitude facet per channel: `u` carries ~4x the truth's fluctuation energy while `v`
    matches. The pooled mean reads ~2.5 — high, but silent about which channel."""
    rng = np.random.default_rng(31)
    truth = rng.standard_normal((K, H, W, 2))
    pred = truth.copy()
    pred[..., 0] = truth[..., 0] * 2.0                     # 4x the energy on u
    out = score_splits(_val_split(pred, truth), field_names=NAMES, objective="rmse")
    per = out["val_energy_fraction_per_channel"]
    assert abs(per["u"] - 4.0) < 1e-6
    assert abs(per["v"] - 1.0) < 1e-9


# --- the decomposition agrees with the quantity it decomposes -------------------------------------

def test_per_channel_equals_the_pooled_value_when_every_channel_is_identical():
    """A per-channel readout that does not reduce to the pooled one on a symmetric input is measuring
    something else. Duplicate the same field into both channels: each per-channel RMSE, and the
    pooled RMSE, must be the same number."""
    rng = np.random.default_rng(37)
    base = rng.standard_normal((K, H, W))
    err = rng.standard_normal((K, H, W)) * 0.2
    truth = np.stack([base, base], axis=-1)
    pred = np.stack([base + err, base + err], axis=-1)
    out = score_splits(_val_split(pred, truth), field_names=NAMES, objective="rmse")
    per = out["val_rmse_per_channel"]
    assert abs(per["u"] - per["v"]) < 1e-12
    assert abs(per["u"] - out["val_rmse"]) < 1e-12


def test_score_split_returns_one_value_per_scored_channel():
    rng = np.random.default_rng(41)
    truth = rng.standard_normal((K, H, W, 3))
    pred = truth + rng.standard_normal((K, H, W, 3)) * 0.1
    ok, finite, mean, profile, _worst, per_channel = _score_split(*_pair(pred, truth))
    assert ok and finite and mean is not None and len(profile) == K
    assert per_channel is not None and len(per_channel) == 3


def test_train_split_also_carries_a_per_channel_map():
    """`train` is the agent's feedback split and is agent-visible, so it gets the same readout."""
    rng = np.random.default_rng(43)
    truth = rng.standard_normal((K, H, W, 2))
    pred = truth + rng.standard_normal((K, H, W, 2)) * 0.2
    rolled, samples = _pair(pred, truth)
    tr_rolled, tr_samples = _pair(pred * 1.01, truth)
    out = score_splits({"val": (rolled, samples), "train": (tr_rolled, tr_samples)},
                       field_names=NAMES, objective="rmse")
    assert set(out["train_rmse_per_channel"]) == {"u", "v"}
    assert set(out["val_rmse_per_channel"]) == {"u", "v"}
