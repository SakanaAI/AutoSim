"""The band-resolved error report must be readable RELATIVE to the truth's own band energy.

Why this file exists. `_diagnostics` reported the spectral breakdown in ABSOLUTE terms only: each
band's share of the ERROR's own energy, plus a plain-language sentence of the form
``"0% of error at high wavenumbers"``. That sentence is arithmetically true and operationally
misleading whenever the truth holds little energy at high wavenumbers, which is the normal case for
a saturated attractor: the same rollout, normalized by the truth's OWN band energy, can be wrong by
order unity exactly where the absolute share reads 0%.

Two properties are pinned here.

1. **Both normalizations are reported, and the sentence cannot claim "clean" from the absolute one
   alone.** A prediction that is fully decorrelated from the truth inside a band reads ~sqrt(2) on
   the relative axis regardless of how little energy that band holds.
2. **A band whose TRUTH energy is at the storage/round-off floor reports no relative number at
   all.** A ratio between two round-off quantities is noise, and the failure mode is not
   hypothetical: float16 storage inflates the high-|k| band energy of an otherwise smooth field by
   many orders of magnitude, so a relative reading taken against a float16 surface is dominated by
   the quantizer rather than by the field. The eval path measures against the float32/float64 truth
   the parent holds; `test_float16_storage_would_manufacture_a_relative_signal` demonstrates what is
   being avoided, and pins that the mask fires on the float32 surface.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_SEED = Path(__file__).resolve().parents[1] / "seed" / "rollout_rmse.py"
_spec = importlib.util.spec_from_file_location("_rollout_rmse_under_test", _SEED)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)

_diagnostics = _mod._diagnostics
_BAND_TRUTH_ENERGY_FLOOR = _mod._BAND_TRUTH_ENERGY_FLOOR

N = 32
FIELDS = ["a", "b"]


def _grid():
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    return 2.0 * np.pi * x / N, 2.0 * np.pi * y / N


def _smooth_truth(steps=2):
    """A deliberately band-limited field: all its energy sits in the lowest wavenumbers, so every
    high band is at the round-off floor."""
    kx, ky = _grid()
    base = np.stack([np.sin(kx) + 0.5 * np.cos(ky), np.cos(kx) - 0.25 * np.sin(2 * ky)], axis=-1)
    return np.stack([base * (1.0 + 0.01 * t) for t in range(steps)], axis=0)


def _pair(truth, pred):
    """Wrap arrays in the (rolled, samples) shapes `_diagnostics` consumes."""
    rolled = [{"preds": pred[:, None, ...], "finite": True}]
    samples = [{"data_out": truth}]
    return rolled, samples


def test_summary_reports_the_relative_reading_beside_the_absolute_one():
    # Error injected ONLY at high wavenumbers, at an amplitude far below the field's own scale.
    # Absolute: essentially all of the error is at high |k| — but the truth holds nothing there, so
    # a reader must not be told "0%" and must not be told a bare percentage at all.
    truth = _smooth_truth()
    kx, ky = _grid()
    high_k = 1e-4 * np.stack([np.sin(12 * kx + 9 * ky), np.sin(11 * ky - 10 * kx)], axis=-1)
    pred = truth + high_k[None, ...]

    diag = _diagnostics(*_pair(truth, pred), FIELDS)
    summary = diag["summary"]
    spectral = diag["spectral"]

    # Both normalizations are named in the sentence the agent reads.
    assert "relative" in summary.lower(), summary
    # And the payload carries the relative axis, per band, beside the absolute one.
    assert len(spectral["bands"]) == 8
    assert len(spectral["bandsRelative"]) == 8
    assert set(spectral["bandsRelativePerField"]) == set(FIELDS)
    assert len(spectral["bandEdgesNyquist"]) == 9


def test_missing_small_scale_structure_is_claimed_from_the_relative_reading():
    """The verdict clause must key off the relative axis. A candidate that reproduces the truth's
    small-scale content to near machine precision must NOT be told it is missing small-scale
    structure merely because the little error it has sits at high |k|."""
    kx, ky = _grid()
    frame = np.stack([np.sin(kx) + 0.2 * np.sin(9 * kx + 4 * ky),
                      np.cos(ky) + 0.2 * np.cos(7 * ky - 5 * kx)], axis=-1)
    truth = np.stack([frame, frame], axis=0)
    # Error is entirely at high |k| but ~1e-9 of the truth's own content there.
    tiny = 1e-9 * np.stack([np.sin(13 * kx), np.cos(14 * ky)], axis=-1)
    pred = truth + tiny[None, ...]

    diag = _diagnostics(*_pair(truth, pred), FIELDS)
    assert diag["spectral"]["highWavenumberErrorFrac"] > 0.5      # absolute: "all of it is up there"
    assert diag["spectral"]["highWavenumberRelativeError"] < 1e-6  # relative: nothing is missing
    assert "missing small-scale structure" not in diag["summary"], diag["summary"]


def test_negligible_truth_bands_report_no_relative_number():
    truth = _smooth_truth()
    kx, ky = _grid()
    pred = truth + (1e-4 * np.stack([np.sin(12 * kx + 9 * ky), np.sin(11 * ky - 10 * kx)], axis=-1))[None, ...]

    spectral = _diagnostics(*_pair(truth, pred), FIELDS)["spectral"]

    # The truth is band-limited, so the top bands are below the floor and carry `None`, not a ratio
    # between two round-off numbers.
    assert spectral["negligibleTruthBands"], spectral["bandsTruthEnergyFrac"]
    for band in spectral["negligibleTruthBands"]:
        assert spectral["bandsRelative"][band] is None
        for name in FIELDS:
            assert spectral["bandsRelativePerField"][name][band] is None
    # Every band the truth DOES occupy carries a number.
    for band, frac in enumerate(spectral["bandsTruthEnergyFrac"]):
        if frac > _BAND_TRUTH_ENERGY_FLOOR:
            assert spectral["bandsRelative"][band] is not None

    # The high-|k| summary must say the relative read is undefined rather than imply cleanliness.
    summary = _diagnostics(*_pair(truth, pred), FIELDS)["summary"]
    assert "undefined" in summary
    assert "not a clean-at-high-k" in summary.lower()


def test_relative_band_error_reaches_the_decorrelated_value_where_absolute_reads_zero():
    """The reading on a synthetic field: a candidate that gets the
    high-|k| content completely wrong while holding ~1e-6 of the energy there reads ~0% absolute and
    ~sqrt(2) relative."""
    kx, ky = _grid()
    # Truth has a real, small mid/high-|k| component — enough to clear the floor, small enough that
    # it is invisible to any energy-weighted reading.
    truth_frame = np.stack([
        np.sin(kx) + 1e-3 * np.sin(10 * kx + 3 * ky),
        np.cos(ky) + 1e-3 * np.cos(9 * ky - 4 * kx),
    ], axis=-1)
    truth = np.stack([truth_frame, truth_frame], axis=0)
    # The candidate reproduces the large scales exactly and replaces the small-scale content with an
    # orthogonal pattern of the same amplitude: fully decorrelated there.
    pred_frame = np.stack([
        np.sin(kx) + 1e-3 * np.sin(7 * ky - 6 * kx),
        np.cos(ky) + 1e-3 * np.cos(5 * kx + 8 * ky),
    ], axis=-1)
    pred = np.stack([pred_frame, pred_frame], axis=0)

    spectral = _diagnostics(*_pair(truth, pred), FIELDS)["spectral"]
    bands = spectral["bands"]
    relative = spectral["bandsRelative"]

    hit = [b for b, r in enumerate(relative) if r is not None and b >= 2]
    assert hit, relative
    worst = max(hit, key=lambda b: relative[b])
    # Absolute: that band holds a vanishing share of the TRUTH's energy...
    assert spectral["bandsTruthEnergyFrac"][worst] < 1e-4
    # ...while the relative reading is at the fully-decorrelated level.
    assert relative[worst] > 1.2, (bands, relative)
    assert spectral["highWavenumberRelativeError"] is None or spectral["highWavenumberRelativeError"] > 0


def test_float16_storage_would_manufacture_a_relative_signal():
    """The §4.2 trap, tested explicitly.

    Rollout ARTIFACTS are stored float16. Measuring band energy on a float16 surface inflates the
    high-|k| bands of a smooth field by orders of magnitude, which turns bands that are genuinely at
    the round-off floor into bands that clear any fixed floor and report a confident, meaningless
    relative number. The eval path never sees the artifact — it measures the parent's float32 truth —
    and this test pins both halves: the inflation is real, and the shipped path masks those bands.
    """
    truth = _smooth_truth()
    kx, ky = _grid()
    pred = truth + (1e-4 * np.stack([np.sin(12 * kx + 9 * ky), np.sin(11 * ky - 10 * kx)], axis=-1))[None, ...]

    float32 = _diagnostics(*_pair(truth.astype(np.float32).astype(np.float64), pred), FIELDS)["spectral"]
    float16 = _diagnostics(*_pair(truth.astype(np.float16).astype(np.float64), pred), FIELDS)["spectral"]

    masked = [b for b, r in enumerate(float32["bandsRelative"]) if r is None]
    assert masked, float32["bandsTruthEnergyFrac"]

    # The quantizer alone inflates the truth energy of those bands by orders of magnitude.
    inflation = [
        float16["bandsTruthEnergyFrac"][b] / max(float32["bandsTruthEnergyFrac"][b], 1e-300)
        for b in masked
    ]
    assert max(inflation) > 1e3, inflation
    # And that inflation is exactly what would unmask them into a spurious finite reading.
    assert any(float16["bandsRelative"][b] is not None for b in masked)
    # The shipped path measures the float32 surface, so it reports None there.
    for b in masked:
        assert float32["bandsRelative"][b] is None


def test_per_channel_relative_bands_expose_a_breach_the_pooled_read_hides():
    """A field-averaged spectral check hides a per-channel breach when the channels differ in scale.
    One quiet channel wrong at order unity beside a loud, correct one must still be visible."""
    kx, ky = _grid()
    loud = 10.0 * (np.sin(kx) + 1e-2 * np.sin(9 * kx + 2 * ky))
    quiet = 0.1 * (np.cos(ky) + 1e-2 * np.cos(8 * ky - 3 * kx))
    truth_frame = np.stack([loud, quiet], axis=-1)
    truth = np.stack([truth_frame, truth_frame], axis=0)
    # Channel `a` is exact; channel `b`'s small-scale content is replaced by an orthogonal pattern.
    pred_frame = np.stack([loud, 0.1 * (np.cos(ky) + 1e-2 * np.sin(6 * kx + 7 * ky))], axis=-1)
    pred = np.stack([pred_frame, pred_frame], axis=0)

    spectral = _diagnostics(*_pair(truth, pred), FIELDS)["spectral"]
    per_field = spectral["bandsRelativePerField"]

    candidates = [
        b for b in range(8)
        if per_field["b"][b] is not None and per_field["a"][b] is not None
    ]
    assert candidates
    worst = max(candidates, key=lambda b: per_field["b"][b])
    assert per_field["b"][worst] > 1.0, per_field
    # The pooled read is dragged down by the loud, correct channel — which is the whole point.
    assert spectral["bandsRelative"][worst] < per_field["b"][worst]


def test_the_wavenumber_power_law_is_delivered_on_the_scored_surface():
    """The eval half of the power-law reading. The time-axis growth exponent is populated on essentially every scored
    attempt and demonstrably read; the wavenumber-axis reading has to arrive the same way, because
    nothing guarantees an agent invokes an observation tool."""
    kx, ky = _grid()
    # Exact grid modes, so each lands in one band and no leakage mixes the rates: the truth holds
    # 1/w at mode w and the candidate's error holds 0.02*w there, so the relative band error is
    # 0.02*w^2 — a clean power law in |k| with exponent 2.
    modes = (1, 2, 4, 8, 12)
    truth_frame = np.stack([
        sum(np.sin(w * kx) / w for w in modes),
        sum(np.cos(w * ky) / w for w in modes),
    ], axis=-1)
    truth = np.stack([truth_frame, truth_frame], axis=0)
    error = np.stack([
        sum(0.02 * w * np.sin(w * kx + 1.1) for w in modes),
        sum(0.02 * w * np.cos(w * ky + 1.1) for w in modes),
    ], axis=-1)
    pred = truth + error[None, ...]

    diag = _diagnostics(*_pair(truth, pred), FIELDS)
    fit = diag["spectral"]["bandPowerLaw"]
    assert fit is not None, diag["spectral"]
    assert fit["bands"] >= 3
    assert fit["exponent"] > 0          # error grows with wavenumber, relative to the truth's own
    assert 0.0 <= fit["r2"] <= 1.0
    # And it reaches the agent through the sentence, labelled as one reading rather than a verdict.
    assert "relative band error scales as |k|^" in diag["summary"]
    assert "not a power law" in diag["summary"]


def test_the_power_law_declines_to_fit_what_it_cannot_measure():
    # A band-limited truth leaves too few measurable relative bands; an unfittable curve must not be
    # represented by a fitted one.
    truth = _smooth_truth()
    kx, ky = _grid()
    pred = truth + (1e-4 * np.stack([np.sin(12 * kx), np.cos(11 * ky)], axis=-1))[None, ...]
    spectral = _diagnostics(*_pair(truth, pred), FIELDS)["spectral"]
    measurable = [v for v in spectral["bandsRelative"] if v is not None and v > 0]
    if len(measurable) < 3:
        assert spectral["bandPowerLaw"] is None
    else:
        assert spectral["bandPowerLaw"]["bands"] == len(measurable)


def test_diagnostics_supports_1d_3d_and_0d_grids():
    # 1D spatial grid: [T, L, F] -> preds [T, 1, L, F]
    x = 2.0 * np.pi * np.arange(32) / 32.0
    truth_1d = np.stack([
        np.stack([np.sin(x) + 0.2 * np.sin(9 * x), np.cos(x)], axis=-1) * (1.0 + 0.05 * t)
        for t in range(3)
    ], axis=0)
    pred_1d = truth_1d.copy()
    pred_1d[..., 0] += 0.25 + 0.1 * np.sin(10 * x)[None, :]
    diag_1d = _diagnostics(*_pair(truth_1d, pred_1d), FIELDS)
    assert set(diag_1d["perField"]) == set(FIELDS)
    assert diag_1d["perField"]["a"] > 0.2
    assert diag_1d["perField"]["b"] == 0.0
    assert diag_1d["conservation"]["a"] > 0.2
    assert diag_1d["stability"] > 1.0
    assert "worst field: a" in diag_1d["summary"]
    assert len(diag_1d["spectral"]["bands"]) == 8
    assert any(v is not None for v in diag_1d["spectral"]["bandsRelative"])

    # 3D spatial grid: [T, D, H, W, F] -> preds [T, 1, D, H, W, F]
    g = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    zz, yy, xx = np.meshgrid(g, g, g, indexing="ij")
    frame_3d = np.stack([np.sin(xx) + np.cos(yy) + 0.5 * np.sin(zz), np.cos(xx)], axis=-1)
    truth_3d = np.stack([frame_3d, frame_3d * 1.1], axis=0)
    pred_3d = truth_3d.copy()
    pred_3d[..., 1] += 0.5
    diag_3d = _diagnostics(*_pair(truth_3d, pred_3d), FIELDS)
    assert diag_3d["perField"]["a"] == 0.0
    assert diag_3d["perField"]["b"] == 0.5
    assert diag_3d["conservation"]["b"] == 0.5
    assert any(v is not None for v in diag_3d["spectral"]["bandsRelative"])

    # 0D state vector: [T, F] -> preds [T, 1, F]
    truth_0d = np.array([[1.0, 2.0], [1.5, 2.5]], dtype=np.float64)
    pred_0d = np.array([[1.0, 3.0], [1.5, 3.5]], dtype=np.float64)
    diag_0d = _diagnostics(*_pair(truth_0d, pred_0d), FIELDS)
    assert diag_0d["perField"] == {"a": 0.0, "b": 1.0}
    assert diag_0d["conservation"] == {"a": 0.0, "b": 1.0}
    assert "worst field: b" in diag_0d["summary"]
    assert "Nyquist" not in diag_0d["summary"]
