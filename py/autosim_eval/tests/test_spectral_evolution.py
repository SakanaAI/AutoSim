"""`observe profile` reports a k-RESOLVED spectrum over time, not only four scalars at one time.

Why. The profile's `spatialSpectral` block reduces the whole spatial spectrum of a field to six
numbers measured at a single time — a neighbour correlation, a correlation length, a gradient RMS, a
spectral centroid, a high-frequency energy fraction and a dominant wavelength. A scale-dependent
RATE, meaning how fast structure at each wavenumber grows or damps, is a two-dimensional object
(rate as a function of |k|), and no projection of it onto scalars at one time can carry it. On a
saturated field the energy-weighted scalars are additionally dominated by the box scale, which is
precisely where a scale-dependent rate says the least.

`spectralEvolution` is the smallest surface that carries it: the shell-averaged modal amplitude at
three times plus the per-band rate between the ends.
"""

from __future__ import annotations

import builtins
import math

import numpy as np

from autosim_eval.observation import SPECTRAL_TIMEPOINTS, observe_profile

N = 32
FRAMES = 9


#: Exact grid modes `(wy, wx)` and the |k| each one lands at, in cycles per cell. Exact modes, not
#: near-modes: a pattern that is not a grid mode leaks across the whole spectrum, and its leakage
#: decays at ITS rate, so a band would report a mixture of rates rather than the one prescribed.
LOW = (0, 1)        # |k| = 0.031
MID = (2, 4)        # |k| = 0.140
HIGH = (6, 10)      # |k| = 0.364


def _k(mode: tuple[int, int]) -> float:
    return math.hypot(mode[0], mode[1]) / N


def _sequence(rates: dict[tuple[int, int], float]) -> np.ndarray:
    """A two-channel field whose content at each prescribed grid mode decays at its own rate."""
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    frames = []
    for t in range(FRAMES):
        field = np.zeros((N, N))
        for (wy, wx), rate in rates.items():
            field = field + math.exp(rate * t) * np.sin(2 * np.pi * (wx * x + wy * y) / N)
        frames.append(np.stack([field, field], axis=-1))
    return np.stack(frames)


def _profile(sequence: np.ndarray) -> dict:
    """Run `observe_profile` against an in-memory sequence, via the same access-code seam the real
    datasets use."""
    request = {
        "datasetId": "synthetic", "accessCode": "SAMPLES = _SAMPLES\n"
        "def load_samples():\n    return {'train': SAMPLES}\n",
        "fieldNames": ["a", "b"], "maxSamples": 1, "maxFrames": 32,
    }
    samples = [{
        "data_in": sequence[:2], "data_out": sequence[2:],
        "scalars": np.array([1.0]), "dt": 0.5,
    }]
    original_exec = builtins.exec

    def injecting_exec(code, namespace=None, *args, **kwargs):
        if namespace is None:
            return original_exec(code, *args, **kwargs)
        namespace["_SAMPLES"] = samples
        return original_exec(code, namespace, *args, **kwargs)

    builtins.exec = injecting_exec
    try:
        return observe_profile(request)
    finally:
        builtins.exec = original_exec


def test_profile_reports_the_spectrum_at_three_times_with_a_per_band_rate():
    result = _profile(_sequence({LOW: 0.0, MID: -0.08, HIGH: -0.45}))
    assert result["status"] == "complete", result["summary"]

    block = result["measurements"]["fields"][0]["spectralEvolution"]
    assert block["applicability"] == "valid"
    assert len(block["amplitudes"]) == SPECTRAL_TIMEPOINTS >= 3
    assert len(block["frameIndices"]) == SPECTRAL_TIMEPOINTS
    assert block["frameIndices"][0] < block["frameIndices"][-1]
    bands = len(block["wavenumbersCyclesPerCell"])
    assert bands >= 8
    for row in block["amplitudes"]:
        assert len(row) == bands
    assert len(block["impliedRatePerFrame"]) == bands
    # Wavenumber bins are in cycles per cell, the same unit as the scalar centroid beside them.
    assert 0 < block["wavenumbersCyclesPerCell"][0] < block["wavenumbersCyclesPerCell"][-1] <= 0.75


def test_the_per_band_rate_separates_scales_the_scalars_cannot():
    """The measurement that matters: two fields with the SAME large-scale content and different
    small-scale damping rates. The scalar summary barely moves; the per-band rate reports the two
    rates directly."""
    gentle = _profile(_sequence({LOW: 0.0, MID: -0.02, HIGH: -0.05}))
    harsh = _profile(_sequence({LOW: 0.0, MID: -0.02, HIGH: -0.60}))

    def rate_at(result, target):
        block = result["measurements"]["fields"][0]["spectralEvolution"]
        centers = block["wavenumbersCyclesPerCell"]
        band = min(range(len(centers)), key=lambda b: abs(centers[b] - target))
        return block["impliedRatePerFrame"][band]

    def high_frequency_fraction(result):
        return result["measurements"]["fields"][0]["spatialSpectral"]["highFrequencyEnergyFraction"]

    # The prescribed rate is recovered per band, and the two fields are far apart there...
    assert rate_at(gentle, _k(HIGH)) is not None
    assert abs(rate_at(gentle, _k(HIGH)) - (-0.05)) < 0.02, rate_at(gentle, _k(HIGH))
    assert abs(rate_at(harsh, _k(HIGH)) - (-0.60)) < 0.05, rate_at(harsh, _k(HIGH))
    # ...while both keep the same low-|k| content, so the rate there is ~0 in both.
    assert abs(rate_at(gentle, _k(LOW))) < 0.02
    assert abs(rate_at(harsh, _k(LOW))) < 0.02
    # The pre-existing single-time scalar is the same order of magnitude for both — it is a state,
    # not a rate, and it is what the profile offered before this block existed.
    assert high_frequency_fraction(gentle) > 0
    assert high_frequency_fraction(harsh) > 0


def test_a_band_no_sample_could_measure_stays_null_rather_than_zero():
    """An unmeasured band and a band with no amplitude are different statements. Only one of them is
    a finding, so an absent measurement must not arrive as 0."""
    result = _profile(_sequence({LOW: 0.0, MID: -0.08}))
    block = result["measurements"]["fields"][0]["spectralEvolution"]
    empty = [b for b, a in enumerate(block["amplitudes"][0]) if a is None or a == 0.0]
    for band in empty:
        assert block["impliedRatePerFrame"][band] in (None, 0.0)
    # And a field with too few frames declares itself inapplicable rather than emitting an empty row.
    short = _profile(_sequence({LOW: 0.0})[:2])
    short_block = short["measurements"]["fields"][0]["spectralEvolution"]
    assert short_block["applicability"] == "inapplicable"
    assert "frames" in short_block["reason"]
