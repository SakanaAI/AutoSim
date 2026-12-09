"""Compact, train-only dataset observations for the observation workbench.

This module is a trusted, stateless data-plane capability.  It executes the
framework-owned dataset access snippet, retains only the requested training
samples, and returns bounded JSON measurements.  It never opens the KB and it
does not persist observations; those remain control-plane responsibilities.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Any

import numpy as np


TOOL_NAME = "profile"
TOOL_VERSION = "observation-profile/4"
VISUAL_TOOL_VERSION = "observation-visual/2"
MAX_SAMPLES = 16
MAX_FRAMES = 64
MAX_VALUES_PER_FIELD = 200_000
MAX_VISUAL_BYTES = 2 * 1024 * 1024
MAX_VISUAL_WIDTH = 1600
MAX_VISUAL_HEIGHT = 1200
def _select_visual_fields(field_measurements: list[dict[str, Any]], limit: int = 3) -> list[int]:
    """Choose visually informative channels without dataset-specific positional assumptions.

    Complete vector groups lead because seeing both components is usually more diagnostic than
    seeing another correlated tensor entry. Remaining slots are ranked by relative temporal change.
    Constant and effectively static fields naturally fall to the bottom.
    """
    ranked = []
    for field in field_measurements:
        temporal = field["temporal"]
        scale = max(float(field["scale"]["standardDeviation"]), 1e-12)
        score = float(temporal["variationRms"]) / scale
        moving = float(temporal["movingSpatialFraction"])
        ranked.append((field["index"], field["role"], score * moving))
    vectors = sorted(
        (item for item in ranked if item[1].get("kind") == "vector_component"),
        key=lambda item: (str(item[1].get("group")), str(item[1].get("component"))),
    )
    chosen = [index for index, _, _ in vectors[:limit]]
    # A pressure field is a scored target of its own. Prefer it to another generic scalar after the
    # velocity components, and never spend a visual slot on a framework-only mask channel.
    pressure = [index for index, _, _ in sorted(
        item for item in ranked if item[1].get("kind") == "pressure_field")]
    by_change = [
        index for index, role, _ in sorted(ranked, key=lambda item: (-item[2], item[0]))
        if role.get("kind") != "mask"
    ]
    for index in pressure + by_change:
        # The limit is checked before each addition: three vector components already fill it.
        if len(chosen) >= limit:
            break
        if index not in chosen:
            chosen.append(index)
    return chosen


def _render_visual_card(
    samples: list[dict[str, Any]], field_names: list[str],
    field_measurements: list[dict[str, Any]], out_path: str, max_frames: int,
) -> dict[str, Any]:
    """Render a deterministic, per-field-normalized view of permitted training data."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = _select_visual_fields(field_measurements)
    full_sequence = np.concatenate((samples[0]["data_in"], samples[0]["data_out"]), axis=0)
    sampled_indices = np.linspace(
        0, full_sequence.shape[0] - 1, min(max_frames, full_sequence.shape[0]), dtype=int,
    )
    sequence = full_sequence[sampled_indices]

    def image_plane(frame: np.ndarray) -> np.ndarray:
        """Reduce a spatial field deterministically to an imshow-compatible plane."""
        plane = np.asarray(frame)
        while plane.ndim > 2:
            plane = plane[plane.shape[0] // 2]
        if plane.ndim == 1:
            plane = plane[None, :]
        if plane.ndim == 0:
            plane = plane.reshape(1, 1)
        return plane

    frame_positions = [
        int(index) for index in sorted(
            set(np.linspace(0, sequence.shape[0] - 1, min(4, sequence.shape[0]), dtype=int)),
        )
    ]
    frame_indices = [int(sampled_indices[position]) for position in frame_positions]
    ncols = len(frame_indices) + 1
    fig, axes = plt.subplots(len(fields), ncols, figsize=(2.45 * ncols, 2.45 * len(fields)), squeeze=False)
    normalizations: list[dict[str, Any]] = []
    for row, field_index in enumerate(fields):
        values = sequence[..., field_index]
        lo, hi = np.quantile(values, [0.02, 0.98])
        if lo < 0 < hi:
            bound = max(abs(float(lo)), abs(float(hi)), 1e-12)
            vmin, vmax, cmap = -bound, bound, "RdBu_r"
        else:
            vmin, vmax, cmap = float(lo), float(hi), "viridis"
            if vmax <= vmin:
                vmax = vmin + max(abs(vmin), 1.0) * 1e-12
        normalizations.append({
            "field": field_names[field_index], "kind": "per-field robust p02-p98",
            "min": _number(vmin), "max": _number(vmax),
        })
        for col, (frame_position, frame_index) in enumerate(zip(frame_positions, frame_indices, strict=True)):
            ax = axes[row, col]
            ax.imshow(
                image_plane(values[frame_position]).T, origin="lower", cmap=cmap,
                vmin=vmin, vmax=vmax, aspect="auto",
            )
            if row == 0:
                ax.set_title(f"train frame {frame_index}")
            ax.set_xticks([])
            ax.set_yticks([])
        delta = values[frame_positions[-1]] - values[frame_positions[0]]
        delta_bound = max(float(np.quantile(np.abs(delta), 0.98)), 1e-12)
        normalizations[-1]["differenceMin"] = _number(-delta_bound)
        normalizations[-1]["differenceMax"] = _number(delta_bound)
        ax = axes[row, -1]
        ax.imshow(
            image_plane(delta).T, origin="lower", cmap="RdBu_r",
            vmin=-delta_bound, vmax=delta_bound, aspect="auto",
        )
        if row == 0:
            ax.set_title("last - first")
        ax.set_xticks([])
        ax.set_yticks([])
        axes[row, 0].set_ylabel(field_names[field_index])
    fig.suptitle("TRAIN-ONLY dataset observation · each row has its own robust color scale")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return {
        **_save_card(fig, plt, out_path),
        "fields": [field_names[index] for index in fields],
        "fieldIndices": fields,
        "frameIndices": frame_indices,
        "sampleIndex": 0,
        "inputFrameCount": int(samples[0]["data_in"].shape[0]),
        "outputFrameCount": int(samples[0]["data_out"].shape[0]),
        "selection": "complete vector components first, then pressure, then relative temporal variation; mask excluded",
        "normalization": normalizations,
        "differencePanel": "last selected train frame minus first selected train frame",
    }


def _save_card(fig: Any, plt: Any, out_path: str) -> dict[str, Any]:
    """Write the figure as a PNG within the size caps and return its artifact metadata."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=120, metadata={"Software": "autosim observation workbench"})
    plt.close(fig)
    with open(out_path, "rb") as artifact:
        artifact_bytes = artifact.read()
    if len(artifact_bytes) < 24 or artifact_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        os.unlink(out_path)
        raise ValueError("visual renderer did not produce a valid PNG header")
    width = int.from_bytes(artifact_bytes[16:20], "big")
    height = int.from_bytes(artifact_bytes[20:24], "big")
    byte_count = len(artifact_bytes)
    if byte_count > MAX_VISUAL_BYTES or width > MAX_VISUAL_WIDTH or height > MAX_VISUAL_HEIGHT:
        os.unlink(out_path)
        raise ValueError(
            f"visual artifact exceeds cap: {width}x{height}, {byte_count} bytes "
            f"(max {MAX_VISUAL_WIDTH}x{MAX_VISUAL_HEIGHT}, {MAX_VISUAL_BYTES} bytes)"
        )
    return {
        "artifact": os.path.basename(out_path),
        "mediaType": "image/png",
        "toolVersion": VISUAL_TOOL_VERSION,
        "sha256": hashlib.sha256(artifact_bytes).hexdigest(),
        "bytes": byte_count,
        "width": width,
        "height": height,
    }


#: Points drawn per series in the time-series card; a longer series is drawn with a stride.
MAX_SERIES_POINTS = 2000


def _render_series_card(
    samples: list[dict[str, Any]], field_names: list[str],
    field_measurements: list[dict[str, Any]], out_path: str, max_frames: int,
) -> dict[str, Any]:
    """The visual card of a time series (no spatial axes, or one grid point): one row per selected field.

    Left: the field over every stored frame of train sample 0, with the end of the input window
    dashed, the p02-p98 band shaded, and the frames of `frameIndices` marked (chosen as in the
    spatial card). Right: the one-frame change x[t+1] - x[t] of the same series. The metadata keeps
    the fields of the spatial card: `normalization` holds the p02-p98 band and the bounds of the
    change panel.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = _select_visual_fields(field_measurements)
    sequence = np.concatenate((samples[0]["data_in"], samples[0]["data_out"]), axis=0)
    total = int(sequence.shape[0])
    input_frames = int(samples[0]["data_in"].shape[0])
    stride = max(1, int(math.ceil(total / MAX_SERIES_POINTS)))
    shown = np.arange(0, total, stride)
    sampled_indices = np.linspace(0, total - 1, min(max_frames, total), dtype=int)
    frame_positions = sorted(set(np.linspace(0, sampled_indices.size - 1, min(4, sampled_indices.size), dtype=int)))
    frame_indices = [int(sampled_indices[position]) for position in frame_positions]

    fig, axes = plt.subplots(
        len(fields), 2, figsize=(9.8, 2.45 * len(fields)), squeeze=False,
        gridspec_kw={"width_ratios": [3, 2]},
    )
    normalizations: list[dict[str, Any]] = []
    for row, field_index in enumerate(fields):
        values = sequence[..., field_index].reshape(total)
        lo, hi = (float(v) for v in np.quantile(values, [0.02, 0.98]))
        if hi <= lo:
            hi = lo + max(abs(lo), 1.0) * 1e-12
        change = np.diff(values)
        bound = max(float(np.quantile(np.abs(change), 0.98)), 1e-12) if change.size else 1e-12
        normalizations.append({
            "field": field_names[field_index], "kind": "per-field robust p02-p98",
            "min": _number(lo), "max": _number(hi),
            "differenceMin": _number(-bound), "differenceMax": _number(bound),
        })
        ax = axes[row, 0]
        ax.axhspan(lo, hi, color="0.92", zorder=0)
        ax.plot(shown, values[shown], color="C0", linewidth=1.0)
        ax.plot(frame_indices, values[frame_indices], "o", color="C3", markersize=3.5)
        ax.axvline(input_frames - 0.5, color="0.3", linestyle="--", linewidth=0.8)
        ax.set_xlim(0, max(total - 1, 1))
        ax.set_ylabel(field_names[field_index])
        if row == 0:
            ax.set_title("train sample 0: input | horizon")
        ax = axes[row, 1]
        if change.size:
            steps = np.arange(1, total)[::stride]
            ax.plot(steps, change[::stride], color="C2", linewidth=0.8)
        ax.axvline(input_frames - 0.5, color="0.3", linestyle="--", linewidth=0.8)
        ax.set_xlim(0, max(total - 1, 1))
        ax.set_ylim(-1.1 * bound, 1.1 * bound)
        if row == 0:
            ax.set_title("x[t+1] - x[t]")
    for ax in axes[-1]:
        ax.set_xlabel("stored frame")
    fig.suptitle("TRAIN-ONLY dataset observation · time series · each row has its own y scale")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return {
        **_save_card(fig, plt, out_path),
        "layout": "time series",
        "fields": [field_names[index] for index in fields],
        "fieldIndices": fields,
        "frameIndices": frame_indices,
        "sampleIndex": 0,
        "inputFrameCount": input_frames,
        "outputFrameCount": int(samples[0]["data_out"].shape[0]),
        "frameStride": stride,
        "selection": "complete vector components first, then pressure, then relative temporal variation; mask excluded",
        "normalization": normalizations,
        "differencePanel": "one-frame change x[t+1] - x[t] of the same train sample over its stored frames",
    }


def _registry_scalar_names(dataset_id: str) -> list[str]:
    """Resolve trusted scalar metadata without duplicating the dataset registry."""
    try:
        from dataset_registry import BUILTIN  # local data-plane SSOT

        spec = BUILTIN.get(dataset_id)
        return list(spec.scalar_names) if spec is not None else []
    except Exception:  # pragma: no cover - registry is optional for embedded consumers
        return []


def _registry_forcing_lead_count(dataset_id: str) -> int | None:
    """Number of scalars before the forcing block, or None for a dataset without forcing scalars.

    A forcing dataset appends (input steps + output steps) * substeps * variables entries after its
    constant and calendar scalars. They are a time series, so they get no per-index statistics."""
    try:
        from dataset_registry import BUILTIN

        spec = BUILTIN.get(dataset_id)
        if spec is None or not getattr(spec, "forcing_scalar_names", None):
            return None
        return len(spec.scalar_names)
    except Exception:  # pragma: no cover - registry is optional for embedded consumers
        return None


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _number(value: Any) -> float:
    """A stable, compact JSON number (and never NaN/Infinity)."""
    value = float(value)
    if not math.isfinite(value):
        return 0.0
    return float(f"{value:.7g}")


def _sample_flat(values: np.ndarray, limit: int) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size <= limit:
        return flat
    stride = int(math.ceil(flat.size / limit))
    return flat[::stride][:limit]


def _field_role(name: str) -> dict[str, Any]:
    """Infer only structural roles encoded by a field name; no physics guessing."""
    short = name.lower()
    if short in {"u", "v", "w"}:
        component = {"u": "x", "v": "y", "w": "z"}[short]
        return {"kind": "vector_component", "group": "velocity", "component": component, "rank": 1}
    if short in {"p", "pressure"}:
        return {"kind": "pressure_field", "group": "pressure", "component": None, "rank": 0}
    match = re.match(r"^(.+)_([xyz]{1,2})$", name, flags=re.IGNORECASE)
    if match:
        group, component = match.groups()
        rank = len(component)
        return {
            "kind": "vector_component" if rank == 1 else "tensor_component",
            "group": group,
            "component": component.lower(),
            "rank": rank,
        }
    if short in {"mask", "obstacle_mask", "solid_mask"}:
        return {"kind": "mask", "group": name, "component": None, "rank": 0}
    return {"kind": "scalar_field", "group": name, "component": None, "rank": 0}


def _spatial_metrics(frames: list[np.ndarray]) -> dict[str, Any]:
    if not frames or frames[0].ndim < 1:
        return {"applicability": "inapplicable", "reason": "no spatial axes"}

    neighbor_corrs: list[float] = []
    gradient_energy = 0.0
    gradient_count = 0
    spectral_centroids: list[float] = []
    high_fractions: list[float] = []
    dominant_frequencies: list[float] = []

    for original in frames:
        frame = np.asarray(original, dtype=np.float64)
        if not np.all(np.isfinite(frame)):
            continue
        # Bound FFT work without changing the native-grid units reported below.
        slices = tuple(slice(None, None, max(1, int(math.ceil(n / 128)))) for n in frame.shape)
        frame = frame[slices]
        for axis, n in enumerate(frame.shape):
            if n < 2:
                continue
            left = np.take(frame, range(n - 1), axis=axis).reshape(-1)
            right = np.take(frame, range(1, n), axis=axis).reshape(-1)
            if left.std() > 0 and right.std() > 0:
                neighbor_corrs.append(float(np.corrcoef(left, right)[0, 1]))
            diff = right - left
            gradient_energy += float(np.dot(diff, diff))
            gradient_count += diff.size

        centered = frame - float(frame.mean())
        if centered.size < 4 or not np.any(centered):
            continue
        power = np.abs(np.fft.rfftn(centered)) ** 2
        grids = np.meshgrid(
            *[np.fft.fftfreq(n) for n in centered.shape[:-1]],
            np.fft.rfftfreq(centered.shape[-1]),
            indexing="ij",
        )
        radius = np.sqrt(sum(g * g for g in grids))
        total = float(power.sum())
        if total <= 0:
            continue
        spectral_centroids.append(float((power * radius).sum() / total))
        high_fractions.append(float(power[radius >= 0.25].sum() / total))
        nonzero = radius > 0
        if np.any(nonzero):
            flat_index = int(np.argmax(np.where(nonzero, power, -1.0)))
            dominant_frequencies.append(float(radius.reshape(-1)[flat_index]))

    if not spectral_centroids:
        return {
            "applicability": "inapplicable",
            "reason": "field is spatially constant or non-finite",
        }
    corr = float(np.mean(neighbor_corrs)) if neighbor_corrs else 0.0
    corr_length = -1.0 / math.log(corr) if 0.0 < corr < 1.0 else 0.0
    dominant = float(np.median(dominant_frequencies)) if dominant_frequencies else 0.0
    return {
        "applicability": "valid",
        "neighborCorrelation": _number(corr),
        "correlationLengthCells": _number(corr_length),
        "gradientRmsPerCell": _number(math.sqrt(gradient_energy / max(gradient_count, 1))),
        "spectralCentroidCyclesPerCell": _number(np.mean(spectral_centroids)),
        "highFrequencyEnergyFraction": _number(np.mean(high_fractions)),
        "dominantWavelengthCells": _number(1.0 / dominant) if dominant > 0 else 0.0,
    }


#: Timepoints at which the k-resolved spectrum is reported (first, middle, last sampled frame), and
#: the number of radial shells it is reduced to. Three is the minimum that shows a RATE rather than a
#: state: two endpoints give a slope with nothing to check it against, and the middle point is what
#: distinguishes steady decay from a transient.
SPECTRAL_TIMEPOINTS = 3
SPECTRAL_BANDS = 10


def _radial_spectrum(frame: np.ndarray, nb: int = SPECTRAL_BANDS
                     ) -> tuple[list[float], list[float | None]] | None:
    """Shell-averaged modal amplitude `sqrt(mean |F(k)|^2)` of one frame, on `nb` linear `|k|` bands.

    Amplitude per MODE, not summed energy per band, so the bands are comparable to each other despite
    holding very different mode counts. Wavenumbers are in cycles per cell, the same unit the scalar
    `spectralCentroidCyclesPerCell` beside it already uses.
    """
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim < 1 or arr.size < 4 or not np.all(np.isfinite(arr)):
        return None
    # Same decimation guard as `_spatial_metrics`: bound the FFT without changing the reported unit.
    arr = arr[tuple(slice(None, None, max(1, int(math.ceil(n / 128)))) for n in arr.shape)]
    centered = arr - float(arr.mean())
    if not np.any(centered):
        return None
    power = np.abs(np.fft.rfftn(centered)) ** 2
    grids = np.meshgrid(
        *[np.fft.fftfreq(n) for n in centered.shape[:-1]],
        np.fft.rfftfreq(centered.shape[-1]),
        indexing="ij",
    )
    radius = np.sqrt(sum(g * g for g in grids))
    top = float(radius.max())
    if not (top > 0):
        return None
    edges = np.linspace(0.0, top, nb + 1)
    centers: list[float] = []
    amplitudes: list[float | None] = []
    for b in range(nb):
        sel = (radius >= edges[b]) & ((radius <= edges[b + 1]) if b == nb - 1 else (radius < edges[b + 1]))
        centers.append(float(0.5 * (edges[b] + edges[b + 1])))
        amplitudes.append(float(math.sqrt(power[sel].mean())) if sel.any() else None)
    return centers, amplitudes


def _spectral_evolution(sequence: np.ndarray, frame_positions: np.ndarray,
                        nb: int = SPECTRAL_BANDS) -> dict[str, Any] | None:
    """The k-resolved spectrum of ONE sample at `SPECTRAL_TIMEPOINTS` times, plus the per-band rate
    implied between the first and last of them.

    `sequence` is `[T, *spatial]` for one field; `frame_positions` are those frames' indices in the
    original trajectory, so the rate is per STORED FRAME and does not silently depend on how many
    frames the profile happened to sample.
    """
    if sequence.shape[0] < SPECTRAL_TIMEPOINTS:
        return None
    picks = np.linspace(0, sequence.shape[0] - 1, SPECTRAL_TIMEPOINTS, dtype=int)
    centers: list[float] | None = None
    rows: list[list[float | None]] = []
    for index in picks:
        measured = _radial_spectrum(sequence[index], nb)
        if measured is None:
            return None
        centers, amplitudes = measured
        rows.append(amplitudes)
    span = float(frame_positions[picks[-1]] - frame_positions[picks[0]])
    rates: list[float | None] = []
    for b in range(nb):
        first, last = rows[0][b], rows[-1][b]
        rates.append(float(math.log(last / first) / span)
                     if span > 0 and first and last and first > 0 and last > 0 else None)
    return {
        "wavenumbersCyclesPerCell": centers,
        "amplitudes": rows,
        "frameIndices": [int(frame_positions[i]) for i in picks],
        "impliedRatePerFrame": rates,
    }


def _merge_spectral_evolution(per_sample: list[dict[str, Any]]) -> dict[str, Any]:
    """Average the per-sample spectra and rates band by band.

    A band that no sample could measure stays `None` rather than becoming 0 — an unmeasured band and
    a band with no amplitude are different statements, and only one of them is a finding.
    """
    def column(values: list[float | None]) -> float | None:
        present = [v for v in values if v is not None and math.isfinite(v)]
        return float(np.mean(present)) if present else None

    first = per_sample[0]
    nb = len(first["wavenumbersCyclesPerCell"])
    return {
        "applicability": "valid",
        "wavenumbersCyclesPerCell": [_number(v) for v in first["wavenumbersCyclesPerCell"]],
        "unit": "modal amplitude sqrt(mean |F(k)|^2) per radial band, mean-removed frame",
        "frameIndices": first["frameIndices"],
        "amplitudes": [
            [column([s["amplitudes"][t][b] for s in per_sample]) for b in range(nb)]
            for t in range(len(first["amplitudes"]))
        ],
        # ln(A_last / A_first) per stored frame: NEGATIVE is damping at that scale, positive is
        # growth. A rate that is not monotone in |k| is a structural statement about the medium that
        # no single-time scalar can carry.
        "impliedRatePerFrame": [column([s["impliedRatePerFrame"][b] for s in per_sample])
                                for b in range(nb)],
        "sampleCount": len(per_sample),
    }


#: A time series (no spatial axes, or one grid point) is measured on all its stored frames, without
#: the `maxFrames` stride, which aliases periods. The first `MAX_SERIES_FRAMES` frames of a sample count.
MAX_SERIES_FRAMES = 4096
#: Periods reported per field, the smallest power fraction a reported period carries, and the
#: shortest series the periodogram is computed for.
SERIES_PERIODS = 3
SERIES_MIN_POWER_FRACTION = 0.01
MIN_SERIES_FRAMES = 8


def _temporal_spectrum(series: list[np.ndarray], dt: float | None) -> dict[str, Any]:
    """Periods and memory of one field of a time series, from all its stored frames.

    `series` holds one 1-D array per sample. The periodogram is the Hann-windowed, zero-padded
    power of each mean-removed sample, averaged over the samples of the most common length. A peak
    is a local maximum at least two frequency bins (2/n cycles per frame) from 0 and from a stronger
    peak; its power fraction is the share of the periodogram within 1/n of it, and a peak under
    `SERIES_MIN_POWER_FRACTION` is not reported. The autocorrelation is the mean over samples of the
    normalized autocorrelation of the mean-removed series.
    """
    lengths = [int(s.size) for s in series]
    # Most common length; the longest of equally common ones.
    n = max(set(lengths), key=lambda length: (lengths.count(length), length)) if lengths else 0
    if n < MIN_SERIES_FRAMES:
        return {"applicability": "inapplicable", "reason": f"fewer than {MIN_SERIES_FRAMES} stored frames"}
    centered = [s - float(s.mean()) for s in series if s.size == n and np.all(np.isfinite(s))]
    centered = [s for s in centered if np.any(s)]
    if not centered:
        return {"applicability": "inapplicable", "reason": "field is constant or non-finite over time"}

    padded = max(8 * n, 4096)
    window = np.hanning(n)
    power = np.mean([np.abs(np.fft.rfft(s * window, padded)) ** 2 for s in centered], axis=0)
    freqs = np.fft.rfftfreq(padded)
    total = float(power.sum())
    lowest = 2.0 / n
    interior = np.arange(1, power.size - 1)
    is_peak = (power[interior] >= power[interior - 1]) & (power[interior] > power[interior + 1])
    candidates = sorted((int(i) for i in interior[is_peak] if freqs[i] >= lowest), key=lambda i: -power[i])
    peaks: list[dict[str, Any]] = []
    chosen: list[float] = []
    for index in candidates:
        f = float(freqs[index])
        if any(abs(f - other) < lowest for other in chosen):
            continue
        chosen.append(f)
        band = np.abs(freqs - f) <= 1.0 / n
        fraction = float(power[band].sum()) / total if total > 0 else 0.0
        if fraction < SERIES_MIN_POWER_FRACTION:
            continue
        entry: dict[str, Any] = {"periodFrames": _number(1.0 / f), "powerFraction": _number(fraction)}
        if dt is not None:
            entry["period"] = _number(dt / f)
        peaks.append(entry)
        if len(peaks) >= SERIES_PERIODS:
            break

    max_lag = n // 2
    acf = np.zeros(max_lag + 1)
    for s in centered:
        full = np.correlate(s, s, mode="full")[n - 1:n + max_lag]
        acf += full / full[0]
    acf /= len(centered)
    below = np.nonzero(acf < math.exp(-1.0))[0]
    return {
        "applicability": "valid",
        "frames": n,
        "sampleCount": len(centered),
        "dominantPeriods": peaks,
        "lag1Autocorrelation": _number(acf[1]) if max_lag >= 1 else 0.0,
        # First lag at which the autocorrelation falls below 1/e; None when it stays above it up to n/2.
        "decorrelationFrames": int(below[0]) if below.size else None,
        "method": "Hann-windowed periodogram of each mean-removed sample over all its stored frames, "
                  "mean over the samples of the most common length; periods in stored frames"
                  + (" and in time units (period = periodFrames * dt)" if dt is not None else ""),
    }


def _failed(dataset_id: str, reason: str) -> dict[str, Any]:
    return {
        "protocol": "autosim.observation/v1",
        "status": "failed",
        "datasetId": dataset_id,
        "toolName": TOOL_NAME,
        "toolVersion": TOOL_VERSION,
        "scope": "train",
        "parameters": {},
        "measurements": {},
        "summary": reason,
        "applicability": {"status": "invalid", "reason": reason},
        "artifactRefs": [],
        "provenance": {"split": "train", "sampleCount": 0},
    }


def _validate_samples(samples: list[dict[str, Any]], field_names: list[str]) -> tuple[list[dict[str, Any]], tuple[int, ...], int]:
    valid: list[dict[str, Any]] = []
    spatial_shape: tuple[int, ...] | None = None
    n_fields = 0
    for sample in samples:
        data_in = np.asarray(sample.get("data_in"), dtype=np.float64)
        data_out = np.asarray(sample.get("data_out"), dtype=np.float64)
        # Zero spatial axes is valid: a time series is [time, field] (spatial shape `()`).
        if data_in.ndim < 2 or data_out.ndim != data_in.ndim:
            raise ValueError("samples must use [time, *spatial, field] arrays")
        if data_in.shape[1:] != data_out.shape[1:]:
            raise ValueError("data_in and data_out dimensions differ")
        shape = tuple(int(n) for n in data_in.shape[1:-1])
        if spatial_shape is not None and shape != spatial_shape:
            raise ValueError("spatial dimensions differ between samples")
        if n_fields and data_in.shape[-1] != n_fields:
            raise ValueError("field dimension differs between samples")
        spatial_shape = shape
        n_fields = int(data_in.shape[-1])
        valid.append({**sample, "data_in": data_in, "data_out": data_out})
    if not valid:
        raise ValueError("training split contains no samples")
    if field_names and len(field_names) != n_fields:
        raise ValueError("fieldNames length does not match the sample field dimension")
    return valid, spatial_shape or (), n_fields


def _application_semantics(dataset_id: str, context: dict[str, Any]) -> dict[str, Any] | None:
    """The `datasetSemantics` block an application supplies for its dataset, or None.

    The application module of the dataset (`dataset_registry.application_for`) may define
    `observation_semantics(dataset_id, context)`. It returns None or
    `{"semantics": <JSON object with a "schema" key>, "summary": [<sentence>, ...]}`; the sentences
    are appended to the observation summary. `context` holds the bounded train samples and what
    this tool measured: `samples`, `fieldNames`, `fieldValues`, `dtValues`, `spatialShape`,
    `scalarRows`, `maxFrames`. Without the registry or a hook there is no block."""
    try:
        import dataset_registry  # noqa: PLC0415 - registry optional for embedded consumers

        app = dataset_registry.application_for(dataset_id)
    except Exception:  # pragma: no cover - registry is optional for embedded consumers
        return None
    hook = getattr(app.module, "observation_semantics", None) if app is not None else None
    return hook(dataset_id, context) if callable(hook) else None


def observe_profile(request: dict[str, Any]) -> dict[str, Any]:
    """Execute a bounded profile request and return ``autosim.observation/v1`` JSON."""
    dataset_id = str(request.get("datasetId") or "")
    if request.get("toolName", TOOL_NAME) != TOOL_NAME:
        return _failed(dataset_id, "unsupported observation tool")
    access_code = request.get("accessCode")
    if not isinstance(access_code, str) or not access_code.strip():
        return _failed(dataset_id, "the dataset has no access code; load its application with --app <dir>, "
                                   "or give a seed with --seed")

    max_samples = min(max(int(request.get("maxSamples", 4)), 1), MAX_SAMPLES)
    max_frames = min(max(int(request.get("maxFrames", 32)), 2), MAX_FRAMES)
    field_names = [str(v) for v in request.get("fieldNames", [])]
    requested_scalar_names = [str(v) for v in request.get("scalarNames", [])]
    scalar_names = requested_scalar_names or _registry_scalar_names(dataset_id)
    scalar_name_source = "request" if requested_scalar_names else ("dataset_registry" if scalar_names else "positional")

    previous_splits = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
    os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = "train"
    try:
        # The reserved execution-global lets framework-owned access code cap expensive
        # decoding without leaking observation state into the evaluator environment.
        # The post-load slice remains the generic safety boundary for other snippets.
        namespace: dict[str, Any] = {
            "__name__": "_observation_access",
            "_AUTOSIM_INTERNAL_OBSERVE_MAX_SAMPLES": max_samples,
        }
        exec(compile(access_code, "<_observation_access>", "exec"), namespace)  # noqa: S102 - trusted KB access code
        load = namespace.get("load_samples")
        if not callable(load):
            return _failed(dataset_id, "the access code of the dataset defines no load_samples(); load its application with --app <dir>, or give a seed with --seed")
        loaded = load()
    except Exception as exc:  # noqa: BLE001 - errors become bounded protocol states
        return _failed(dataset_id, f"dataset access failed ({type(exc).__name__})")
    finally:
        if previous_splits is None:
            os.environ.pop("AUTOSIM_INTERNAL_EVAL_SPLITS", None)
        else:
            os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = previous_splits

    if not isinstance(loaded, dict) or not isinstance(loaded.get("train"), (list, tuple)):
        return _failed(dataset_id, "access code returned no train split")
    try:
        samples, spatial_shape, n_fields = _validate_samples(list(loaded["train"])[:max_samples], field_names)
    except (TypeError, ValueError) as exc:
        return _failed(dataset_id, str(exc))
    if not field_names:
        field_names = [f"field_{index}" for index in range(n_fields)]

    field_values: list[np.ndarray] = []
    field_measurements: list[dict[str, Any]] = []
    total_frames = 0
    input_frame_counts: list[int] = []
    output_frame_counts: list[int] = []
    dt_values: list[float] = []
    spatial_frame_cap = max(1, min(8, max_frames // len(samples)))
    # A time series also gets the temporal spectrum of its stored frames: no spatial axes, or a grid of
    # one point ([1], [1, 1]), which carries no spatial structure. Its dt is the cadence shared by every
    # sample, or None when the samples disagree or give none.
    time_series = int(np.prod(spatial_shape)) == 1
    series_dts = {_number(sample.get("dt")) for sample in samples if _finite_float(sample.get("dt")) is not None}
    series_dt = next(iter(series_dts)) if len(series_dts) == 1 else None

    for field_index, name in enumerate(field_names):
        values: list[np.ndarray] = []
        series: list[np.ndarray] = []
        temporal_stds: list[float] = []
        temporal_deltas: list[float] = []
        moving: list[float] = []
        spatial_frames: list[np.ndarray] = []
        evolution: list[dict[str, Any]] = []
        for sample in samples:
            seq = np.concatenate((sample["data_in"], sample["data_out"]), axis=0)
            if time_series:
                series.append(seq[:MAX_SERIES_FRAMES, ..., field_index].reshape(-1))
            frame_idx = np.linspace(0, seq.shape[0] - 1, min(max_frames, seq.shape[0]), dtype=int)
            selected = seq[frame_idx, ..., field_index]
            measured = _spectral_evolution(selected, frame_idx)
            if measured is not None:
                evolution.append(measured)
            values.append(_sample_flat(selected, max(1, MAX_VALUES_PER_FIELD // len(samples))))
            spatial_flat = selected.reshape(selected.shape[0], -1)
            spatial_stride = max(1, int(math.ceil(spatial_flat.shape[1] / 65_536)))
            temporal_grid = spatial_flat[:, ::spatial_stride]
            temporal_std_grid = temporal_grid.std(axis=0)
            temporal_stds.append(float(np.sqrt(np.mean(temporal_std_grid ** 2))))
            if temporal_grid.shape[0] > 1:
                temporal_deltas.append(float(np.sqrt(np.mean(np.diff(temporal_grid, axis=0) ** 2))))
            frame_scale = max(float(np.std(temporal_grid)), 1e-12)
            moving.append(float(np.mean(temporal_std_grid > frame_scale * 1e-6)))
            sidx = np.linspace(0, selected.shape[0] - 1, min(spatial_frame_cap, selected.shape[0]), dtype=int)
            spatial_frames.extend(selected[sidx])

        all_values = np.concatenate(values)
        field_values.append(all_values)
        q05, median, q95 = np.quantile(all_values, [0.05, 0.5, 0.95])
        std = float(np.std(all_values))
        robust_scale = float(q95 - q05)
        delta_rms = float(np.mean(temporal_deltas)) if temporal_deltas else 0.0
        field_measurements.append({
            "index": field_index,
            "name": name,
            "role": _field_role(name),
            "range": {
                "min": _number(np.min(all_values)), "p05": _number(q05),
                "median": _number(median), "p95": _number(q95), "max": _number(np.max(all_values)),
            },
            "scale": {
                "standardDeviation": _number(std),
                "robustP95MinusP05": _number(robust_scale),
                "rms": _number(np.sqrt(np.mean(all_values ** 2))),
            },
            "temporal": {
                "variationRms": _number(np.mean(temporal_stds)),
                "stepDeltaRms": _number(delta_rms),
                "normalizedStepDelta": _number(delta_rms / max(robust_scale, 1e-12)),
                "movingSpatialFraction": _number(np.mean(moving)),
            },
            "spatialSpectral": _spatial_metrics(spatial_frames),
            # The k-RESOLVED half. `spatialSpectral` above reduces the whole spectrum to scalars at
            # ONE time, and a scale-dependent rate — how fast structure at each wavenumber grows or
            # damps — is a two-dimensional object that no such projection can carry. This is the
            # smallest thing that carries it: the amplitude spectrum at three times plus the rate
            # between the ends.
            "spectralEvolution": (_merge_spectral_evolution(evolution) if evolution else {
                "applicability": "inapplicable",
                "reason": ("no spatial axes" if not spatial_shape else "one grid point") if time_series
                else f"fewer than {SPECTRAL_TIMEPOINTS} usable frames, or a constant field",
            }),
            **({"temporalSpectral": _temporal_spectrum(series, series_dt)} if time_series else {}),
        })

    for sample in samples:
        input_frame_counts.append(int(sample["data_in"].shape[0]))
        output_frame_counts.append(int(sample["data_out"].shape[0]))
        total_frames += min(max_frames, int(sample["data_in"].shape[0] + sample["data_out"].shape[0]))
        try:
            dt_values.append(float(sample.get("dt")))
        except (TypeError, ValueError):
            pass

    constraints: list[dict[str, Any]] = []
    for measurement, values in zip(field_measurements, field_values):
        name = str(measurement["name"])
        lo = float(measurement["range"]["min"])
        hi = float(measurement["range"]["max"])
        std = float(measurement["scale"]["standardDeviation"])
        tolerance = max(abs(lo), abs(hi), 1.0) * 1e-7
        if std <= tolerance:
            constraints.append({"kind": "constant", "fields": [name], "error": _number(std)})
        if lo >= -tolerance:
            constraints.append({"kind": "nonnegative", "fields": [name], "violation": 0.0})
        if lo >= -tolerance and hi <= 1.0 + tolerance:
            constraints.append({"kind": "unit_interval", "fields": [name], "violation": 0.0})

    correlations: list[dict[str, Any]] = []
    for left in range(n_fields):
        for right in range(left + 1, n_fields):
            n = min(field_values[left].size, field_values[right].size)
            a, b = field_values[left][:n], field_values[right][:n]
            denom = float(np.std(a) + np.std(b))
            corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0
            if math.isfinite(corr) and abs(corr) >= 0.5:
                correlations.append({
                    "fields": [field_names[left], field_names[right]],
                    "pearson": _number(corr),
                })
            if denom > 0:
                equal_error = float(np.sqrt(np.mean((a - b) ** 2)) / denom)
                antisymmetric_error = float(np.sqrt(np.mean((a + b) ** 2)) / denom)
                if equal_error <= 1e-3:
                    constraints.append({
                        "kind": "near_equal", "fields": [field_names[left], field_names[right]],
                        "normalizedError": _number(equal_error),
                    })
                elif antisymmetric_error <= 1e-3:
                    constraints.append({
                        "kind": "near_antisymmetric", "fields": [field_names[left], field_names[right]],
                        "normalizedError": _number(antisymmetric_error),
                    })
    correlations.sort(key=lambda item: (-abs(float(item["pearson"])), item["fields"]))
    correlations = correlations[:12]

    scalar_rows: list[np.ndarray] = []
    for sample in samples:
        scalar_rows.append(np.asarray(sample.get("scalars", []), dtype=np.float64).reshape(-1))
    scalar_count = min((row.size for row in scalar_rows), default=0)
    forcing_lead = _registry_forcing_lead_count(dataset_id)
    if forcing_lead is not None:
        scalar_count = min(scalar_count, forcing_lead)
    scalars: list[dict[str, Any]] = []
    for index in range(scalar_count):
        values = np.array([row[index] for row in scalar_rows], dtype=np.float64)
        name = scalar_names[index] if index < len(scalar_names) else f"scalar_{index}"
        scalars.append({
            "index": index, "name": name, "role": "constant_scalar",
            "min": _number(values.min()), "max": _number(values.max()),
            "median": _number(np.median(values)), "standardDeviation": _number(values.std()),
        })

    application_semantics = _application_semantics(dataset_id, {
        "samples": samples, "fieldNames": field_names, "fieldValues": field_values,
        "dtValues": dt_values, "spatialShape": spatial_shape, "scalarRows": scalar_rows,
        "maxFrames": max_frames,
    })
    dataset_semantics = application_semantics.get("semantics") if application_semantics else None

    moving_count = sum(float(f["temporal"]["movingSpatialFraction"]) > 0.01 for f in field_measurements)
    strongest = correlations[0] if correlations else None
    if time_series:
        where = "without spatial axes" if not spatial_shape else f"on one grid point {list(spatial_shape)}"
        summary = f"{n_fields} named fields as a time series {where}; {moving_count}/{n_fields} fields vary over time"
        periods = [
            f"{f['name']} {f['temporalSpectral']['dominantPeriods'][0]['periodFrames']}"
            for f in field_measurements
            if f["temporalSpectral"].get("dominantPeriods")
        ][:3]
        if periods:
            summary += f"; strongest period in stored frames: {', '.join(periods)}"
    else:
        summary = (
            f"{n_fields} named fields on a {len(spatial_shape)}D grid {list(spatial_shape)}; "
            f"{moving_count}/{n_fields} fields vary over time"
        )
    if strongest:
        summary += f"; strongest sampled correlation is {strongest['fields'][0]}~{strongest['fields'][1]} ({strongest['pearson']})"
    summary += f"; {len(constraints)} directly observed constraints"
    for sentence in (application_semantics or {}).get("summary", []):
        summary += f"; {sentence}"

    visual: dict[str, Any] | None = None
    visual_out_path = request.get("visualOutPath")
    if visual_out_path:
        try:
            render = _render_series_card if time_series else _render_visual_card
            visual = render(samples, field_names, field_measurements, str(visual_out_path), max_frames)
        except Exception as exc:  # noqa: BLE001 - requested automatic evidence must fail closed
            return _failed(
                dataset_id,
                f"train-only visual observation failed ({type(exc).__name__}: {str(exc)[:200]})",
            )

    return {
        "protocol": "autosim.observation/v1",
        "status": "complete",
        "datasetId": dataset_id,
        "toolName": TOOL_NAME,
        "toolVersion": TOOL_VERSION,
        "scope": "train",
        "parameters": {"maxSamples": max_samples, "maxFrames": max_frames},
        "measurements": {
            "dimensions": {
                "layout": ["time", *[f"space_{i}" for i in range(len(spatial_shape))], "field"],
                "spatialShape": list(spatial_shape), "spatialRank": len(spatial_shape),
                "fieldCount": n_fields, "inputFrames": sorted(set(input_frame_counts)),
                "outputFrames": sorted(set(output_frame_counts)),
            },
            "fields": field_measurements,
            "scalars": scalars,
            "constraints": constraints[:32],
            "correlations": correlations,
            **({"datasetSemantics": dataset_semantics} if dataset_semantics is not None else {}),
            **({"visual": visual} if visual is not None else {}),
        },
        "summary": summary,
        "applicability": {"status": "valid", "reason": "finite train samples available"},
        "artifactRefs": [visual["artifact"]] if visual is not None else [],
        "provenance": {
            "datasetId": dataset_id, "split": "train", "sampleCount": len(samples),
            "sampleIdsExposed": False, "sampledFrameCount": total_frames,
            "fieldNames": field_names,
            "dt": {
                "min": _number(min(dt_values)) if dt_values else 0.0,
                "max": _number(max(dt_values)) if dt_values else 0.0,
                "meaning": "stored-frame cadence",
            },
            "sampling": "deterministic bounded stride",
            "maxValuesPerField": MAX_VALUES_PER_FIELD,
            "scalarNameSource": scalar_name_source,
        },
    }
