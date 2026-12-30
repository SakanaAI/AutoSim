"""Hermetic exact-rollout candidate-card tests."""

from __future__ import annotations

import numpy as np
import pytest

from autosim_render.candidate_panel import candidate_panel


def test_candidate_panel_replays_uvp_and_excludes_mask(tmp_path):
    y, x = np.meshgrid(np.arange(8), np.arange(12), indexing="ij")
    truth = []
    pred = []
    for step in range(8):
        phase = 2 * np.pi * (x / 12 - step / 8)
        mask = ((x - 3) ** 2 + (y - 4) ** 2 <= 4).astype(float)
        frame = np.stack([np.sin(phase), np.cos(phase), 0.3 * np.sin(phase), mask], axis=-1)
        truth.append(frame)
        pred.append(frame + np.stack([
            0.02 * np.ones_like(x), 0.01 * np.sin(phase), 0.04 * np.cos(phase), np.zeros_like(x),
        ], axis=-1))
    artifact = tmp_path / "wake_sim-s001.npz"
    np.savez_compressed(
        artifact, artifact_version=np.int64(2), n_samples=np.int64(1),
        truth_0=np.asarray(truth, dtype=np.float16), pred_0=np.asarray(pred, dtype=np.float16),
        finite_steps=np.array([8]), field_names=np.array(["u", "v", "p", "mask"], dtype=object),
        simulation_id=np.array("wake_sim-s001"), dataset_id=np.array("wake_sim"),
    )
    out = tmp_path / "candidate_residual.png"
    result = candidate_panel({"artifactPath": str(artifact), "outPath": str(out)})

    assert result["ok"], result["message"]
    assert result["fields"] == ["u", "v", "p"]
    assert result["fieldIndices"] == [0, 1, 2]
    assert result["source"] == "exact scored selection-rollout replay"
    assert result["toolVersion"] == "candidate-residual-visual/2"
    assert result["pressureGaugeAlignedFields"] == ["p"]
    assert result["width"] <= 1600 and result["height"] <= 1200
    assert result["bytes"] == out.stat().st_size
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("mode, aligned", [("gauge", ["p"]), ("absolute", [])])
def test_candidate_panel_honors_the_stored_pressure_mode(tmp_path, mode, aligned):
    truth = np.zeros((3, 5, 6, 3), dtype=np.float64)
    truth[..., 2] = np.arange(6)[None, None, :]
    pred = truth.copy()
    pred[..., 2] += np.array([100.0, -20.0, 7.0])[:, None, None]
    artifact = tmp_path / "gauge.npz"
    np.savez_compressed(
        artifact, artifact_version=np.int64(6), pressure_mode=np.array(mode), n_samples=np.int64(1),
        truth_0=truth, pred_0=pred, finite_steps=np.array([3]),
        field_names=np.array(["u", "v", "p"], dtype=object),
    )
    result = candidate_panel({"artifactPath": str(artifact), "outPath": str(tmp_path / "gauge.png")})
    assert result["ok"]
    assert result["pressureGaugeAlignedFields"] == aligned


def test_candidate_panel_draws_a_time_series_without_spatial_axes(tmp_path):
    """[steps, field] rollouts (no spatial axis) get the card as one grid point, residual curves included."""
    t = np.arange(24, dtype=np.float64)
    truth = np.stack([np.sin(2 * np.pi * t / 12), np.cos(2 * np.pi * t / 12)], axis=-1)
    artifact = tmp_path / "series.npz"
    np.savez_compressed(
        artifact, artifact_version=np.int64(2), n_samples=np.int64(1),
        truth_0=truth, pred_0=0.9 * truth, finite_steps=np.array([24]),
        field_names=np.array(["eta", "zeta"], dtype=object),
    )
    out = tmp_path / "series.png"
    result = candidate_panel({"artifactPath": str(artifact), "outPath": str(out)})
    assert result["ok"], result["message"]
    assert result["fields"] == ["eta", "zeta"]
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_candidate_panel_rejects_too_short_artifact(tmp_path):
    artifact = tmp_path / "short.npz"
    np.savez_compressed(
        artifact, n_samples=np.int64(1), truth_0=np.zeros((1, 2, 2, 2)),
        pred_0=np.zeros((1, 2, 2, 2)), finite_steps=np.array([1]),
    )
    result = candidate_panel({"artifactPath": str(artifact), "outPath": str(tmp_path / "out.png")})
    assert result["ok"] is False
    assert "fewer than two" in result["message"]


def test_candidate_panel_dpi_lowers_resolution_and_is_clamped(tmp_path):
    truth = np.random.default_rng(0).normal(size=(4, 16, 12, 2))
    pred = truth + 0.1
    artifact = tmp_path / "dpi.npz"
    np.savez_compressed(
        artifact, artifact_version=np.int64(2), n_samples=np.int64(1),
        truth_0=truth, pred_0=pred, finite_steps=np.array([4]),
        field_names=np.array(["a", "b"], dtype=object),
    )
    full = candidate_panel({"artifactPath": str(artifact), "outPath": str(tmp_path / "full.png")})
    small = candidate_panel({"artifactPath": str(artifact), "outPath": str(tmp_path / "small.png"), "dpi": 50})
    floor = candidate_panel({"artifactPath": str(artifact), "outPath": str(tmp_path / "floor.png"), "dpi": 1})
    assert full["ok"] and small["ok"] and floor["ok"]
    assert small["width"] < full["width"] and small["bytes"] < full["bytes"]
    # The resolution is clamped to [40, 100]: a request below the floor renders at 40 dpi.
    assert floor["width"] == round(14 * 40)


def test_candidate_panel_quantize_reduces_bytes_with_a_palette(tmp_path):
    rng = np.random.default_rng(0)
    truth = rng.standard_normal((4, 64, 96, 3))
    pred = truth + 0.1 * rng.standard_normal(truth.shape)
    artifact = tmp_path / "noise.npz"
    np.savez_compressed(
        artifact, artifact_version=np.int64(2), n_samples=np.int64(1),
        truth_0=truth, pred_0=pred, finite_steps=np.array([4]),
        field_names=np.array(["a", "b", "c"], dtype=object),
    )
    rgb = candidate_panel({"artifactPath": str(artifact), "outPath": str(tmp_path / "rgb.png"), "dpi": 56})
    palette = candidate_panel({
        "artifactPath": str(artifact), "outPath": str(tmp_path / "palette.png"), "dpi": 56, "quantize": True,
    })
    assert rgb["ok"] and palette["ok"]
    assert (rgb["width"], rgb["height"]) == (palette["width"], palette["height"])
    assert palette["bytes"] < rgb["bytes"]
    from PIL import Image

    with Image.open(tmp_path / "palette.png") as image:
        assert image.mode == "P"
