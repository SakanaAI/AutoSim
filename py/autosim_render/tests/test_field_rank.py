"""3D fields must not be silently mis-sliced. `frame[:, :, field]` positionally indexed a 3D
field's Z axis and let imshow read F=4 as RGBA — a plausible, wrong picture. `_field_plane` selects the
channel on the LAST axis, mid-plane-slices a 3D volume, and RAISES on any unhandled rank, so the day a 3D
dataset activates a render fails loudly instead of mislabeling a z-slice."""
import numpy as np
import pytest

from autosim_render import animate as an


def test_field_plane_2d_passthrough():
    frame = np.random.default_rng(0).standard_normal((6, 8, 4))     # [H, W, F]
    assert an._field_plane(frame, 2).shape == (6, 8)


def test_field_plane_3d_takes_midplane_not_channels_as_rgba():
    frame = np.random.default_rng(0).standard_normal((6, 8, 5, 4))  # [X, Y, Z=5, F=4]
    p = an._field_plane(frame, 1)
    assert p.shape == (6, 8)                                        # 2D, NOT [6,8,5] and NOT RGBA
    assert np.allclose(p, frame[..., 1][:, :, 2])                   # the mid Z-plane (5//2 = 2)


def test_field_plane_rank_assertion_is_LOUD():
    frame = np.random.default_rng(0).standard_normal((6, 8, 5, 3, 4))  # 4D spatial + channels
    with pytest.raises(ValueError, match="rank"):
        an._field_plane(frame, 0)


def test_field_is_3d():
    assert an.field_is_3d(np.zeros((6, 8, 4))) is False
    assert an.field_is_3d(np.zeros((6, 8, 5, 4))) is True


def test_grid_renders_a_3d_field_via_midplane(tmp_path, monkeypatch):
    """End-to-end: a synthetic 3D dataset renders (mid-plane) instead of crashing or mislabeling."""
    from autosim_render import trajectory as tm
    X, Y, Z, F, K = 5, 6, 4, 3, 5

    def _t(dataset_id, n_out=24, seed=0, field_names=None, **k):
        rng = np.random.default_rng(seed)
        return {"data_in": rng.standard_normal((4, X, Y, Z, F)),
                "data_out": rng.standard_normal((min(n_out, K), X, Y, Z, F)),
                "scalars": np.zeros(1), "dt": 1.0}

    monkeypatch.setattr(tm, "load_trajectory", _t)
    SIM = ("import numpy as np\n"
           "def rollout(iw, sc, dt, n):\n"
           "    f = np.asarray(iw, dtype=float)[-1]\n"
           "    return np.stack([f * (1 + 0.01 * k) for k in range(int(n))], axis=0)\n")
    out = an.animate({"datasetId": "rt3d", "runCode": SIM, "outPath": str(tmp_path / "g.mp4"),
                      "nSteps": K, "nSamples": 1, "fieldNames": ["a", "b", "c"]})
    assert out["ok"], out["message"]
    assert out["layout"] == "grid"          # 3 channels → grid
    assert out["count"] == 1


# ---- 3D: the drawn plane is the mid-plane of the last spatial axis --------------------------------


def test_field_plane_draws_the_mid_plane_of_the_last_axis():
    frame = np.random.default_rng(0).standard_normal((6, 8, 5, 4))   # [X, Y, Z=5, F=4]
    assert np.allclose(an._field_plane(frame, 1), frame[..., 1][:, :, 2])


def test_slice_caption_names_the_drawn_plane():
    assert an.slice_caption((6, 8, 5)) == " · z=2 mid-plane slice (x-y plane)"
