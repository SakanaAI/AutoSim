"""The single |error| panel must normalize PER CHANNEL.

An all-channel scale makes single-layout |error| panels render solid black, which reads as
"small error" and is the opposite of the truth. Those panels draw ONE channel; scaled
by the artifact's all-channel `error_vmax`, across the 11 `tensor_ds` channels the largest
per-channel error scale is 1411-1770x channel 0's (concentration, ~1e-3), so channel 0 drew at ~1e-3
of scale. The 3-channel acoustic control has a ratio of exactly 1, which is why it looked fine, and
the all-fields grid was never affected because it already scales per channel.
"""
import numpy as np

from autosim_render.animate import _replay_single_error_scale


def _meta(error_vmax, error_vmax_c=None):
    return {"error_vmax": error_vmax, "error_vmax_c": error_vmax_c}


def test_uses_the_selected_channels_own_scale_when_the_artifact_carries_it():
    # Channel 0 lives at 1e-3; channel 3 at ~2. The all-channel max is useless for channel 0.
    meta = _meta(2.0, [1.4e-3, 1.9, 2.0, 1.7])
    emax, note = _replay_single_error_scale(meta, field=0, n_ch=4)
    assert emax == 1.4e-3            # NOT 2.0 — that is the whole bug
    assert "per-channel" in note

    emax, _ = _replay_single_error_scale(meta, field=2, n_ch=4)
    assert emax == 2.0               # the loud channel still gets its own (equal) scale


def test_multichannel_pre_v4_artifact_falls_back_to_a_disclosed_recompute():
    """An artifact staged before `error_vmax_c` existed has only the all-channel value. Returning
    None makes the renderer derive the scale from THIS channel's frames — an fp16 recompute, which is
    unsound for a diverged rollout, so the panel must SAY it is not the scorer's number."""
    emax, note = _replay_single_error_scale(_meta(2.0, None), field=0, n_ch=11)
    assert emax is None
    assert "fp16" in note


def test_single_channel_artifact_keeps_the_carried_pre_cast_scale():
    """With one channel the all-channel value IS that channel's, computed in fp32 before the fp16
    cast. Nothing may change here: re-deriving it from fp16 frames would be a regression."""
    emax, note = _replay_single_error_scale(_meta(7.25, None), field=0, n_ch=1)
    assert emax == 7.25
    assert "fp16" not in note


def test_out_of_range_channel_does_not_index_past_the_array():
    emax, note = _replay_single_error_scale(_meta(2.0, [1.0, 2.0]), field=9, n_ch=11)
    assert emax is None and "fp16" in note      # degrades to the disclosed recompute, never raises


def test_artifact_records_per_channel_error_scales(tmp_path):
    """End to end: the staged artifact must carry a per-channel scale that actually separates a quiet
    channel from a loud one, and must do so in fp32 (pre-cast), like `error_vmax`."""
    from autosim_eval.rollout_artifact import stage_rollout_artifact

    k, h, w = 4, 8, 8
    truth = np.zeros((k, h, w, 2))
    pred = np.zeros((k, h, w, 2))
    pred[..., 0] = 1e-3          # quiet channel: errors ~1e-3
    pred[..., 1] = 5.0           # loud channel: errors ~5
    rolled = [{"preds": pred.reshape(k, 1, h, w, 2), "shape_ok": True, "finite": True}]
    samples = [{"data_out": truth, "scalars": [], "dt": 0.1, "data_in": truth[:1]}]

    path = str(tmp_path / "a.npz")
    stage_rollout_artifact(path, rolled, samples, {"simulationId": "d-s001"}, {"valRmse": 1.0})
    z = np.load(path, allow_pickle=True)

    assert int(z["artifact_version"]) >= 4
    per_channel = z["error_vmax_c"]
    assert per_channel.dtype == np.float32 and len(per_channel) == 2
    assert abs(float(per_channel[0]) - 1e-3) < 1e-6
    assert abs(float(per_channel[1]) - 5.0) < 1e-6
    # The all-channel value is the loud channel's — which is exactly why the quiet one needs its own.
    assert abs(float(z["error_vmax"]) - 5.0) < 1e-6
