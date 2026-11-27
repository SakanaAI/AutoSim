"""Hermetic tests for `autosim_render animate` — the informative title, the object-mask helper, and the
single layout. Monkeypatches load_trajectory with a synthetic trajectory (no data dependency), so it
exercises the figure layout + the mp4/gif writer without real data.
"""
import os

import numpy as np

from autosim_render import animate as animate_mod
from autosim_render import trajectory as traj_mod

SIM = """
import numpy as np
def rollout(initial_window, scalars, dt, n_steps):
    frame = np.asarray(initial_window, dtype=float)[-1]
    out = []
    for k in range(int(n_steps)):
        frame = np.roll(frame, 1, axis=0)
        out.append(frame.copy())
    return np.stack(out, axis=0)
"""

K, H, W, F = 12, 8, 12, 2


def _fake_traj(dataset_id, n_out=24, seed=0, **kw):
    rng = np.random.default_rng(seed)
    return {
        "data_in": rng.standard_normal((4, H, W, F)),
        "data_out": rng.standard_normal((min(n_out, K), H, W, F)),
        "scalars": np.zeros(1),
        "dt": 1.0,
    }


def test_format_title_names_agent_dataset_step():
    assert animate_mod.format_title("claude", "wake_ds", "ds-s003", 7) == "claude · wake_ds · t=7"


def test_format_title_falls_back_to_sim_label_then_rollout():
    assert animate_mod.format_title(None, "d", "ds-s003", 1) == "ds-s003 · d · t=1"
    assert animate_mod.format_title(None, "d", None, 4) == "rollout · d · t=4"


def test_object_mask_none_without_an_application_hook():
    # A dataset whose application defines no render_object_mask (or no application) has no overlay.
    assert animate_mod._object_mask("layer_ds", H, W) is None


def test_object_mask_comes_from_the_application_hook(monkeypatch):
    import types

    import dataset_registry

    def render_object_mask(dataset_id, h, w):
        m = np.zeros((h, w), dtype=bool)
        m[h // 2, w // 4] = True
        return m

    app = types.SimpleNamespace(module=types.SimpleNamespace(render_object_mask=render_object_mask))
    monkeypatch.setattr(dataset_registry, "application_for", lambda dataset_id: app)
    m = animate_mod._object_mask("wake_ds", H, W)
    assert m is not None and m.shape == (H, W) and bool(m.any())


def _render(tmp_path, layout):
    return animate_mod.animate({
        "datasetId": "d", "runCode": SIM, "outPath": str(tmp_path / "sim.mp4"),
        "nSteps": K, "nSamples": 1, "fps": 4, "layout": layout, "agent": "claude",
        "simulationId": "ds-s001",
    })


def test_animate_single_renders(tmp_path, monkeypatch):
    monkeypatch.setattr(traj_mod, "load_trajectory", _fake_traj)
    out = _render(tmp_path, "single")
    assert out["ok"], out["message"]
    assert out["count"] == 1 and out["format"] in ("mp4", "gif")
    # cache naming <base>.<i>.<ext> is preserved (dashboard association).
    assert os.path.basename(out["paths"][0]).startswith("sim.0.")
    assert os.path.getsize(out["paths"][0]) > 0


def test_reroll_is_flagged_provenance_unverifiable(tmp_path, monkeypatch):
    # A reroll executes the program again on trajectories the loader draws, so it is NOT the scored
    # rollout — it must be flagged, not read as faithful.
    monkeypatch.setattr(traj_mod, "load_trajectory", _fake_traj)
    out = _render(tmp_path, "single")
    assert out["ok"], out["message"]
    assert out["renderSource"] == "reroll"
    assert out["provenanceVerified"] is False


def test_animate_single_layout_still_default(tmp_path, monkeypatch):
    monkeypatch.setattr(traj_mod, "load_trajectory", _fake_traj)
    out = animate_mod.animate({
        "datasetId": "d", "runCode": SIM, "outPath": str(tmp_path / "sim.mp4"),
        "nSteps": K, "nSamples": 1, "fps": 4,  # no layout → single
    })
    assert out["ok"], out["message"]
    assert out["count"] == 1


# Two fit()-dependent sims that share the SAME unfitted fallback (scale=1.0) but calibrate to
# DIFFERENT scales. Without fit they produce identical rollouts (the bug the visualizer found:
# fit-only sims render bit-identical); with fit they must diverge.
SIM_FIT_A = """
import numpy as np
_P = {'scale': 1.0}
def fit(train):
    _P['scale'] = 0.5
def rollout(initial_window, scalars, dt, n_steps):
    last = np.asarray(initial_window, dtype=float)[-1]
    return np.stack([last * _P['scale'] for _ in range(int(n_steps))], axis=0)
"""
SIM_FIT_B = SIM_FIT_A.replace("0.5", "2.0")


def test_maybe_fit_noop_when_sim_defines_no_fit(monkeypatch):
    monkeypatch.setattr(traj_mod, "load_trajectory", _fake_traj)
    ns = {"__name__": "_simulation"}
    exec(compile(SIM, "<s>", "exec"), ns)   # SIM has rollout only, no fit
    assert animate_mod._maybe_fit(ns, "d", K) == ("no_fit_defined", None)
    assert "fit" not in ns or not callable(ns.get("fit"))


def test_maybe_fit_calibrates_before_rollout(monkeypatch):
    # The core fix: calling _maybe_fit runs fit(train), so rollout reflects the FITTED state.
    monkeypatch.setattr(traj_mod, "load_trajectory", _fake_traj)
    traj = _fake_traj("d", n_out=K)

    def frames(code, do_fit):
        ns = {"__name__": "_simulation"}
        exec(compile(code, "<s>", "exec"), ns)
        if do_fit:
            assert animate_mod._maybe_fit(ns, "d", K) == ("fitted", None)   # fit ran cleanly
        gt, pred, ef, rmse = animate_mod._rollout_frames(ns["rollout"], traj, K, 0)
        return np.array(pred)

    # Unfitted: both sims fall back to scale=1.0 → BIT-IDENTICAL (reproduces the reported bug).
    a0, b0 = frames(SIM_FIT_A, False), frames(SIM_FIT_B, False)
    assert np.array_equal(a0, b0)
    # Fitted: fit() calibrates each to a different scale → they DIVERGE (the fix).
    a1, b1 = frames(SIM_FIT_A, True), frames(SIM_FIT_B, True)
    assert not np.array_equal(a1, b1)
    assert float(np.max(np.abs(a1 - b1))) > 0
