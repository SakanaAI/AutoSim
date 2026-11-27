"""`frames.py` must calibrate `fit()` on the SAME channel layout it rolls out on.

`frames.py` resolves the run's per-run layout (`fieldNames`), forwards it to `_render_sample` so the
ROLLOUT sees the right channels, and must forward it to `_maybe_fit` as well. Without that, `fit()`
is calibrated on `load_trajectory`'s default layout while `rollout()` sees the run's layout: a dataset
whose default stacks 4 channels and a run that scores 2 give `fit()` 4 channels and `rollout()` 2. A
channel-detecting simulation calibrated on the wrong count then fails in a way that looks plausible.

The test asserts that the channel count reaching `fit()` equals the count reaching `rollout()`.
Asserting that `field_names=` is passed would pass against a `_maybe_fit` that accepted and ignored it.
"""
import numpy as np

from autosim_render import frames as frames_mod
from autosim_render import trajectory as traj_mod

K, H, W = 6, 8, 12

#: Records the channel count each entry point actually received.
#: Stashed on the `autosim_render` PACKAGE, not on this test module: `frames.py` exec's `runCode` in a fresh
#: namespace, and pytest may import this file under a different module name than the sim would resolve
#: (`test_frames_field_names` vs `autosim_render.tests.test_frames_field_names`) — two module objects, two
#: dicts, and a recorder that silently observes nothing. The package is the one name both agree on.
import autosim_render as _pkg

_pkg._SEEN = {}
SEEN = _pkg._SEEN

# `fit()` and `rollout()` each report the trailing (channel) dimension they were handed.
SIM = """
import numpy as np
import autosim_render
SEEN = autosim_render._SEEN

def fit(train):
    SEEN["fit"] = int(np.asarray(train[0]["data_in"]).shape[-1])

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=float)
    SEEN["rollout"] = int(w.shape[-1])
    frame = w[-1]
    out = []
    for _k in range(int(n_steps)):
        frame = np.roll(frame, 1, axis=0)
        out.append(frame.copy())
    return np.stack(out, axis=0)
"""


#: The default layout of the test dataset when a run gives no `fieldNames`.
DEFAULT_CHANNELS = 4


def _channels(dataset_id, field_names):
    """The channels the loader stacks: the run's layout when given, else the dataset default."""
    return len(field_names) if field_names is not None else DEFAULT_CHANNELS


def _fake_traj(dataset_id, n_out=24, seed=0, field_names=None, **kw):
    """A loader that HONOURS `field_names`, like the real one. If a caller omits it, this fake
    silently hands back the rule-default layout — which is precisely how the bug stayed invisible."""
    f = _channels(dataset_id, field_names)
    rng = np.random.default_rng(seed)
    return {
        "data_in": rng.standard_normal((4, H, W, f)),
        "data_out": rng.standard_normal((min(n_out, K), H, W, f)),
        "scalars": np.zeros(1),
        "dt": 1.0,
    }


def test_fit_and_rollout_receive_the_same_channel_layout(tmp_path, monkeypatch):
    """The 68958 shape: a run scored on [u,v] must not have fit() calibrated on [u,v,p,mask]."""
    SEEN.clear()
    assert SEEN is _pkg._SEEN
    monkeypatch.setattr(traj_mod, "load_trajectory", _fake_traj)

    run_layout = ["u", "v"]                       # a #15-baked run: 2 channels
    assert _channels("layout_ds", None) == 4       # ...against a 4-channel rule default
    assert _channels("layout_ds", run_layout) == 2

    out = frames_mod.frames({
        "datasetId": "layout_ds", "runCode": SIM, "outDir": str(tmp_path),
        "steps": [0], "nSteps": K, "field": 0, "simulationId": "sim-x",
        "fieldNames": run_layout,
    })
    assert out["ok"], out["message"]

    assert SEEN.get("rollout") == 2, "the rollout must see the run's own layout"
    # RED before the fix: fit() is handed 4 (the rule default) while the rollout gets 2.
    assert SEEN.get("fit") == 2, (
        f"fit() calibrated on {SEEN.get('fit')} channels but rollout() ran on {SEEN.get('rollout')} — "
        "frames.py dropped field_names on the way to _maybe_fit (68958 channel-SSOT trap)")
    assert SEEN["fit"] == SEEN["rollout"]


def test_default_layout_still_reaches_fit_unchanged(tmp_path, monkeypatch):
    """Negative control: with no `fieldNames`, both paths must see the RULE DEFAULT (4 for layout_ds).

    Guards the fix against over-correction — forwarding must not smuggle a layout where none was asked
    for. This test passes both before and after; it exists so a future 'simplification' that hardcodes a
    channel count fails here rather than silently.
    """
    SEEN.clear()
    monkeypatch.setattr(traj_mod, "load_trajectory", _fake_traj)

    out = frames_mod.frames({
        "datasetId": "layout_ds", "runCode": SIM, "outDir": str(tmp_path),
        "steps": [0], "nSteps": K, "field": 0, "simulationId": "sim-x",
    })
    assert out["ok"], out["message"]
    assert SEEN.get("fit") == 4 and SEEN.get("rollout") == 4, SEEN


# ── the silent channel that let the bug hide ──────────────────────────────────────────

def test_a_skipped_fit_is_reported_on_a_SUCCESSFUL_render(tmp_path, monkeypatch):
    """A `fit()` that never ran must say so even when the render SUCCEEDS.

    Found with the `field_names` omission. `frames.py` appended `fit_msg` to `msgs`,
    then surfaced `msgs` **only on the failure path**:

        if not all_paths:
            out["message"] = "; ".join(msgs) or "no frames rendered"   # <-- the only reader
            return out
        out.update(ok=True, ..., message=f"rendered {n} frames ...")   # <-- msgs DISCARDED

    So on every render that produced frames, `fit() skipped: no train trajectories loaded` — the message
    telling you the picture shows an UNFITTED fallback — was silently dropped. The sibling of the
    `fitWarning`-onto-a-discarded-dict defect of `error_panel.py`.

    A render that quietly shows the unfitted fallback is the fit-starvation class wearing a green tick.
    """
    SEEN.clear()

    def _no_train(dataset_id, n_out=24, seed=0, field_names=None, **kw):
        if seed >= 100_000:                       # animate._FIT_SEED_BASE: the fit() sample seeds
            raise RuntimeError("no train data")
        return _fake_traj(dataset_id, n_out=n_out, seed=seed, field_names=field_names)

    monkeypatch.setattr(traj_mod, "load_trajectory", _no_train)
    out = frames_mod.frames({
        "datasetId": "layout_ds", "runCode": SIM, "outDir": str(tmp_path),
        "steps": [0], "nSteps": K, "field": 0, "simulationId": "sim-x",
    })

    assert out["ok"], out["message"]              # the render SUCCEEDS — that is the point
    assert "fit" in out.get("message", "").lower(), (
        f"a skipped fit() vanished from a successful render: {out.get('message')!r}")
    assert out.get("fitWarning"), "the response must carry the fit status as a field, not only in prose"
