"""Regression guard: the render must FAITHFULLY reflect the simulation it is given.

THE SYMPTOM THIS CATCHES: three different-code sims rendered
bit-identical "simulation" panels (s020≡s024 Δ=0). The root cause was the channel
mismatch (viz fed a 2ch input to a 4ch sim → all sims collapsed to the same degenerate
fallback), NOT shared process state (each sim renders in its own subprocess). Either way
the invariant is the same and cheap to guard: two DIFFERENT rollout functions, given the
SAME trajectory, must produce DIFFERENT predicted frames. If they don't, the render is
not reflecting the sim — a bit-identity regression, whatever its cause.

Hermetic: exercises `_rollout_frames` directly with stub rollouts + a stub trajectory —
no dataset, no matplotlib, no subprocess.
"""
import numpy as np

from autosim_render.animate import _rollout_frames


def _stub_traj(n_in=4, n_out=8, h=6, w=5, f=2):
    rng = np.random.default_rng(0)
    n = n_in + n_out
    full = rng.standard_normal((n, h, w, f))
    return {
        "data_in": full[:n_in],
        "data_out": full[n_in:],
        "scalars": np.zeros(1),
        "dt": 0.1,
    }


def test_different_sims_render_different_frames():
    """Two rollouts with distinct dynamics MUST yield distinct predicted frames."""
    traj = _stub_traj()
    n_out = traj["data_out"].shape[0]

    def rollout_a(window, scalars, dt, n_steps):
        last = window[-1]
        return np.stack([last * (1.0 + 0.1 * k) for k in range(n_steps)], axis=0)

    def rollout_b(window, scalars, dt, n_steps):
        last = window[-1]
        return np.stack([last * (1.0 - 0.2 * k) for k in range(n_steps)], axis=0)

    _, pred_a, _, _ = _rollout_frames(rollout_a, traj, n_out, field=0)
    _, pred_b, _, _ = _rollout_frames(rollout_b, traj, n_out, field=0)
    assert len(pred_a) == len(pred_b) >= 2
    a = np.stack(pred_a)
    b = np.stack(pred_b)
    # The whole point: a faithful render reflects the sim, so distinct sims => distinct panels.
    assert not np.allclose(a, b), "render produced identical frames for DIFFERENT sims (bit-identity regression)"


def test_same_sim_renders_reproducibly():
    """Sanity: the SAME rollout on the same trajectory is deterministic (distinctness is
    a real signal, not rollout nondeterminism)."""
    traj = _stub_traj()
    n_out = traj["data_out"].shape[0]

    def rollout(window, scalars, dt, n_steps):
        return np.stack([window[-1] * (1.0 + 0.1 * k) for k in range(n_steps)], axis=0)

    _, p1, _, _ = _rollout_frames(rollout, traj, n_out, field=0)
    _, p2, _, _ = _rollout_frames(rollout, traj, n_out, field=0)
    assert np.allclose(np.stack(p1), np.stack(p2))
