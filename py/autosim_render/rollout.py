"""Post-hoc rollout comparison: model vs real data, error over time.

Fixed framework logic (mirrors the seed
rollout-RMSE harness): given the dataset access code (defines ``load_samples``)
and a simulation's run code (defines ``rollout``), produce its trajectory and
compute per-step RMSE against the ground truth, plus the per-step ground-truth /
prediction fields (channel 0) for animation.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _exec_module(source: str, name: str) -> dict[str, Any]:
    ns: dict[str, Any] = {"__name__": name}
    exec(compile(source, f"<{name}>", "exec"), ns)  # noqa: S102 - data-plane boundary
    return ns


def _rollout_sample(rollout, sample, want_frames: bool):
    """Run one sample's rollout over its horizon. Returns (ok, per_step, frames)."""
    data_out = np.asarray(sample["data_out"], dtype=np.float64)
    horizon = data_out.shape[0]
    expected = (horizon,) + data_out.shape[1:]
    window = np.asarray(sample["data_in"], dtype=np.float64).copy()
    scalars = np.asarray(sample["scalars"], dtype=np.float64)
    dt = float(sample["dt"])

    per_step: list[float] = []
    gt_frames: list[Any] = []
    pred_frames: list[Any] = []
    try:
        traj = rollout(window, scalars, dt, horizon)
    except Exception:  # noqa: BLE001
        return False, per_step, (gt_frames, pred_frames)
    if not isinstance(traj, np.ndarray) or traj.shape != expected:
        return False, per_step, (gt_frames, pred_frames)
    traj = traj.astype(np.float64, copy=False)
    for step in range(horizon):
        pred = traj[step]
        truth = data_out[step]
        if not np.all(np.isfinite(pred)):
            per_step.append(float("nan"))
            break
        per_step.append(float(np.sqrt(np.mean((pred - truth) ** 2))))
        if want_frames:
            gt_frames.append(truth[:, :, 0].tolist())
            pred_frames.append(pred[:, :, 0].tolist())
    return True, per_step, (gt_frames, pred_frames)


def rollout_compare(req: dict[str, Any]) -> dict[str, Any]:
    """Run the post-hoc rollout comparison for one model on one dataset.

    Request: {accessCode, runCode, maxSamples?, framesFrom?}
    Response: {ok, horizon, nSamples, perStepRmse[], meanRmse, frames?, message}
    """
    out: dict[str, Any] = {
        "ok": False, "horizon": 0, "nSamples": 0, "perStepRmse": [],
        "meanRmse": None, "message": "",
    }
    try:
        ns = _exec_module(req["accessCode"], "_access")
        load = ns.get("load_samples")
        if not callable(load):
            out["message"] = "access code defines no load_samples()"
            return out
        data = load()
        samples = list(data.get("val") or []) or list(data.get("train") or [])
        train = list(data.get("train") or [])  # for fit() — these sims are data-calibrated
    except Exception as e:  # noqa: BLE001
        out["message"] = f"access code failed: {type(e).__name__}: {e}"
        return out
    if not samples:
        out["message"] = "no samples loaded"
        return out

    try:
        nm = _exec_module(req["runCode"], "_simulation")
        fn = nm.get("rollout")
        if not callable(fn):
            out["message"] = "simulation defines no callable rollout"
            return out
    except Exception as e:  # noqa: BLE001
        out["message"] = f"simulation compile failed: {type(e).__name__}: {e}"
        return out

    # Data-calibrated sims learn their parameters in fit(train); the eval calls it before
    # rollout, so the animation MUST too. Without it, rollout() runs with
    # uninitialized globals and collapses to a static/default fallback — NOT the sim's real behavior
    # (that bug made the cylinder "diversity" an artifact: distinct sims all rendered the same).
    fit = nm.get("fit")
    if callable(fit) and train:
        try:
            fit(train)
        except Exception as e:  # noqa: BLE001
            out["fitWarning"] = f"fit() failed ({type(e).__name__}: {e}); rendered unfit"

    max_samples = int(req.get("maxSamples", 16))
    samples = samples[:max_samples]
    frames_from = req.get("framesFrom")  # index of the sample to capture frames for

    horizon = int(np.asarray(samples[0]["data_out"]).shape[0])
    per_step_acc = [[] for _ in range(horizon)]
    frames = None
    ok_any = False
    for i, s in enumerate(samples):
        want = frames_from is not None and i == int(frames_from)
        ok, per_step, (gtf, pf) = _rollout_sample(fn, s, want)
        if not ok:
            continue
        ok_any = True
        for k, v in enumerate(per_step):
            if k < horizon and np.isfinite(v):
                per_step_acc[k].append(v)
        if want and gtf:
            frames = {"gt": gtf, "pred": pf}

    if not ok_any:
        out["message"] = "model failed to roll out on all samples (bad shape/type)"
        return out

    per_step_mean = [float(np.mean(v)) if v else float("nan") for v in per_step_acc]
    valid = [v for v in per_step_mean if np.isfinite(v)]
    out.update(
        ok=True,
        horizon=horizon,
        nSamples=len(samples),
        perStepRmse=per_step_mean,
        meanRmse=float(np.mean(valid)) if valid else None,
        message=f"rolled out {len(samples)} samples over {horizon} steps",
    )
    if frames is not None:
        out["frames"] = frames
    return out
