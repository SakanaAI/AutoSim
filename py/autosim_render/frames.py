"""Render static ground-truth-vs-simulation frame PNGs at selected timesteps.

Standalone post-hoc / run-admin tool (NOT wired into the discovery loop): roll a simulation
forward on a real trajectory and savefig a 2-panel [ground truth | simulation] PNG at each
requested step, so a human or an image-capable agent can VISUALLY spot freeze / phase-drift /
nonphysical artifacts that global RMSE buries (e.g. a boundary seam). Reuses animate.py's rollout
+ theme; ground truth and simulation share a color scale so artifacts are directly comparable.

Request:  {datasetId, accessCode?, runCode, outDir, steps?[], nSteps?, nSamples?, field?, seed?,
           simulationId?}
Response: {ok, paths[], count, steps[], meanRmse, message}
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from .animate import _apply_theme, _rollout_frames, _maybe_fit, fit_provenance_fields
from .trajectory import use_access_code

# Default inspection timesteps (0-indexed); the terminal (last valid) step is always added.
DEFAULT_STEPS = [0, 64, 128, 192, 256]


def _select_steps(requested, n_avail: int) -> list[int]:
    """Clamp requested steps to the available frames, always include the terminal step, dedupe+sort."""
    steps = set()
    for s in (requested if requested else DEFAULT_STEPS):
        s = int(s)
        if 0 <= s < n_avail:
            steps.add(s)
    steps.add(n_avail - 1)  # terminal frame — where freeze/drift is clearest
    return sorted(steps)


def _render_sample(dataset_id, fn, n_steps, field, seed, steps_req, theme, out_dir, suffix, sim_label,
                   field_names=None):
    res: dict[str, Any] = {"paths": [], "steps": [], "meanRmse": None, "message": ""}
    try:
        from .trajectory import load_trajectory
        traj = load_trajectory(dataset_id, n_out=n_steps, seed=seed, field_names=field_names)
    except Exception as e:  # noqa: BLE001
        res["message"] = f"trajectory load failed: {type(e).__name__}: {e}"
        return res
    try:
        gt, pred, _errf, rmse = _rollout_frames(fn, traj, n_steps, field)
    except Exception as e:  # noqa: BLE001
        res["message"] = f"rollout failed: {type(e).__name__}: {e}"
        return res
    if len(gt) < 2:
        res["message"] = f"too few valid steps ({len(gt)})"
        return res

    import matplotlib.pyplot as plt

    steps = _select_steps(steps_req, len(gt))
    # Shared scale across GT + sim (and across time) so an artifact reads at the same level as truth.
    vlim = max(float(np.max(np.abs(gt))), float(np.max(np.abs(pred))), 1e-12)
    os.makedirs(out_dir, exist_ok=True)
    for k in steps:
        fig, axs = plt.subplots(1, 2, figsize=(11, 5))
        axs[0].imshow(gt[k].T, cmap=theme["field"], origin="lower", vmin=-vlim, vmax=vlim, aspect="auto")
        axs[1].imshow(pred[k].T, cmap=theme["field"], origin="lower", vmin=-vlim, vmax=vlim, aspect="auto")
        axs[0].set_title("ground truth")
        axs[1].set_title(f"simulation ({sim_label})")
        for ax in axs:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"{dataset_id} · field {field} · step {k + 1}/{len(gt)} · RMSE {rmse[k]:.4g}")
        plt.tight_layout()
        path = os.path.join(out_dir, f"step_{k:03d}{suffix}.png")
        fig.savefig(path, dpi=110)
        plt.close(fig)
        res["paths"].append(path)
        res["steps"].append(k)
    res["meanRmse"] = float(np.mean(rmse))
    res["message"] = f"{len(res['paths'])} frames ({len(gt)} steps rolled)"
    return res


def frames(req: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": False, "paths": [], "count": 0, "steps": [], "meanRmse": None, "message": ""}
    dataset_id = req.get("datasetId")
    field_names = req.get("fieldNames") or None  # per-run layout; None => rule default
    run_code = req.get("runCode")
    out_dir = req.get("outDir")
    n_steps = int(req.get("nSteps", 256))
    n_samples = max(1, int(req.get("nSamples", 1)))
    field = int(req.get("field", 0))
    base_seed = int(req.get("seed", 0))
    steps_req = req.get("steps")
    sim_label = req.get("simulationId", "rollout")
    if not (dataset_id and run_code and out_dir):
        out["message"] = "request needs datasetId, runCode, outDir"
        return out
    use_access_code(dataset_id, req.get("accessCode"))

    ns: dict[str, Any] = {"__name__": "_simulation"}
    try:
        exec(compile(run_code, "<simulation>", "exec"), ns)  # noqa: S102 - trusted framework path
        fn = ns.get("rollout")
        if not callable(fn):
            out["message"] = "simulation defines no callable rollout"
            return out
    except Exception as e:  # noqa: BLE001
        out["message"] = f"simulation compile failed: {type(e).__name__}: {e}"
        return out
    # Calibrate the sim (fit(train)) BEFORE rollout, mirroring the eval — else a fit-dependent sim's
    # frame strip renders its unfitted fallback (same fit-starvation class as animate.py). Best-effort.
    # `field_names` MUST be forwarded: without it fit() calibrates on the rule-default channel
    # layout while the rollout below runs on the request's, so a #15-baked run has its fit() fed 4
    # channels and its rollout 2. The 68958 channel-SSOT trap, one level in — between the fit and the
    # rollout of a single render rather than between viz and eval.
    fit_status, fit_msg = _maybe_fit(ns, dataset_id, n_steps, field_names=field_names)
    out["fitStatus"] = fit_status  # unambiguous even on the no-frames failure return below
    out.update(fit_provenance_fields())
    if fit_msg:
        out["fitWarning"] = fit_msg

    import matplotlib
    matplotlib.use("Agg")  # headless render (set before pyplot is imported by _apply_theme)
    theme = _apply_theme()
    all_paths, all_steps, rmses, msgs = [], [], [], []
    if fit_msg:
        msgs.append(fit_msg)
    for i in range(n_samples):
        # one seed per sample; suffix keeps step files distinct when rendering >1 trajectory.
        suffix = "" if n_samples == 1 else f".s{i}"
        r = _render_sample(dataset_id, fn, n_steps, field, base_seed + i, steps_req, theme, out_dir, suffix, sim_label,
                           field_names=field_names)
        msgs.append(f"s{i}:{r['message']}")
        all_paths.extend(r["paths"])
        if r["meanRmse"] is not None:
            rmses.append(r["meanRmse"])
        if not all_steps and r["steps"]:
            all_steps = r["steps"]

    if not all_paths:
        out["message"] = "; ".join(msgs) or "no frames rendered"
        return out
    # A skipped/failed fit() must survive a SUCCESSFUL render. Read `msgs` only on the
    # failure path above, and a render that produced frames would silently discard "fit() skipped:
    # rendering unfitted" — the one line telling the reader the picture is the UNFITTED fallback.
    # Same silent channel as error_panel.py's discarded `fitWarning`. Carry it as a FIELD,
    # not only as prose, so a consumer can branch on it without parsing a sentence.
    rendered = f"rendered {len(all_paths)} frames from {n_samples} sample(s)"
    out.update(ok=True, paths=all_paths, count=len(all_paths), steps=all_steps,
               meanRmse=float(np.mean(rmses)) if rmses else None,
               message=f"{fit_msg}; {rendered}" if fit_msg else rendered)
    # fitStatus / fitWarning / fit provenance already set right after _maybe_fit (survives both paths).
    return out
