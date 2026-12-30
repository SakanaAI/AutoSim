"""Compact candidate residual card replayed from the evaluator's retained rollout.

Unlike ``error_panel``, this renderer never imports or executes candidate code and never reloads a
trajectory.  Its only array source is the exact selection-rollout artifact.  The PNG is a
bounded, viewer-only diagnostic: metrics and selection must continue to use scorer-owned fp32/fp64
values rather than the artifact's fp16 display frames.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


@dataclass
class ResidualPanel:
    """The retained case an application's `residual_panel` draws (docs/applications.md)."""

    art: Any                    # the retained rollout archive
    truth: np.ndarray           # [steps, *spatial, field], float64, finite steps only
    pred: np.ndarray
    history: np.ndarray | None  # the input window of the same case, or None
    scalars: np.ndarray
    names: list[str]            # field names
    steps: int
    dataset_label: str          # the title the caller chose
    simulation_label: str


def _renderer_for(dataset_id: str):
    """The application renderer module of a dataset (`<app_dir>/render/<render_kind>.py`), or None.

    The registry knows the dataset when its application directory is loaded (`AUTOSIM_APP_DIR`)."""
    try:
        import dataset_registry  # noqa: PLC0415 - py/ is the working directory of autosim_render
    except ImportError:
        return None
    spec = dataset_registry.BUILTIN.get(str(dataset_id))
    kind = getattr(spec, "render_kind", "") if spec is not None else ""
    app_dir = getattr(spec, "app_dir", "") if spec is not None else ""
    if not kind or not app_dir:
        return None
    path = Path(app_dir) / "render" / f"{kind}.py"
    if not path.is_file():
        raise ValueError(f"dataset {dataset_id} declares render_kind {kind!r} but {path} does not exist")
    name = "autosim_render_module_" + hashlib.sha1(str(path).encode()).hexdigest()[:12]
    module_spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(module_spec)
    # Registered before it runs, as an imported module is: `dataclasses` (with postponed
    # annotations) and `pickle` look the module up by name.
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


def _app_residual_panel(dataset_id: str):
    """The `residual_panel` function of the dataset's application renderer, or None."""
    module = _renderer_for(dataset_id)
    fn = getattr(module, "residual_panel", None) if module is not None else None
    return fn if callable(fn) else None


def _quantize_png(path: str) -> None:
    """Reduce a PNG to a 256-colour adaptive palette, in place.

    Field panels of noise-like data compress poorly as RGB; the palette image keeps the colour maps
    and the text and is about half the size. No dithering, so flat areas stay flat. Pillow ships
    with Matplotlib.
    """
    from PIL import Image

    with Image.open(path) as image:
        quantized = image.convert("RGB").quantize(colors=256, dither=0)
        quantized.save(path, format="PNG", optimize=True)


MAX_BYTES = 2 * 1024 * 1024
MAX_WIDTH = 1600
MAX_HEIGHT = 1200


def _plane(value: np.ndarray) -> np.ndarray:
    out = np.asarray(value)
    while out.ndim > 2:
        out = out[out.shape[0] // 2]
    if out.ndim == 1:
        out = out[None, :]
    return out


def _scale(truth: np.ndarray) -> tuple[float, float, str]:
    finite = truth[np.isfinite(truth)]
    if not finite.size:
        return -1.0, 1.0, "RdBu_r"
    lo, hi = np.quantile(finite, [0.02, 0.98])
    if lo < 0 < hi:
        bound = max(abs(float(lo)), abs(float(hi)), 1e-12)
        return -bound, bound, "RdBu_r"
    lo, hi = float(lo), float(hi)
    return lo, hi if hi > lo else lo + max(abs(lo), 1.0) * 1e-12, "viridis"


def candidate_panel(request: dict[str, Any]) -> dict[str, Any]:
    artifact_path = str(request.get("artifactPath") or "")
    out_path = str(request.get("outPath") or "")
    if not artifact_path or not out_path:
        return {"ok": False, "message": "request needs artifactPath and outPath"}
    try:
        artifact = np.load(artifact_path, allow_pickle=True)
        version = int(artifact["artifact_version"]) if "artifact_version" in artifact else 1
        if version < 1 or int(artifact.get("n_samples", 0)) < 1:
            raise ValueError("artifact contains no replay sample")
        truth = np.asarray(artifact["truth_0"], dtype=np.float64)
        pred = np.asarray(artifact["pred_0"], dtype=np.float64)
        finite_steps = int(artifact["finite_steps"][0]) if "finite_steps" in artifact else truth.shape[0]
        steps = max(0, min(finite_steps, truth.shape[0], pred.shape[0]))
        truth, pred = truth[:steps], pred[:steps]
        # A time series without spatial axes ([steps, field]) is drawn as one grid point.
        if truth.ndim == 2 and pred.ndim == 2:
            truth, pred = truth[:, None, :], pred[:, None, :]
        if steps < 2 or truth.ndim < 3 or truth.shape != pred.shape:
            raise ValueError("artifact has fewer than two aligned finite frames")
        artifact_names = [str(value) for value in artifact.get("field_names", [])]
        names = artifact_names or [str(value) for value in request.get("fieldNames", [])]
        if len(names) != truth.shape[-1]:
            names = [f"field_{index}" for index in range(truth.shape[-1])]
        lowered = [name.strip().lower() for name in names]
        # Absolute pressure frames already carry the scorer's mask and physical spatial mean.
        pressure_fields = ([] if str(artifact.get("pressure_mode", "gauge")) == "absolute" else
                           [index for index, name in enumerate(lowered) if name in {"p", "pressure"}])
        mask_index = lowered.index("mask") if "mask" in lowered else None
        # Match the evaluator's pressure contract: the visual residual must not turn an arbitrary
        # additive pressure gauge into the dominant apparent error.  This is still an exact replay;
        # only the trusted viewer's derived pressure representation is gauge-aligned.
        truth = truth.copy()
        pred = pred.copy()
        for field in pressure_fields:
            for step in range(steps):
                fluid = np.ones(truth.shape[1:-1], dtype=bool)
                if mask_index is not None:
                    fluid = truth[step, ..., mask_index] <= 0.5
                if not fluid.any():
                    continue
                pt = truth[step, ..., field]
                pp = pred[step, ..., field]
                pt = pt - float(np.mean(pt[fluid]))
                pp = pp - float(np.mean(pp[fluid]))
                truth[step, ..., field] = np.where(fluid, pt, 0.0)
                pred[step, ..., field] = np.where(fluid, pp, 0.0)
        fields = [index for index, name in enumerate(names) if name.lower() not in {"mask", "obstacle_mask", "solid_mask"}]
        preferred = [names.index(name) for name in ("u", "v", "p", "pressure") if name in names]
        fields = list(dict.fromkeys(preferred + fields))[:3]
        if not fields:
            raise ValueError("artifact contains no physics field to render")
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "message": f"rollout artifact rejected ({type(exc).__name__}: {exc})"}

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    simulation_id = str(artifact["simulation_id"]) if "simulation_id" in artifact else "candidate"
    dataset_label = str(request.get("datasetLabel") or artifact.get("dataset_id", "dataset"))
    # An application dataset may draw its own card (`residual_panel` in its renderer). The card is
    # saved, bounded and described below exactly like the generic one.
    try:
        app_panel = _app_residual_panel(str(artifact.get("dataset_id", "")))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "message": f"application residual panel unavailable ({type(exc).__name__}: {exc})"}
    if app_panel is not None:
        try:
            drawn = app_panel(ResidualPanel(
                art=artifact, truth=truth, pred=pred,
                history=np.asarray(artifact["data_in_0"], dtype=np.float64) if "data_in_0" in artifact else None,
                scalars=np.asarray(artifact.get("scalars_0", []), dtype=np.float64).reshape(-1), names=names,
                steps=steps, dataset_label=dataset_label,
                simulation_label=str(request.get("simulationLabel") or simulation_id)))
            fig = drawn["figure"]
            fields = [names.index(n) for n in drawn.get("fields", []) if n in names]
            selected_steps = [int(i) for i in drawn.get("frameIndices", [])]
            normalizations = list(drawn.get("normalization", []))
        except Exception as exc:  # noqa: BLE001
            plt.close("all")
            return {"ok": False, "message": f"application residual panel failed ({type(exc).__name__}: {exc})"}
        return _save_panel(fig, request, out_path, version, names, fields, selected_steps, normalizations,
                           pressure_fields, simulation_id)

    selected_steps = [0, steps - 1]
    fig = plt.figure(figsize=(14, 9.5))
    grid = GridSpec(len(fields) + 1, 6, figure=fig, height_ratios=[3] * len(fields) + [1.8])
    normalized_errors: dict[str, list[float]] = {}
    normalizations: list[dict[str, Any]] = []
    for row, field in enumerate(fields):
        field_truth = truth[..., field]
        field_pred = pred[..., field]
        vmin, vmax, cmap = _scale(field_truth)
        error = np.abs(field_pred - field_truth)
        finite_error = error[np.isfinite(error)]
        emax = max(float(np.quantile(finite_error, 0.995)) if finite_error.size else 0.0, 1e-12)
        truth_scale = max(float(np.std(field_truth)), 1e-12)
        normalized_errors[names[field]] = [
            float(np.sqrt(np.mean((field_pred[step] - field_truth[step]) ** 2)) / truth_scale)
            for step in range(steps)
        ]
        normalizations.append({
            "field": names[field], "truthPredictionSharedMin": vmin,
            "truthPredictionSharedMax": vmax, "errorMaxP995": emax,
        })
        for block, step in enumerate(selected_steps):
            for offset, (values, title) in enumerate((
                (field_truth[step], "truth"), (field_pred[step], "simulation"), (error[step], "|residual|"),
            )):
                axis = fig.add_subplot(grid[row, block * 3 + offset])
                if offset == 2:
                    axis.imshow(_plane(values).T, origin="lower", cmap="magma", vmin=0, vmax=emax, aspect="auto")
                else:
                    axis.imshow(_plane(values).T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
                if row == 0:
                    axis.set_title(f"{title}\nstep {step + 1}")
                axis.set_xticks([])
                axis.set_yticks([])
                if offset == 0:
                    axis.set_ylabel(names[field])
    curve = fig.add_subplot(grid[len(fields), :])
    for name, values in normalized_errors.items():
        curve.plot(range(1, steps + 1), values, label=name)
    curve.set_title("per-field residual RMS / training-truth field scale (diagnostic, not a selection score)")
    curve.set_xlabel("stored rollout step")
    curve.set_ylabel("relative residual")
    curve.legend(ncol=len(fields), fontsize=8)
    # `simulationLabel` is the caller's caption for the version; without it the artifact's id is drawn.
    simulation_label = str(request.get("simulationLabel") or simulation_id)
    fig.suptitle(f"{dataset_label} · exact scored-rollout replay · {simulation_label}")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save_panel(fig, request, out_path, version, names, fields, selected_steps, normalizations,
                       pressure_fields, simulation_id)


def _save_panel(fig, request, out_path, version, names, fields, selected_steps, normalizations,
                pressure_fields, simulation_id) -> dict[str, Any]:
    """Save, bound and describe a drawn card (the generic one or an application's)."""
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    # `dpi` lowers the resolution for embedded uses that cap each image's bytes. The
    # default stays 100, the resolution the observation workbench has always delivered.
    try:
        dpi = int(request.get("dpi") or 100)
    except (TypeError, ValueError):
        dpi = 100
    dpi = max(40, min(100, dpi))
    fig.savefig(out_path, dpi=dpi, metadata={"Software": "autosim observation workbench"})
    plt.close(fig)
    if request.get("quantize"):
        _quantize_png(out_path)
    payload = open(out_path, "rb").read()
    width = int.from_bytes(payload[16:20], "big") if payload[:8] == b"\x89PNG\r\n\x1a\n" else 0
    height = int.from_bytes(payload[20:24], "big") if width else 0
    if len(payload) > MAX_BYTES or width > MAX_WIDTH or height > MAX_HEIGHT or not width:
        os.unlink(out_path)
        return {"ok": False, "message": f"rendered artifact exceeds bounds ({width}x{height}, {len(payload)} bytes)"}
    return {
        "ok": True, "path": out_path, "artifact": os.path.basename(out_path),
        "mediaType": "image/png", "toolVersion": "candidate-residual-visual/2",
        "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload),
        "width": width, "height": height, "fields": [names[index] for index in fields],
        "fieldIndices": fields, "frameIndices": selected_steps,
        "source": "exact scored selection-rollout replay", "artifactVersion": version,
        "pressureGaugeAlignedFields": [names[index] for index in pressure_fields],
        "simulationId": simulation_id, "normalization": normalizations,
    }
