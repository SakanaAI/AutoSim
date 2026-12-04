"""Run every notebook cell of ``analysis.py`` through ``marimo check`` and ``marimo export html``."""

import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fixtures import make_explanation_run, make_notebook_run, make_paper_run

PY_DIR = Path(__file__).resolve().parents[2]
NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "analysis.py"


def _marimo_cmd(*args: str) -> list[str]:
    return [sys.executable, "-m", "marimo", *args]


def _has_marimo() -> bool:
    try:
        import marimo  # noqa: F401
        return True
    except ImportError:
        return False


def _notebook_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{PY_DIR}{os.pathsep}{existing}" if existing else str(PY_DIR)
    return env


def test_notebook_lint():
    if not _has_marimo():
        pytest.skip("marimo is not installed in this Python environment")
    done = subprocess.run(_marimo_cmd("check", str(NOTEBOOK)), capture_output=True, text=True, env=_notebook_env())
    assert done.returncode == 0 and "error" not in done.stdout.lower(), (NOTEBOOK.name, done.stdout, done.stderr)


@pytest.mark.skipif(not _has_marimo(), reason="marimo is not installed in this Python environment")
def test_analysis_notebook_runs_with_catalog(tmp_path):
    for name, make in {"paper": make_paper_run, "notebook": make_notebook_run, "explained": make_explanation_run}.items():
        make(tmp_path / name)
    (tmp_path / "runs.toml").write_text("".join(f'[[run]]\nkey = "{k}"\npath = "{k}"\n' for k in ("notebook", "paper", "explained")))
    out = tmp_path / "analysis.html"
    done = subprocess.run(
        _marimo_cmd("-q", "export", "html", "--no-sandbox", str(NOTEBOOK), "-o", str(out), "--", "--runs", str(tmp_path / "runs.toml")),
        capture_output=True, text=True, timeout=240, env=_notebook_env(),
    )
    assert done.returncode == 0, done.stderr[-1500:]
    html = out.read_text()
    assert not re.search(r'"ename": "exception"|Traceback', html), done.stderr[-1500:]
    for heading in ("Search Lineage Tree", "Discovery Overview", "Visual", "Quantitative", "Compare (A vs B)", "Equations", "Source"):
        assert heading in html, heading


@pytest.mark.skipif(not _has_marimo(), reason="marimo is not installed in this Python environment")
def test_analysis_notebook_single_run_with_staged_npz(tmp_path):
    """Single-run launch via ``--run <dir>`` (no runs.toml) on a public bundle with rollouts/<id>@<attempt>.npz."""
    root = make_paper_run(tmp_path / "public-run")
    (root / "rollouts").mkdir()
    rng = np.random.default_rng(7)
    truth = rng.uniform(0, 1, size=(6, 8, 8, 2)).astype(np.float16)
    pred = (truth.astype(np.float32) + 0.02).astype(np.float16)
    for vid in ("wave-s001", "wave-s002", "wave-s003"):
        np.savez_compressed(
            root / "rollouts" / f"{vid}@deadbeef.npz",
            truth_0=truth,
            pred_0=pred,
            truth_1=truth,
            pred_1=pred,
            n_samples=np.int64(2),
            field_names=np.array(["u", "v"], dtype=object),
            frame_dtype=np.array("float16"),
            val_per_step_rmse=np.linspace(0.01, 0.05, 6, dtype=np.float64),
            val_per_step_rmse_0=np.linspace(0.01, 0.05, 6, dtype=np.float32),
            error_vmax_c=np.array([0.05, 0.05], dtype=np.float32),
        )
    out = tmp_path / "single.html"
    done = subprocess.run(
        _marimo_cmd("-q", "export", "html", "--no-sandbox", str(NOTEBOOK), "-o", str(out), "--", "--run", str(root)),
        capture_output=True, text=True, timeout=240, env=_notebook_env(),
    )
    assert done.returncode == 0, done.stderr[-1500:]
    html = out.read_text()
    assert not re.search(r'"ename": "exception"|Traceback', html), done.stderr[-1500:]
    assert "Search Lineage Tree" in html
    assert "Quantitative error over forecast horizon" in html


def _early_run(root: Path, admitted: int) -> Path:
    """A run at its first iterations: the explanation fixture cut to ``admitted`` admitted versions."""
    make_explanation_run(root)
    keep = ["wave-s001", "wave-s002"][:admitted]
    conn = sqlite3.connect(root / "kb.sqlite")
    conn.execute(f"DELETE FROM simulations WHERE id NOT IN ({','.join('?' * len(keep)) or 'NULL'})", keep)
    conn.execute("DELETE FROM explanations WHERE simulationId IS NULL OR simulationId NOT IN (%s)" % (",".join("?" * len(keep)) or "NULL"), keep)
    conn.commit()
    conn.close()
    lines = [line for line in (root / "trace.jsonl").read_text().splitlines() if any(f'"simulationId": "{k}"' in line and '"admitted": true' in line for k in keep)]
    (root / "trace.jsonl").write_text("".join(line + "\n" for line in lines))
    return root


@pytest.mark.skipif(not _has_marimo(), reason="marimo is not installed in this Python environment")
@pytest.mark.parametrize("first", ["explained", "one-version", "no-version"])
def test_analysis_notebook_on_each_run_kind(tmp_path, first):
    """Every cell runs on a complete run, a one-version run, and a run with no admitted version yet."""
    make_explanation_run(tmp_path / "explained")
    _early_run(tmp_path / "one-version", 1)
    _early_run(tmp_path / "no-version", 0)
    keys = [first, *[k for k in ("explained", "one-version", "no-version") if k != first]]
    (tmp_path / "runs.toml").write_text("".join(f'[[run]]\nkey = "{k}"\npath = "{k}"\n' for k in keys))
    out = tmp_path / "analysis.html"
    done = subprocess.run(
        _marimo_cmd("-q", "export", "html", "--no-sandbox", str(NOTEBOOK), "-o", str(out), "--", "--runs", str(tmp_path / "runs.toml")),
        capture_output=True, text=True, timeout=240, env=_notebook_env(),
    )
    assert done.returncode == 0, done.stderr[-1500:]
    html = out.read_text()
    assert not re.search(r'"ename": "exception"|Traceback', html), done.stderr[-1500:]
    if first == "no-version":
        assert "Waiting for the first evaluated model" in html
    else:
        assert "Search Lineage Tree" in html and ("wave-s00" in html or "s00" in html)
