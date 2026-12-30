"""Tests for py/autosim_eval/stage_train.py and CLI `stage-train`."""
from __future__ import annotations

import json
import runpy
import sqlite3
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

PY = Path(__file__).resolve().parents[2]
if str(PY) not in sys.path:
    sys.path.insert(0, str(PY))

from autosim_eval.seed.rollout_rmse import score_splits  # noqa: E402
from autosim_eval.simulation_runner import _drive  # noqa: E402
from autosim_eval.stage_train import _stage_rollout, stage_train_workspace  # noqa: E402
from dataset_registry import ProblemSpec  # noqa: E402


_ACCESS_CODE = """
import os
import numpy as np

def load_samples():
    want = set(os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test").split(","))
    if want != {"train"}:
        raise AssertionError(f"expected train-only split request, got {want!r}")
    static_on = os.environ.get("AUTOSIM_INTERNAL_STATIC_FIELDS", "") == "1"
    rng = np.random.default_rng(int(os.environ.get("AUTOSIM_INTERNAL_EVAL_SEED", "0")))
    out = []
    for _ in range(3):
        rec = {
            "data_in": rng.normal(size=(3, 6, 6, 1)).astype(np.float32),
            "data_out": rng.normal(size=(5, 6, 6, 1)).astype(np.float32),
            "scalars": np.array([2.5], dtype=np.float64),
            "dt": 0.2,
        }
        if static_on:
            rec["static_fields"] = np.ones((6, 6, 1), dtype=np.float32)
        out.append(rec)
    return {"train": out}
"""


def _make_kb(tmp_path: Path, static_names: list[str]) -> Path:
    kb = tmp_path / "kb.sqlite"
    conn = sqlite3.connect(kb)
    try:
        conn.execute(
            "CREATE TABLE datasets ("
            "id TEXT PRIMARY KEY, accessCode TEXT, fieldNames TEXT, staticFieldNames TEXT)"
        )
        conn.execute(
            "INSERT INTO datasets VALUES (?, ?, ?, ?)",
            ("scalar_test", _ACCESS_CODE, json.dumps(["u"]), json.dumps(static_names)),
        )
        conn.commit()
    finally:
        conn.close()
    return kb


def test_stage_train_requests_train_only_preserves_static_and_evaluates_candidates(tmp_path):
    kb = _make_kb(tmp_path, ["mask"])
    out_dir = tmp_path / "train_data"
    meta = stage_train_workspace(dataset_id="scalar_test", out_dir=out_dir, kb_path=str(kb), seed=11)

    assert meta["split"] == "train"
    assert meta["n_samples"] == 3
    assert meta["static_field_names"] == ["mask"]
    assert meta["field_names"] == ["u"]
    assert meta["rollout_horizon"] == 5
    for fname in ("train_samples.npz", "metadata.json", "load_train.py", "eval_train.py"):
        assert (out_dir / fname).exists()

    # Load round-trip check
    ns: dict = {}
    exec(compile((out_dir / "load_train.py").read_text(), "load_train.py", "exec"), ns | {"__file__": str(out_dir / "load_train.py")})
    # Invoke load_train.py via subprocess so _DIR uses real __file__
    proc = subprocess.run(
        [sys.executable, "-c", "from load_train import load_train_samples; s = load_train_samples(); assert len(s)==3 and 'static_fields' in s[0]"],
        cwd=out_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0

    # 4-arg rollout script
    cand4 = tmp_path / "cand4.py"
    cand4.write_text(
        "import numpy as np\n"
        "def rollout(w, scalars, dt, n_steps):\n"
        "    last = np.asarray(w)[-1]\n"
        "    return np.repeat(last[None, ...], n_steps, axis=0)\n"
    )
    res4 = subprocess.run(
        [sys.executable, str(out_dir / "eval_train.py"), str(cand4)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    r4 = json.loads(res4.stdout)
    assert r4["shape_ok"] is True
    assert r4["finite"] is True
    assert r4["fit_executed"] is False
    assert isinstance(r4["train_rmse"], float)
    assert "u" in r4["train_rmse_per_channel"]

    # 5-arg + fit() script
    cand5 = tmp_path / "cand5.py"
    cand5.write_text(
        "import numpy as np\n"
        "_K = 0.0\n"
        "def fit(train_samples):\n"
        "    global _K\n"
        "    _K = float(np.mean([s['data_out'].mean() for s in train_samples]))\n"
        "    return f'k={_K:.3f}'\n"
        "def rollout(w, scalars, dt, n_steps, static_fields):\n"
        "    assert static_fields.shape[-1] == 1\n"
        "    last = np.asarray(w)[-1] * 0.0 + _K\n"
        "    return np.repeat(last[None, ...], n_steps, axis=0)\n"
    )
    res5 = subprocess.run(
        [sys.executable, str(out_dir / "eval_train.py"), str(cand5), "--samples", "2", "--horizon", "3"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    r5 = json.loads(res5.stdout)
    assert r5["shape_ok"] is True
    assert r5["finite"] is True
    assert r5["n_samples"] == 2
    assert r5["horizon"] == 3
    assert r5["fit_executed"] is True
    assert r5["fit_return"].startswith("k=")


def test_stage_train_app_dir_does_not_collide_when_autosim_app_dir_already_loaded(tmp_path, monkeypatch):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "__init__.py").write_text(
        "from dataset_registry import ProblemSpec\n"
        "NAME = 'test-app'\n"
        "def problems(_reg):\n"
        "    return [ProblemSpec(problem_id='dummy_ds', well_dataset_name='dummy_ds', "
        "well_access_by_path=True, field_names=['u'], n_steps_input=2, rollout_horizon=4, n_train=1, n_val=1, n_test=1)]\n"
    )
    monkeypatch.setenv("AUTOSIM_APP_DIR", str(app_dir))
    import dataset_registry  # noqa: PLC0415
    dataset_registry.load_application(str(app_dir), registry={})
    # Calling _resolve_spec directly even when AUTOSIM_APP_DIR matches app_dir must not raise
    from autosim_eval.stage_train import _resolve_spec  # noqa: PLC0415
    spec = _resolve_spec("dummy_ds", str(app_dir))
    assert spec.problem_id == "dummy_ds"


def test_stage_train_respects_n_scored_fields_and_access_code(tmp_path):
    app_dir = tmp_path / "app_scored"
    app_dir.mkdir()
    (app_dir / "__init__.py").write_text(
        "from dataset_registry import ProblemSpec\n"
        "NAME = 'scored-app'\n"
        "ACCESS = '''\n"
        "import numpy as np\n"
        "def load_samples():\n"
        "    rng = np.random.default_rng(7)\n"
        "    out = []\n"
        "    for _ in range(2):\n"
        "        out.append({\n"
        "            'data_in': rng.normal(size=(2, 4, 4, 3)).astype(np.float32),\n"
        "            'data_out': rng.normal(size=(3, 4, 4, 3)).astype(np.float32),\n"
        "            'scalars': np.array([1.0], dtype=np.float64),\n"
        "            'dt': 0.1,\n"
        "        })\n"
        "    return {'train': out}\n"
        "'''\n"
        "def problems(_reg):\n"
        "    return [ProblemSpec(problem_id='cyl_mock', well_dataset_name='', "
        "field_names=['u', 'v', 'mask'], n_scored_fields=2, "
        "n_steps_input=2, rollout_horizon=3, n_train=2, n_val=2, n_test=2, access_code=ACCESS)]\n"
    )
    out_dir = tmp_path / "train_scored"
    meta = stage_train_workspace(dataset_id="cyl_mock", out_dir=out_dir, app_dir=str(app_dir), seed=0)
    assert meta["n_scored_fields"] == 2
    assert meta["scored_field_names"] == ["u", "v"]

    # Wrong channel count (2 instead of 3) must fail shape_ok
    bad_shape = tmp_path / "bad_shape.py"
    bad_shape.write_text(
        "import numpy as np\n"
        "def rollout(w, scalars, dt, n_steps):\n"
        "    last = np.asarray(w)[-1, ..., :2]\n"
        "    return np.repeat(last[None, ...], n_steps, axis=0)\n"
    )
    bad = subprocess.run(
        [sys.executable, str(out_dir / "eval_train.py"), str(bad_shape)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert bad.returncode == 1
    assert json.loads(bad.stdout)["shape_ok"] is False

    # Base persistence vs perturbing unscored channel 2 ('mask') by +1000.0 must give identical scored metrics
    cand_base = tmp_path / "cand_base.py"
    cand_base.write_text(
        "import numpy as np\n"
        "def rollout(w, scalars, dt, n_steps):\n"
        "    last = np.asarray(w)[-1]\n"
        "    return np.repeat(last[None, ...], n_steps, axis=0)\n"
    )
    cand_mask = tmp_path / "cand_mask.py"
    cand_mask.write_text(
        "import numpy as np\n"
        "def rollout(w, scalars, dt, n_steps):\n"
        "    out = np.repeat(np.asarray(w)[-1][None, ...], n_steps, axis=0).copy()\n"
        "    out[..., 2] += 1000.0\n"
        "    return out\n"
    )
    r_base = json.loads(subprocess.run([sys.executable, str(out_dir / "eval_train.py"), str(cand_base)], cwd=tmp_path, check=True, capture_output=True, text=True).stdout)
    r_mask = json.loads(subprocess.run([sys.executable, str(out_dir / "eval_train.py"), str(cand_mask)], cwd=tmp_path, check=True, capture_output=True, text=True).stdout)
    assert r_base["n_scored_fields"] == 2
    assert list(r_base["train_rmse_per_channel"].keys()) == ["u", "v"]
    assert abs(r_base["train_rmse"] - r_mask["train_rmse"]) < 1e-12


def _compare_rollout(tmp_path, spec, samples, candidate, horizon):
    """Run the standalone helper and the regular train + val scorer on identical windows."""
    dest = tmp_path / "train_data"
    dest.mkdir(exist_ok=True)
    _stage_rollout(dataset_id=spec.problem_id, dest=dest, train_samples=samples,
                   field_names=spec.field_names, static_field_names=[], scalar_names=[], spec=spec, seed=0)
    script = tmp_path / "candidate.py"
    script.write_text(candidate)
    proc = subprocess.run(
        [sys.executable, str(dest / "eval_train.py"), str(script), "--horizon", str(horizon)],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    local = json.loads(proc.stdout)

    train = [dict(s, data_out=s["data_out"][:horizon]) for s in samples]
    inputs = [dict(data_in=s["data_in"], scalars=s["scalars"], dt=s["dt"],
                   horizon=horizon, expected_step=s["data_out"].shape[1:]) for s in train]
    rolled, _ = _drive(runpy.run_path(str(script))["rollout"], inputs)
    official = score_splits(
        {"train": (rolled, train), "val": deepcopy((rolled, train))},
        field_names=spec.field_names, n_scored_fields=spec.n_scored_fields,
        scoring_profile=spec.scoring_profile(),
    )
    assert local["scored_field_names"] == official["scored_field_names"]
    assert local["train_rmse"] == official["train_rmse"]
    assert local["per_step_rmse"] == official["train_per_step_rmse"]
    assert local["train_rmse_per_channel"] == official["train_rmse_per_channel"]
    for key in ("energy_fraction", "dynamics_penalty", "terminal_state_correlation"):
        assert local[key] == official["train_" + key]
    return local


def test_stage_train_averages_step_rmse_before_samples(tmp_path):
    spec = ProblemSpec(problem_id="steps", field_names=["u"])
    frame = np.linspace(-0.5, 0.5, 16, dtype=np.float32).reshape(1, 4, 4, 1)
    samples = [dict(data_in=frame, data_out=np.repeat(frame, 8, axis=0),
                    scalars=np.array([scale]), dt=1.0) for scale in (0.5, 1.5)]
    candidate = """
import numpy as np
def rollout(w, scalars, dt, n_steps):
    assert w.dtype == np.float64
    out = np.repeat(w, n_steps, axis=0)
"""
    steady = _compare_rollout(tmp_path, spec, samples, candidate + "    return out + 0.05 * scalars[0]\n", 8)
    late = _compare_rollout(tmp_path, spec, samples,
                            candidate + "    out[-1] += 0.24 * scalars[0]\n    return out\n", 8)
    # Pooling squared errors across steps would rank the late error worse (0.24 / sqrt(8)).
    np.testing.assert_allclose([steady["train_rmse"], late["train_rmse"]], [0.05, 0.03], atol=1e-7)
    np.testing.assert_allclose(late["per_step_rmse"], [0.0] * 7 + [0.24], atol=1e-7)


def test_stage_train_applies_pressure_mask_zero_region_and_clamp_on_requested_window(tmp_path):
    spec = ProblemSpec(problem_id="masked", field_names=["u", "p", "mask"],
                       exclude_static_zero_cells=True, metric_kind="custom", app_dir="hidden-path")
    frame = np.ones((4, 4, 3), np.float32)
    frame[..., 1] = np.arange(16).reshape(4, 4)
    frame[..., 2] = 0
    frame[0, 0] = 0
    frame[0, 1, 2] = 1
    truth = np.stack([frame, frame, frame * 50])
    samples = [dict(data_in=frame[None], data_out=truth, scalars=np.array([]), dt=1.0)]
    local = _compare_rollout(tmp_path, spec, samples, """
import numpy as np
def rollout(w, scalars, dt, n_steps):
    out = np.repeat(w, n_steps, axis=0)
    out[:, 0, 0, :] = 1000  # static zero region
    out[:, 1, 1, 0] = 1000  # clipped to 2 over the first two steps
    out[..., 1] += 12       # pressure gauge
    out[:, 0, 1, 1] = 1000  # pressure in a solid cell
    out[..., 2] = 1000      # never score the mask
    return out
""", 2)
    assert local["scored_field_names"] == ["u", "p"]
    np.testing.assert_allclose(local["train_rmse_per_channel"]["u"], 1 / np.sqrt(15))
    assert local["train_rmse_per_channel"]["p"] == 0
    np.testing.assert_allclose(local["train_rmse"], 1 / np.sqrt(15 + 14))
    assert "metric hooks are not run" in local["scoring"]
    assert "hidden-path" not in (tmp_path / "train_data" / "metadata.json").read_text()


def test_stage_train_applies_field_prefix_to_errors_and_diagnostics(tmp_path):
    spec = ProblemSpec(problem_id="prefix", field_names=["u", "auxiliary"], n_scored_fields=1)
    frame = np.arange(32, dtype=np.float32).reshape(4, 4, 2)
    truth = np.stack([frame + i for i in range(20)])
    samples = [dict(data_in=frame[None], data_out=truth, scalars=np.array([]), dt=1.0)]
    local = _compare_rollout(tmp_path, spec, samples, """
import numpy as np
def rollout(w, scalars, dt, n_steps):
    out = np.repeat(w, n_steps, axis=0)
    out[..., 1] = -1000
    return out
""", 20)
    assert local["train_rmse_per_channel"] == {"u": 9.5}
    assert local["dynamics_penalty"] == 1.0
    assert local["energy_fraction"] == 1.0


def test_stage_train_rejects_overflow_at_transport_precision(tmp_path):
    dest = tmp_path / "train_data"
    stage_train_workspace(dataset_id="scalar_test", out_dir=dest, kb_path=str(_make_kb(tmp_path, [])))
    script = tmp_path / "overflow.py"
    script.write_text("import numpy as np\ndef rollout(w, scalars, dt, n_steps):\n"
                      "    return np.full((n_steps, *w.shape[1:]), 1e50)\n")
    proc = subprocess.run([sys.executable, str(dest / "eval_train.py"), str(script)],
                          cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 1
    report = json.loads(proc.stdout)
    assert report["shape_ok"] and not report["finite"]
    assert report["train_rmse"] is None and report["per_step_rmse"] == []


def test_stage_train_predict_single_and_multi_with_extra_outputs(tmp_path):
    predict_access = """
import os
import numpy as np

def load_samples():
    want = set(os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS", "train").split(","))
    if want != {"train"}:
        raise AssertionError(f"expected train-only split request, got {want!r}")
    rng = np.random.default_rng(42)
    x = rng.normal(size=(6, 2))
    y = (2.0 * x[:, :1] - 0.5 * x[:, 1:])
    return {"train": [{"inputs": {"x": x[i]}, "targets": {"y": y[i]}} for i in range(6)]}
"""
    kb = tmp_path / "predict_kb.sqlite"
    conn = sqlite3.connect(kb)
    try:
        conn.execute(
            "CREATE TABLE datasets ("
            "id TEXT PRIMARY KEY, accessCode TEXT, fieldNames TEXT, staticFieldNames TEXT, protocol TEXT)"
        )
        proto = {"kind": "predict", "entry": "predict", "inputs": ["x"], "outputs": ["y"]}
        conn.execute(
            "INSERT INTO datasets VALUES (?, ?, ?, ?, ?)",
            ("pred_single", predict_access, json.dumps(["y"]), json.dumps([]), json.dumps(proto)),
        )

        multi_access = """
import numpy as np
def load_samples():
    rng = np.random.default_rng(9)
    a = rng.normal(size=(5, 2))
    b = rng.normal(size=(5, 2))
    y = a[:, :1] + b[:, 1:]
    return {"train": [{"inputs": {"a": a[i], "b": b[i]}, "targets": {"y": y[i]}} for i in range(5)]}
"""
        proto_multi = {
            "kind": "predict", "entry": "forecast",
            "inputs": ["a", "b"], "outputs": ["y"], "extraOutputs": {"y_sd": "y"},
        }
        conn.execute(
            "INSERT INTO datasets VALUES (?, ?, ?, ?, ?)",
            ("pred_multi", multi_access, json.dumps(["y"]), json.dumps([]), json.dumps(proto_multi)),
        )
        conn.commit()
    finally:
        conn.close()

    # Single input/output predict dataset
    out_single = tmp_path / "ws_single"
    meta = stage_train_workspace(dataset_id="pred_single", out_dir=out_single, kb_path=str(kb), seed=0)
    assert meta["protocol"] == "predict"
    assert meta["entry"] == "predict"
    assert meta["n_samples"] == 6
    assert meta["input_shapes"] == {"x": [2]}
    assert meta["output_shapes"] == {"y": [1]}

    proc = subprocess.run(
        [sys.executable, "-c", "from load_train import load_train_samples; d = load_train_samples(); assert d['inputs']['x'].shape == (6, 2) and d['targets']['y'].shape == (6, 1)"],
        cwd=out_single, check=True, capture_output=True, text=True,
    )
    assert proc.returncode == 0

    cand_single = tmp_path / "cand_predict_single.py"
    cand_single.write_text(
        "import numpy as np\n"
        "_W = None\n"
        "def fit(train):\n"
        "    global _W\n"
        "    _W = np.linalg.lstsq(train['inputs']['x'], train['targets']['y'], rcond=None)[0]\n"
        "    return f'w={_W.ravel().round(3).tolist()}'\n"
        "def predict(x):\n"
        "    return x @ _W\n"
    )
    res = subprocess.run(
        [sys.executable, str(out_single / "eval_train.py"), str(cand_single)],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    rep = json.loads(res.stdout)
    assert rep["protocol"] == "predict"
    assert rep["shape_ok"] is True
    assert rep["finite"] is True
    assert rep["fit_executed"] is True
    assert rep["train_rmse"] < 1e-12
    assert rep["train_normalized_rmse"] < 1e-12

    # Multi-input + custom entry + unscored extraOutputs
    out_multi = tmp_path / "ws_multi"
    meta_m = stage_train_workspace(dataset_id="pred_multi", out_dir=out_multi, kb_path=str(kb), seed=0)
    assert meta_m["protocol"] == "predict"
    assert meta_m["entry"] == "forecast"
    assert meta_m["extra_outputs"] == {"y_sd": "y"}

    bad_extra = tmp_path / "bad_extra.py"
    bad_extra.write_text(
        "def forecast(inputs):\n"
        "    return {'y': inputs['a'][:, :1]}\n"
    )
    res_bad = subprocess.run(
        [sys.executable, str(out_multi / "eval_train.py"), str(bad_extra)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert res_bad.returncode == 1
    assert json.loads(res_bad.stdout)["shape_ok"] is False

    good_multi = tmp_path / "good_multi.py"
    good_multi.write_text(
        "import numpy as np\n"
        "def forecast(inputs):\n"
        "    y = inputs['a'][:, :1] + inputs['b'][:, 1:]\n"
        "    return {'y': y, 'y_sd': np.full_like(y, 100.0)}\n"
    )
    res_good = subprocess.run(
        [sys.executable, str(out_multi / "eval_train.py"), str(good_multi), "--samples", "3"],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    rep_g = json.loads(res_good.stdout)
    assert rep_g["shape_ok"] is True
    assert rep_g["finite"] is True
    assert rep_g["n_samples"] == 3
    assert rep_g["train_rmse"] < 1e-12
    assert list(rep_g["train_rmse_per_channel"].keys()) == ["y"]


def test_stage_train_resolves_predict_app_dir(tmp_path):
    app_dir = tmp_path / "pred_app"
    (app_dir / "access").mkdir(parents=True)
    (app_dir / "descriptions").mkdir(parents=True)
    (app_dir / "descriptions" / "p_toy.md").write_text("predict toy\n")
    (app_dir / "access" / "p.py").write_text(
        "import numpy as np\n"
        "def load_samples():\n"
        "    return {'train': [{'inputs': {'x': np.array([float(i)])}, 'targets': {'y': np.array([2.0 * i])}} for i in range(4)]}\n"
    )
    (app_dir / "__init__.py").write_text(
        "from dataset_registry import ProblemSpec\n"
        "NAME = 'pred-app'\n"
        "def problems(_reg):\n"
        "    return [ProblemSpec(\n"
        "        problem_id='p_toy', well_dataset_name='', protocol='predict',\n"
        "        input_names=['x'], output_names=['y'], access_file='access/p.py',\n"
        "        field_names=['y'],\n"
        "    )]\n"
    )
    out_dir = tmp_path / "ws_app"
    meta = stage_train_workspace(dataset_id="p_toy", out_dir=out_dir, app_dir=str(app_dir), seed=0)
    assert meta["protocol"] == "predict"
    assert meta["n_samples"] == 4
    assert meta["input_shapes"] == {"x": [1]}
