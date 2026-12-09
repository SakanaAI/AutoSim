"""Views defined by an application (`autosim_render.views`): discovery, the check before a run, and
the run of each view of a version from its staged rollout."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

from types import SimpleNamespace

import numpy as np
import pytest

from autosim_eval import app_checks
from autosim_render import views

PY_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _app(tmp_path, source: str, dataset: str = "toy_ds"):
    app = tmp_path / "app"
    (app / "views").mkdir(parents=True)
    (app / "views" / f"{dataset}.py").write_text(textwrap.dedent(source))
    return str(app)


def _rollout(tmp_path, n: int = 2, steps: int = 6, finite=None):
    arrays = {}
    for i in range(n):
        truth = np.linspace(0, 1, steps * 4 * 5 * 2).reshape(steps, 4, 5, 2) + i
        arrays[f"truth_{i}"] = truth.astype(np.float16)
        arrays[f"pred_{i}"] = (truth + 0.1).astype(np.float16)
        arrays[f"data_in_{i}"] = truth[:2].astype(np.float32)
        arrays[f"scalars_{i}"] = np.array([0.5, float(i)])
    arrays.update(n_samples=np.int64(n), dt=np.full(n, 0.25), finite_steps=np.array(finite or [steps] * n),
                  field_names=np.array(["a", "b"], dtype=object), frame_dtype=np.array("float16"),
                  delivered_steps=np.int64(steps), requested_steps=np.int64(steps), val_rmse=np.float64(0.1))
    path = tmp_path / "toy_ds-v1@abcd1234.npz"
    np.savez_compressed(path, **arrays)
    return str(path)


def _run(app, rollout, out, **extra):
    return views.run({"appDir": app, "datasetId": "toy_ds", "outDir": str(out),
                      "versions": [{"id": "toy_ds-v1", "label": "V1", "rollout": rollout,
                                    "metrics": {"valRmse": 0.1}}], **extra})


GOOD = '''
    import json

    def view_means(data, out):
        """Mean of each field over the forecast."""
        rows = [{"case": c.index, "truth": c.truth.mean(axis=(1, 2)).tolist(), "pred": c.pred.mean(axis=(1, 2)).tolist(),
                 "dt": c.dt, "scalars": c.scalars.tolist(), "input": list(c.input.shape)} for c in data.cases]
        (out / "means.json").write_text(json.dumps({"version": data.version, "label": data.label,
                                                    "fields": data.fields, "metrics": data.metrics, "rows": rows}))
        return f"{len(rows)} cases"

    def view_broken(data, out):
        (out / "partial.txt").write_text("started")
        raise ValueError("no such field")

    def view_shapes(data, out):
        print("printed by a view")
        (out / "shapes.csv").write_text(",".join(str(c.pred.shape[0]) for c in data.cases))

    def helper(data, out):
        raise AssertionError("not a view")
'''


def test_run_records_each_view_and_continues_after_a_failure(tmp_path):
    app = _app(tmp_path, GOOD)
    out = tmp_path / "views"
    res = _run(app, _rollout(tmp_path, finite=[6, 3]), out)
    assert res["ok"] is True
    assert [v["name"] for v in res["views"]] == ["means", "broken", "shapes"]
    assert res["views"][0]["title"] == "Mean of each field over the forecast."
    (version,) = res["versions"]
    assert version["error"] is None
    means, broken, shapes = version["views"]
    assert means["error"] is None and means["caption"] == "2 cases"
    assert means["files"] == [{"path": "toy_ds-v1/means/means.json", "kind": "data",
                               "bytes": (out / "toy_ds-v1" / "means" / "means.json").stat().st_size}]
    data = json.loads((out / "toy_ds-v1" / "means" / "means.json").read_text())
    assert data["label"] == "V1" and data["fields"] == ["a", "b"] and data["metrics"] == {"valRmse": 0.1}
    assert data["rows"][1]["scalars"] == [0.5, 1.0] and data["rows"][0]["dt"] == 0.25
    assert data["rows"][0]["input"] == [2, 4, 5, 2]
    assert broken["error"].startswith("ValueError: no such field (")
    assert "toy_ds.py" in broken["error"]
    assert [f["path"] for f in broken["files"]] == ["toy_ds-v1/broken/partial.txt"]
    assert shapes["error"] is None and (out / "toy_ds-v1" / "shapes" / "shapes.csv").read_text() == "6,6"


def test_run_replaces_the_output_of_an_earlier_call(tmp_path):
    app = _app(tmp_path, GOOD)
    out = tmp_path / "views"
    stale = out / "toy_ds-v1" / "means" / "stale.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    _run(app, _rollout(tmp_path), out)
    assert not stale.exists()


def test_a_view_that_runs_too_long_is_stopped(tmp_path):
    app = _app(tmp_path, '''
        import time

        def view_slow(data, out):
            time.sleep(30)

        def view_fast(data, out):
            (out / "ok.txt").write_text("ok")
    ''')
    res = _run(app, _rollout(tmp_path), tmp_path / "views", viewSeconds=0.5)
    slow, fast = res["versions"][0]["views"]
    assert slow["error"] == "timed out after 0.5 s" and slow["seconds"] < 5
    assert fast["error"] is None and fast["files"]


def test_a_view_over_the_output_limit_loses_its_files(tmp_path, monkeypatch):
    monkeypatch.setattr(views, "MAX_VIEW_BYTES", 10)
    app = _app(tmp_path, '''
        def view_big(data, out):
            (out / "big.txt").write_text("x" * 100)
    ''')
    res = _run(app, _rollout(tmp_path), tmp_path / "views")
    (big,) = res["versions"][0]["views"]
    assert "over the limit" in big["error"] and big["files"] == []
    assert not (tmp_path / "views" / "toy_ds-v1" / "big").exists()


def test_an_unreadable_rollout_is_a_version_error(tmp_path):
    app = _app(tmp_path, GOOD)
    res = _run(app, str(tmp_path / "missing.npz"), tmp_path / "views")
    assert res["ok"] is True
    assert res["versions"][0]["error"].startswith("cannot read the staged rollout")
    assert res["versions"][0]["views"] == []


@pytest.mark.parametrize("source, reason", [
    ("def view_a(data, out):\n    return None\nimport not_a_module_xyz\n", "import failed: ModuleNotFoundError"),
    ("def view_a(data):\n    return None\n", "must take two arguments"),
    ("def plot(data, out):\n    return None\n", "defines no view"),
    ("def view_a(data, out)\n    return None\n", "import failed: SyntaxError"),
])
def test_load_views_names_the_file_and_the_reason(tmp_path, source, reason):
    app = _app(tmp_path, source)
    with pytest.raises(ValueError, match=reason) as exc:
        views.load_views(app, "toy_ds")
    assert os.path.join("views", "toy_ds.py") in str(exc.value)
    (problem,) = app_checks.check_views(_ctx(app))
    assert problem["severity"] == "error" and problem["function"] is None
    assert problem["file"] == os.path.join(app, "views", "toy_ds.py") and reason.split(":")[0] in problem["error"]
    assert problem["fix"]


def test_a_missing_view_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no such file"):
        views.load_views(str(tmp_path), "toy_ds")
    with pytest.raises(ValueError, match="not a dataset id"):
        views.load_views(str(tmp_path), "../toy_ds")


def test_a_view_module_imports_helpers_beside_it(tmp_path):
    app = _app(tmp_path, '''
        from _shared import write_marker

        def view_marker(data, out):
            write_marker(out)
    ''')
    (tmp_path / "app" / "views" / "_shared.py").write_text(
        "def write_marker(out):\n    (out / 'marker.txt').write_text('ok')\n")
    res = _run(app, _rollout(tmp_path), tmp_path / "views")
    assert res["versions"][0]["views"][0]["error"] is None


ACCESS = '''
import numpy as np

def load_samples():
    frames = np.arange(2 * 10 * 4 * 5 * 2, dtype=float).reshape(2, 10, 4, 5, 2)
    return {"train": [{"data_in": f[:2], "data_out": f[2:], "scalars": np.array([1.0]), "dt": 0.5} for f in frames]}
'''


def _ctx(app, access=""):
    return app_checks.CheckContext(dataset_id="toy_ds", spec=SimpleNamespace(app_dir=app), access_code=access,
                                   field_names=["a", "b"])


def test_check_runs_each_view_on_training_cases(tmp_path):
    app = _app(tmp_path, '''
        def view_ok(data, out):
            assert data.dry_run and data.cases[0].pred.shape == (8, 4, 5, 2)
            (out / "x.txt").write_text("x")
    ''')
    assert app_checks.check_views(_ctx(app, ACCESS)) == []


def test_check_reports_each_view_that_fails_on_training_cases(tmp_path):
    app = _app(tmp_path, '''
        def view_ok(data, out):
            pass

        def view_bad(data, out):
            return data.cases[0].truth[..., 5]
    ''')
    (problem,) = app_checks.check_views(_ctx(app, ACCESS))
    assert problem["severity"] == "error" and problem["function"] == "view_bad"
    assert problem["error"].startswith("failed on 2 training case(s) with prediction = truth: IndexError")


def test_check_skips_a_dataset_without_a_view_file_and_warns_when_the_data_do_not_load(tmp_path):
    assert app_checks.check_views(_ctx(str(tmp_path))) is None
    assert app_checks.check_views(app_checks.CheckContext("toy_ds", SimpleNamespace(app_dir=""), "", [])) is None
    app = _app(tmp_path, "def view_ok(data, out):\n    pass\n")
    (problem,) = app_checks.check_views(_ctx(app, "x = 1\n"))
    assert problem["severity"] == "warning" and "training cases did not load" in problem["error"]


def test_the_check_runs_for_every_dataset_in_the_app_check_request(tmp_path, monkeypatch):
    app = _app(tmp_path, "def view_bad(data, out):\n    raise RuntimeError('boom')\n")
    import dataset_registry

    monkeypatch.setitem(dataset_registry.BUILTIN, "toy_ds", SimpleNamespace(app_dir=app, metric_kind="", field_names=["a", "b"]))
    (entry,) = app_checks.check_request({"datasets": [{"datasetId": "toy_ds", "accessCode": ACCESS}]})["datasets"]
    assert entry["checked"] == ["views"]
    assert entry["problems"][0]["function"] == "view_bad" and "RuntimeError: boom" in entry["problems"][0]["error"]


def test_the_command_keeps_stdout_for_the_response(tmp_path):
    app = _app(tmp_path, GOOD)
    req = {"appDir": app, "datasetId": "toy_ds", "outDir": str(tmp_path / "views"),
           "versions": [{"id": "toy_ds-v1", "rollout": _rollout(tmp_path), "metrics": {}}]}
    proc = subprocess.run([sys.executable, "-m", "autosim_render", "views"], input=json.dumps(req),
                          capture_output=True, text=True, cwd=PY_DIR, timeout=120)
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)
    assert res["versions"][0]["views"][2]["error"] is None
    assert "printed by a view" in proc.stderr
