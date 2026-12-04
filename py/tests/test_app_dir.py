"""Application directories (`AUTOSIM_APP_DIR`): loading, seed content, metric hooks, sandbox roots,
provenance and the media render hook.

Every test builds its own application directory under `tmp_path` and loads it into a copy of the
registry, so the process-wide registry stays unchanged.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import textwrap

import numpy as np
import pytest

PY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PY))

import dataset_registry as reg  # noqa: E402
import seed_kb  # noqa: E402
from autosim_eval import metric_hooks, sandbox  # noqa: E402

INIT = textwrap.dedent('''
    NAME = "fixture"

    def problems(registry):
        yield registry.ProblemSpec(
            problem_id="fixture_ds", well_dataset_name="fixture_ds", well_access_by_path=True,
            field_names=["u"], scalar_names=["a"], n_steps_input=2, rollout_horizon=3,
            data_root=DATA_ROOT, metric_kind="fx", metric_options={"threshold": 0.5},
            render_kind="fx")
''')
METRIC = textwrap.dedent('''
    import numpy as np
    from autosim_eval.metric_hooks import prediction

    def skill_metrics(profile, rolled, samples, field_names):
        assert profile["threshold"] == 0.5 and profile["kind"] == "fx"
        err = [float(np.abs(prediction(r) - np.asarray(s["data_out"])).mean())
               for r, s in zip(rolled, samples)]
        return {"valFxError": float(np.mean(err)), "valFxUnlisted": 1.0, "valFxByCase": err,
                "valFxCount": float(len(err)), "valFxScored": float(profile["nScoredFields"] or 0)}, "fx note"

    def objective(values):
        return values["valFxError"] * 10.0, None

    def case_curve(profile, pred, truth, sample):
        return np.abs(pred - truth).reshape(pred.shape[0], -1).max(axis=1), "largest absolute error"
''')
DISPLAY = {"keys": ["valFxError"],
           "prompt": {"facet": "fx {valFxError}", "lines": ["fx error {valFxError:.3f}"]}}
RENDER = textwrap.dedent('''
    def residual_panel(panel):
        return None
''')


def make_app(root: pathlib.Path, data_root=None, *, name="fixture", ids=("fixture_ds",)) -> pathlib.Path:
    app = root / "autosim"
    for sub in ("descriptions", "rubrics", "metrics", "render", "references"):
        (app / sub).mkdir(parents=True, exist_ok=True)
    init = INIT.replace('NAME = "fixture"', f"NAME = {name!r}").replace("DATA_ROOT", repr(data_root))
    if ids != ("fixture_ds",):
        init = init.replace('problem_id="fixture_ds"', f"problem_id={ids[0]!r}")
    (app / "__init__.py").write_text(init)
    (app / "descriptions" / f"{ids[0]}.md").write_text("# fixture dataset\n")
    (app / "rubrics" / f"{ids[0]}.json").write_text(json.dumps(
        {"components": ["c1"], "cheatSignatures": ["s1"], "notes": "n"}))
    (app / "metrics" / "fx.py").write_text(METRIC)
    (app / "metrics" / "fx.json").write_text(json.dumps(DISPLAY))
    (app / "render" / "fx.py").write_text(RENDER)
    (app / "references" / f"{ids[0]}.py").write_text("def rollout(*a):\n    return None\n")
    return app


@pytest.fixture()
def registry(monkeypatch):
    """A copy of the registry and an empty application list, both restored after the test."""
    copy = dict(reg.BUILTIN)
    monkeypatch.setattr(reg, "BUILTIN", copy)
    monkeypatch.setattr(reg, "APPLICATIONS", [])
    return copy


def load(app, registry):
    loaded = reg.load_application(str(app), registry)
    reg.APPLICATIONS.append(loaded)
    return loaded


# --- loading ----------------------------------------------------------------------------------

def test_application_datasets_merge_into_the_registry(tmp_path, registry):
    app = load(make_app(tmp_path), registry)
    spec = registry["fixture_ds"]
    assert app.name == "fixture" and app.datasets == ["fixture_ds"]
    assert spec.app_dir == str(make_app(tmp_path).resolve())
    assert reg.application_for("fixture_ds") is app
    assert reg.application_for("not_registered") is None
    assert spec.description() == "# fixture dataset\n"
    assert spec.rubric() == {"components": ["c1"], "cheatSignatures": ["s1"], "notes": "n"}


def test_an_id_that_exists_is_refused(tmp_path, registry):
    load(make_app(tmp_path / "a"), registry)
    with pytest.raises(ValueError, match="already registered"):
        reg.load_application(str(make_app(tmp_path / "b", name="other")), registry)
    registry["registered_elsewhere"] = reg.ProblemSpec(problem_id="registered_elsewhere",
                                                       well_dataset_name="registered_elsewhere")
    with pytest.raises(ValueError, match="already registered"):
        reg.load_application(str(make_app(tmp_path / "c", ids=("registered_elsewhere",))), registry)


def test_malformed_directories_are_refused(tmp_path, registry):
    with pytest.raises(ValueError, match="no __init__.py"):
        reg.load_application(str(tmp_path), registry)
    app = make_app(tmp_path)
    (app / "__init__.py").write_text("def problems(registry):\n    return []\n")
    with pytest.raises(ValueError, match="NAME"):
        reg.load_application(str(app), registry)
    (app / "__init__.py").write_text(INIT.replace('{"threshold": 0.5}', '{"kind": "x"}').replace("DATA_ROOT", "None"))
    with pytest.raises(ValueError, match="reuse profile keys"):
        reg.load_application(str(app), registry)
    (app / "__init__.py").write_text(INIT.replace("DATA_ROOT", "None"))
    (app / "rubrics" / "fixture_ds.json").write_text(json.dumps({"components": [], "extra": 1}))
    spec = reg.load_application(str(app), registry) and registry["fixture_ds"]
    with pytest.raises(ValueError, match="unknown rubric keys"):
        spec.rubric()


def test_application_dirs_split_on_pathsep_and_deduplicate(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    assert reg.application_dirs(f"{a}{os.pathsep}{b}{os.pathsep}{a}{os.pathsep}") == [str(a.resolve()), str(b.resolve())]
    assert reg.application_dirs("") == []


# --- seed content -----------------------------------------------------------------------------

def test_seed_carries_application_text_references_and_provenance(tmp_path):
    app = make_app(tmp_path, data_root=str(tmp_path / "data"))
    env = dict(os.environ, AUTOSIM_APP_DIR=str(app), AUTOSIM_INTERNAL_SIM_LANG="python")
    out = subprocess.run([sys.executable, str(PY / "seed_kb.py")], env=env, capture_output=True, text=True,
                         check=True, timeout=300)
    seed = json.loads(out.stdout)
    entry = next(d for d in seed["datasets"] if d["id"] == "fixture_ds")
    assert entry["description"] == "# fixture dataset\n"
    assert entry["rubric"] == {"components": ["c1"], "cheatSignatures": ["s1"], "notes": "n"}
    assert entry["references"][0]["runCode"].startswith("def rollout")
    assert repr(str(tmp_path / "data" / "fixture_ds")) in entry["accessCode"]
    (prov,) = seed["applications"]
    assert prov["name"] == "fixture" and prov["datasets"] == ["fixture_ds"]
    assert prov["dataRoots"] == [str(tmp_path / "data")]
    assert prov["datasetRoots"] == {"fixture_ds": str(tmp_path / "data" / "fixture_ds")}
    # The fixture's metric module defines objective(values): viewers show the selection score first.
    assert prov["defaultMetrics"] == {"fixture_ds": {"metric": "objectiveScore", "source": "objective"}}
    assert set(prov) == {"name", "dir", "datasets", "dataRoots", "datasetRoots", "displayNames", "defaultMetrics"}


def test_references_follow_the_run_language(tmp_path, registry):
    app = make_app(tmp_path)
    load(app, registry)
    spec = registry["fixture_ds"]
    assert seed_kb.app_references(spec, "python")[0]["runCode"].startswith("def rollout")
    assert seed_kb.app_references(spec, "julia") == []


def test_a_references_manifest_lists_entries_in_order_by_language(tmp_path, registry):
    app = make_app(tmp_path)
    (app / "references" / "solvers").mkdir()
    (app / "references" / "solvers" / "core.txt").write_text("core source")
    (app / "references" / "solvers" / "core.jl").write_text("julia source")
    (app / "references" / "manifest.json").write_text(json.dumps({"fixture_ds": [
        {"file": "solvers/core.txt", "tags": ["numerical", "reference", "core"], "source": "upstream @ 1",
         "notes": "core notes"},
        {"file": "solvers/core.jl", "lang": "julia", "notes": "julia notes"},
    ]}))
    load(app, registry)
    spec = registry["fixture_ds"]
    assert seed_kb.app_references(spec, "python") == [
        {"tags": ["numerical", "reference", "core"], "runCode": "core source", "source": "upstream @ 1",
         "notes": "core notes"}]
    julia = seed_kb.app_references(spec, "julia")
    assert [r["runCode"] for r in julia] == ["core source", "julia source"]
    assert julia[1] == {"tags": ["numerical", "reference"], "runCode": "julia source", "notes": "julia notes"}
    # A listed dataset gets exactly its entries: references/fixture_ds.py is not added.
    assert all(not r["runCode"].startswith("def rollout") for r in julia)


def test_a_manifest_entry_without_its_file_is_refused(tmp_path, registry):
    app = make_app(tmp_path)
    (app / "references" / "manifest.json").write_text(json.dumps({"fixture_ds": [{"file": "missing.py"}]}))
    load(app, registry)
    with pytest.raises(ValueError, match="does not exist"):
        seed_kb.app_references(registry["fixture_ds"], "python")


def test_application_access_code_and_description_text_reach_the_seed(tmp_path):
    app = make_app(tmp_path)
    code = "def load_samples():\n    return {}\n"
    init = (app / "__init__.py").read_text().replace(
        'render_kind="fx")', f'render_kind="fx", access_code={code!r}, description_text="built in problems()")')
    (app / "__init__.py").write_text(init)
    env = dict(os.environ, AUTOSIM_APP_DIR=str(app), AUTOSIM_INTERNAL_SIM_LANG="python")
    out = subprocess.run([sys.executable, str(PY / "seed_kb.py")], env=env, capture_output=True, text=True,
                         check=True, timeout=300)
    entry = next(d for d in json.loads(out.stdout)["datasets"] if d["id"] == "fixture_ds")
    assert entry["accessCode"] == code
    assert entry["description"] == "built in problems()"


def test_a_prompt_contract_reaches_the_seed_only_when_declared(tmp_path):
    app = make_app(tmp_path)
    contract = "## Axis contract\naxis 0 is H"
    env = dict(os.environ, AUTOSIM_APP_DIR=str(app), AUTOSIM_INTERNAL_SIM_LANG="python")

    def entry():
        out = subprocess.run([sys.executable, str(PY / "seed_kb.py")], env=env, capture_output=True, text=True,
                             check=True, timeout=300)
        return next(d for d in json.loads(out.stdout)["datasets"] if d["id"] == "fixture_ds")

    assert "promptContract" not in entry()
    init = (app / "__init__.py").read_text().replace('render_kind="fx")', f'render_kind="fx", prompt_contract={contract!r})')
    (app / "__init__.py").write_text(init)
    assert entry()["promptContract"] == contract


def test_the_scored_channels_reach_the_seed_only_when_declared(tmp_path):
    app = make_app(tmp_path)
    env = dict(os.environ, AUTOSIM_APP_DIR=str(app), AUTOSIM_INTERNAL_SIM_LANG="python")

    def entry():
        out = subprocess.run([sys.executable, str(PY / "seed_kb.py")], env=env, capture_output=True, text=True,
                             check=True, timeout=300)
        return next(d for d in json.loads(out.stdout)["datasets"] if d["id"] == "fixture_ds")

    assert "nScoredFields" not in entry()
    init = (app / "__init__.py").read_text().replace('render_kind="fx")', 'render_kind="fx", n_scored_fields=1)')
    (app / "__init__.py").write_text(init)
    assert entry()["nScoredFields"] == 1


def test_scored_channels_outside_the_fields_are_refused():
    with pytest.raises(ValueError, match="n_scored_fields"):
        reg.ProblemSpec(problem_id="x", field_names=["u", "v"], n_scored_fields=3)
    with pytest.raises(ValueError, match="n_scored_fields"):
        reg.ProblemSpec(problem_id="x", field_names=["u"], n_scored_fields=0)


def test_access_code_and_access_file_together_are_refused(tmp_path, registry):
    app = make_app(tmp_path)
    (app / "access.py").write_text("def load_samples():\n    return {}\n")
    init = (app / "__init__.py").read_text().replace(
        'render_kind="fx")', 'render_kind="fx", access_code="x = 1", access_file="access.py")')
    (app / "__init__.py").write_text(init)
    with pytest.raises(ValueError, match="not both"):
        reg.load_application(str(app), registry)


def test_without_an_application_the_registry_is_empty_and_the_seed_has_rotation_only(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "AUTOSIM_APP_DIR"}
    out = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                          "import dataset_registry as r; print(len(r.BUILTIN))", str(PY)],
                         env=env, capture_output=True, text=True, check=True, timeout=60)
    assert out.stdout.strip() == "0"
    seed = subprocess.run([sys.executable, str(PY / "seed_kb.py")], env=env, capture_output=True,
                          text=True, check=True, timeout=300)
    assert [d["id"] for d in json.loads(seed.stdout)["datasets"]] == ["rotation"]


def test_repository_inside_git_is_the_top_level(tmp_path, registry):
    repo = tmp_path / "repo"
    app = make_app(repo)
    git = ["git", "-C", str(repo), "-c", "user.email=t@example.com", "-c", "user.name=t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "init"], check=True)
    loaded = load(app, registry)
    assert loaded.repository() == str(repo.resolve())


# --- sandbox ----------------------------------------------------------------------------------

def test_sandbox_roots_cover_directory_repository_and_data_root(tmp_path, registry, monkeypatch):
    repo = tmp_path / "repo"
    data = tmp_path / "data"
    data.mkdir()
    app = make_app(repo, data_root=str(data))
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    load(app, registry)
    roots = reg.application_sandbox_roots()
    assert roots == [str(app.resolve()), str(repo.resolve()), str(data)]
    monkeypatch.setenv("AUTOSIM_APP_DIR", str(app))
    assert sandbox.application_roots() == roots
    # A root that holds the evaluator itself is never hidden from the child.
    kept = sandbox.without_runtime(roots + [str(PY.parent)], [str(PY)])
    assert str(PY.parent) not in kept and str(data) in kept
    blocked = sandbox.blocked_roots(extra=kept)
    assert str(data.resolve()) in blocked and str(repo.resolve()) in blocked


def test_without_an_application_the_child_block_list_is_unchanged(monkeypatch):
    monkeypatch.delenv("AUTOSIM_APP_DIR", raising=False)
    assert sandbox.application_roots() == []
    assert sandbox.blocked_roots(extra=[]) == sandbox.blocked_roots()


# --- metric hooks -----------------------------------------------------------------------------

def _split(n=2, err=0.1):
    samples = [{"data_out": np.zeros((3, 2, 2, 1)), "scalars": np.zeros(1), "dt": 1.0} for _ in range(n)]
    # The child's layout: [k, 1, *spatial, field].
    rolled = [{"preds": np.full((3, 1, 2, 2, 1), err), "shape_ok": True, "finite": True} for _ in range(n)]
    return rolled, samples


def test_hook_reading_keeps_only_display_keys(tmp_path, registry):
    load(make_app(tmp_path), registry)
    profile = registry["fixture_ds"].metric_profile()
    assert profile["datasetRoot"].endswith("fixture_ds") and profile["threshold"] == 0.5
    reading = metric_hooks.evaluate(metric_hooks.request_profile(profile, {"nScoredFields": 1}), *_split(), ["u"])
    assert reading["values"] == {"valFxError": pytest.approx(0.1)}
    assert reading["note"] == "fx note"


def test_application_objective_comes_from_the_problem(tmp_path, registry):
    load(make_app(tmp_path), registry)
    profile = metric_hooks.request_profile(registry["fixture_ds"].metric_profile(), {})
    rolled = {"val": _split()}
    reading = metric_hooks.evaluate(profile, *rolled["val"], ["u"])
    resp = {"valRmse": 0.1, "objectiveScore": 0.1, "message": ""}
    metric_hooks.apply_to_response(resp, {"objective": "application"}, profile, reading, rolled)
    assert resp["objectiveScore"] == pytest.approx(1.0)
    assert resp["valForecastSkill"] == {"valFxError": pytest.approx(0.1)}
    assert "fx note" in resp["message"]
    # Under the default objective the score stays the harness's.
    resp = {"valRmse": 0.1, "objectiveScore": 0.1, "message": ""}
    metric_hooks.apply_to_response(resp, {"objective": "rmse"}, profile, reading, rolled)
    assert resp["objectiveScore"] == 0.1
    # The problem decides: a dataset without a hook keeps the validation RMSE as its selection score.
    resp = {"valRmse": 0.1, "objectiveScore": 0.1, "message": ""}
    metric_hooks.apply_to_response(resp, {"objective": "application"}, None, None, rolled)
    assert resp["objectiveScore"] == 0.1 and resp["message"] == ""
    # A hook without `objective` does the same.
    (pathlib.Path(profile["appDir"]) / "metrics" / "fx.py").write_text(METRIC.split("def objective")[0])
    os.utime(pathlib.Path(profile["appDir"]) / "metrics" / "fx.py", (1, 1))
    reading = metric_hooks.evaluate(profile, *rolled["val"], ["u"])
    resp = {"valRmse": 0.1, "objectiveScore": 0.1, "message": ""}
    metric_hooks.apply_to_response(resp, {"objective": "application"}, profile, reading, rolled)
    assert resp["objectiveScore"] == 0.1 and "objective" not in resp["message"]


def test_a_failing_hook_reports_a_note_and_never_fails(tmp_path, registry):
    app = make_app(tmp_path)
    (app / "metrics" / "fx.py").write_text("def skill_metrics(*a):\n    raise RuntimeError('boom')\n")
    load(app, registry)
    reading = metric_hooks.evaluate(registry["fixture_ds"].metric_profile(), *_split(), ["u"])
    assert reading["values"] is None and "RuntimeError: boom" in reading["note"]


def test_apply_score_replaces_split_scores(tmp_path, registry):
    app = make_app(tmp_path)
    (app / "metrics" / "fx.py").write_text(METRIC + textwrap.dedent('''
        def apply_score(profile, rolled_by_split, response, objective):
            for split in rolled_by_split:
                response[split + "Rmse"] = 42.0
            response["objectiveScore"] = response["valRmse"]
    '''))
    load(app, registry)
    profile = metric_hooks.request_profile(registry["fixture_ds"].metric_profile(), {})
    rolled = {"val": _split(), "train": _split()}
    resp = {"valRmse": 0.1, "trainRmse": 0.1, "objectiveScore": 0.1, "message": "val_rmse=0.1; SCORED_CHANNELS n=1"}
    metric_hooks.apply_to_response(resp, {"objective": "rmse"}, profile,
                                   metric_hooks.evaluate(profile, *rolled["val"], ["u"]), rolled)
    assert resp["valRmse"] == resp["trainRmse"] == resp["objectiveScore"] == 42.0
    # The harness's statement of the old split RMSE now states the application score.
    assert resp["message"].startswith("val_rmse=42 (fx score); SCORED_CHANNELS n=1")
    assert "0.1" not in resp["message"].split(";")[0]


def test_display_keys_must_be_validation_keys(tmp_path, registry):
    app = make_app(tmp_path)
    (app / "metrics" / "fx.json").write_text(json.dumps({"keys": ["testFxError"]}))
    load(app, registry)
    reading = metric_hooks.evaluate(registry["fixture_ds"].metric_profile(), *_split(), ["u"])
    assert reading["values"] is None and "must start with 'val'" in reading["note"]


def test_case_curve_hook_replaces_the_retained_curve(tmp_path, registry):
    from autosim_eval.rollout_artifact import stage_rollout_artifact

    load(make_app(tmp_path), registry)
    rolled, samples = _split(1, err=0.25)
    for s in samples:
        s["data_in"] = np.zeros((2, 2, 2, 1))
    path = tmp_path / "rollout.npz"
    req = {"datasetId": "fixture_ds", "fieldNames": ["u"], "runCode": "x"}
    stage_rollout_artifact(str(path), rolled, samples, req, {"valRmse": 0.25}, ["u"],
                           scoring_profile=registry["fixture_ds"].scoring_profile())
    with np.load(path, allow_pickle=True) as art:
        assert np.allclose(art["val_per_step_rmse_0"], 0.25)
        assert str(art["per_step_rmse_definition"]) == "largest absolute error"


# --- render hook --------------------------------------------------------------------------------

def test_hook_and_render_modules_may_define_dataclasses_with_postponed_annotations(tmp_path, registry):
    """Both modules are loaded by path and registered in `sys.modules` first, so a dataclass under
    `from __future__ import annotations` resolves its module."""
    from autosim_render.candidate_panel import _renderer_for

    app = make_app(tmp_path)
    header = "from __future__ import annotations\nfrom dataclasses import dataclass\n\n@dataclass\nclass Row:\n    value: float | None = None\n\n"
    (app / "metrics" / "fx.py").write_text(header + METRIC)
    (app / "render" / "fx.py").write_text(header + RENDER)
    load(app, registry)
    reading = metric_hooks.evaluate(metric_hooks.request_profile(registry["fixture_ds"].metric_profile(), {}),
                                     *_split(), ["u"])
    assert reading["values"] == {"valFxError": pytest.approx(0.1)}
    module = _renderer_for("fixture_ds")
    assert module.Row(1.0).value == 1.0 and callable(module.residual_panel)


def test_prediction_drops_the_sample_axis():
    rec = {"preds": np.zeros((4, 1, 3, 5, 2))}
    assert metric_hooks.prediction(rec).shape == (4, 3, 5, 2)


def test_options_cannot_shadow_the_scored_field_count(tmp_path, registry):
    app = make_app(tmp_path)
    (app / "__init__.py").write_text(INIT.replace('{"threshold": 0.5}', '{"nScoredFields": 2}').replace("DATA_ROOT", "None"))
    with pytest.raises(ValueError, match="reuse profile keys"):
        reg.load_application(str(app), registry)


def test_residual_panel_hook_replaces_the_generic_card(tmp_path, registry):
    pytest.importorskip("matplotlib")
    from autosim_render.candidate_panel import candidate_panel

    app = make_app(tmp_path)
    (app / "render" / "fx.py").write_text(RENDER + textwrap.dedent('''
        def residual_panel(panel):
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.plot(panel.truth[:, 0, 0, 0])
            fig.suptitle(panel.dataset_label)
            return {"figure": fig, "fields": [panel.names[0]], "frameIndices": [0], "normalization": []}
    '''))
    load(app, registry)
    truth = np.arange(3 * 2 * 2, dtype=np.float32).reshape(3, 2, 2, 1)
    path = tmp_path / "retained.npz"
    np.savez_compressed(path, truth_0=truth.astype(np.float16), pred_0=truth.astype(np.float16),
                        data_in_0=np.zeros((2, 2, 2, 1), np.float32), scalars_0=np.array([1.]),
                        dataset_id=np.array("fixture_ds"), field_names=np.array(["u"], dtype=object),
                        n_samples=np.int64(1), artifact_version=np.int64(3), finite_steps=np.array([3]))
    out = candidate_panel({"artifactPath": str(path), "outPath": str(tmp_path / "card.png"), "datasetLabel": "D"})
    assert out["ok"], out
    assert out["fields"] == ["u"] and out["frameIndices"] == [0]
    assert out["toolVersion"] == "candidate-residual-visual/2"
