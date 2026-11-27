"""The example application `examples/turbulent-radiative-layer-2d/` loads on the current data plane.

Data-free checks, so that a change of the registry or the seed that breaks the example fails here:
the directory loads into a copy of the registry, the dataset reads its data root from
`TRL2D_DATA_ROOT` only, and the seed gives its description, rubric and the one reference source.
The example's own tests (`autosim/tests/` there) check the downloaded data.
"""
import json
import pathlib
import sys

PY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PY))

import dataset_registry as reg  # noqa: E402
import seed_kb  # noqa: E402

APP = PY.parent / "examples" / "turbulent-radiative-layer-2d" / "autosim"
ID = "turbulent_radiative_layer_2D"


def _load(monkeypatch, root=None):
    if root is None:
        monkeypatch.delenv("TRL2D_DATA_ROOT", raising=False)
    else:
        monkeypatch.setenv("TRL2D_DATA_ROOT", root)
    registry: dict = {}
    app = reg.load_application(str(APP), registry)
    return app, registry[ID]


def test_the_example_loads_with_its_text_and_reference(monkeypatch):
    app, spec = _load(monkeypatch)
    assert app.name == "turbulent-radiative-layer-2d" and app.datasets == [ID]
    assert spec.data_root is None
    assert spec.description() == (APP / "descriptions" / f"{ID}.md").read_text()
    assert spec.rubric() == json.loads((APP / "rubrics" / f"{ID}.json").read_text())
    refs = seed_kb.app_references(spec, "python")
    assert [r["tags"] for r in refs] == [["generator", "reference"]]
    assert refs[0]["runCode"] == (APP / "references" / "athena_kh_cpp.txt").read_text()


def test_the_data_root_comes_from_the_environment(monkeypatch, tmp_path):
    _, spec = _load(monkeypatch, str(tmp_path))
    assert spec.data_root == str(tmp_path)
    assert f"well_base_path={str(tmp_path)!r}" in seed_kb.well_access(spec)
