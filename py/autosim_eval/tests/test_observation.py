"""Focused tests for the train-only observation workbench core."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from autosim_eval.observation import observe_profile


FIELD_NAMES = [
    "concentration", "velocity_x", "velocity_y",
    "D_xx", "D_xy", "D_yx", "D_yy", "E_xx", "E_xy", "E_yx", "E_yy",
]


def _tensor_samples(n: int = 3):
    y, x = np.meshgrid(np.arange(8), np.arange(10), indexing="ij")
    out = []
    for sample_index in range(n):
        frames = []
        for time in range(6):
            phase = 2 * np.pi * (x / 10 + time / 12 + sample_index / 30)
            concentration = 0.5 + 0.2 * np.sin(phase)
            vx = np.sin(phase)
            vy = np.cos(phase)
            dxx = 0.1 * np.sin(phase)
            dxy = 0.1 * np.cos(phase)
            dyx = dxy.copy()  # obvious tensor symmetry
            dyy = concentration - dxx  # trace(D) = concentration
            exx = 0.2 * np.sin(phase)
            exy = 0.2 * np.cos(phase)
            eyx = exy.copy()
            eyy = -exx
            frames.append(np.stack(
                [concentration, vx, vy, dxx, dxy, dyx, dyy, exx, exy, eyx, eyy], axis=-1,
            ))
        seq = np.stack(frames)
        out.append({
            "data_in": seq[:3], "data_out": seq[3:],
            "scalars": np.array([4.0, 0.01 + sample_index, 0.5]), "dt": 0.25,
        })
    return out


def _request():
    return {
        "datasetId": "tensor_ds", "toolName": "profile",
        "accessCode": "unused in direct-core fixture", "fieldNames": FIELD_NAMES,
        "scalarNames": ["L", "zeta", "alpha"], "maxSamples": 3,
    }


def _inject_samples(monkeypatch, holder):
    import builtins
    original_exec = builtins.exec

    def injecting_exec(code, namespace=None, *args, **kwargs):
        if namespace is None:
            return original_exec(code, *args, **kwargs)
        namespace["_SAMPLES"] = holder["samples"]
        return original_exec(code, namespace, *args, **kwargs)

    monkeypatch.setattr(builtins, "exec", injecting_exec)


def test_profile_exposes_roles_scales_dynamics_and_structure(monkeypatch):
    # Keep this as a core test while avoiding source-string fixture duplication.
    request = _request()
    request["accessCode"] = "def load_samples(): return {'train': _SAMPLES}"
    import builtins
    original_exec = builtins.exec

    def injecting_exec(code, namespace=None, *args, **kwargs):
        if namespace is None:
            return original_exec(code, *args, **kwargs)
        namespace["_SAMPLES"] = _tensor_samples()
        return original_exec(code, namespace, *args, **kwargs)

    monkeypatch.setattr(builtins, "exec", injecting_exec)
    result = observe_profile(request)

    assert result["status"] == "complete", result["summary"]
    assert result["toolVersion"] == "observation-profile/4"
    assert result["scope"] == "train"
    assert result["measurements"]["dimensions"]["spatialShape"] == [8, 10]
    fields = {field["name"]: field for field in result["measurements"]["fields"]}
    assert fields["concentration"]["role"]["kind"] == "scalar_field"
    assert fields["velocity_x"]["role"] == {
        "kind": "vector_component", "group": "velocity", "component": "x", "rank": 1,
    }
    assert fields["D_xy"]["role"]["kind"] == "tensor_component"
    assert fields["velocity_x"]["temporal"]["stepDeltaRms"] > 0
    assert fields["velocity_x"]["spatialSpectral"]["applicability"] == "valid"
    assert fields["velocity_x"]["spatialSpectral"]["dominantWavelengthCells"] > 0
    assert [s["name"] for s in result["measurements"]["scalars"]] == ["L", "zeta", "alpha"]
    constraints = result["measurements"]["constraints"]
    assert any(c["kind"] == "nonnegative" and c["fields"] == ["concentration"] for c in constraints)
    assert any(c["kind"] == "near_equal" and c["fields"] == ["D_xy", "D_yx"] for c in constraints)
    assert result["provenance"]["sampleIdsExposed"] is False
    # No application supplies a semantics block for this dataset.
    assert result["measurements"].get("datasetSemantics") is None


def test_profile_is_deterministic_and_restores_split_environment(monkeypatch):
    request = _request()
    request["accessCode"] = "def load_samples(): return {'train': _SAMPLES, 'test': ['secret']}"
    import builtins
    original_exec = builtins.exec

    def injecting_exec(code, namespace):
        namespace["_SAMPLES"] = _tensor_samples()
        return original_exec(code, namespace)

    monkeypatch.setattr(builtins, "exec", injecting_exec)
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "previous")
    first = observe_profile(request)
    second = observe_profile(request)
    assert first == second
    assert os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] == "previous"
    assert "test" not in json.dumps(first).lower()


def test_profile_advertises_scoped_observation_sample_limit(monkeypatch):
    request = _request()
    request["maxSamples"] = 1
    request["accessCode"] = """
def load_samples():
    limit = int(_AUTOSIM_INTERNAL_OBSERVE_MAX_SAMPLES)
    return {'train': _SAMPLES[:limit]}
"""
    import builtins
    original_exec = builtins.exec

    def injecting_exec(code, namespace):
        namespace["_SAMPLES"] = _tensor_samples()
        return original_exec(code, namespace)

    monkeypatch.setattr(builtins, "exec", injecting_exec)
    monkeypatch.setenv("AUTOSIM_INTERNAL_OBSERVE_MAX_SAMPLES", "must-not-be-used")
    result = observe_profile(request)

    assert result["status"] == "complete", result["summary"]
    assert result["provenance"]["sampleCount"] == 1
    assert os.environ["AUTOSIM_INTERNAL_OBSERVE_MAX_SAMPLES"] == "must-not-be-used"


def test_profile_visual_is_train_only_field_aware_and_per_field_normalized(monkeypatch, tmp_path):
    request = _request()
    request["accessCode"] = "def load_samples(): return {'train': _SAMPLES, 'test': ['secret']}"
    request["visualOutPath"] = str(tmp_path / "dataset_observation.png")
    import builtins
    original_exec = builtins.exec

    def injecting_exec(code, namespace=None, *args, **kwargs):
        if namespace is None:
            return original_exec(code, *args, **kwargs)
        namespace["_SAMPLES"] = _tensor_samples()
        return original_exec(code, namespace, *args, **kwargs)

    monkeypatch.setattr(builtins, "exec", injecting_exec)
    result = observe_profile(request)

    assert result["status"] == "complete", result["summary"]
    assert result["artifactRefs"] == ["dataset_observation.png"]
    artifact_bytes = (tmp_path / "dataset_observation.png").read_bytes()
    assert len(artifact_bytes) > 1000
    visual = result["measurements"]["visual"]
    assert visual["toolVersion"] == "observation-visual/2"
    assert visual["fields"][:2] == ["velocity_x", "velocity_y"]
    assert visual["fieldIndices"][:2] == [1, 2]
    assert visual["differencePanel"].startswith("last selected train frame")
    assert all(item["kind"] == "per-field robust p02-p98" for item in visual["normalization"])
    assert visual["width"] == int.from_bytes(artifact_bytes[16:20], "big")
    assert visual["height"] == int.from_bytes(artifact_bytes[20:24], "big")
    assert visual["bytes"] == len(artifact_bytes)
    assert "test" not in json.dumps(result).lower()

    request["visualOutPath"] = str(tmp_path / "dataset_observation_again.png")
    repeated = observe_profile(request)
    assert repeated["measurements"]["visual"]["sha256"] == visual["sha256"]
    assert (tmp_path / "dataset_observation_again.png").read_bytes() == artifact_bytes


def test_profile_visual_honors_max_frames(monkeypatch, tmp_path):
    request = _request()
    request["maxFrames"] = 2
    request["visualOutPath"] = str(tmp_path / "dataset_observation.png")
    request["accessCode"] = "def load_samples(): return {'train': _SAMPLES}"
    import builtins
    original_exec = builtins.exec

    def injecting_exec(code, namespace=None, *args, **kwargs):
        if namespace is None:
            return original_exec(code, *args, **kwargs)
        namespace["_SAMPLES"] = _tensor_samples()
        return original_exec(code, namespace, *args, **kwargs)

    monkeypatch.setattr(builtins, "exec", injecting_exec)
    result = observe_profile(request)

    visual = result["measurements"]["visual"]
    assert visual["frameIndices"] == [0, 5]
    assert result["parameters"]["maxFrames"] == 2


def test_observe_cli_reads_and_writes_json():
    access = """
import numpy as np
def load_samples():
    x = np.arange(24, dtype=float).reshape(3, 2, 2, 2)
    return {'train': [{'data_in': x[:2], 'data_out': x[2:], 'scalars': np.array([]), 'dt': 1.0}]}
"""
    request = {
        "datasetId": "tensor_ds", "toolName": "profile",
        "accessCode": access, "fieldNames": ["velocity_x", "velocity_y"],
    }
    proc = subprocess.run(
        [sys.executable, "-m", "autosim_eval", "observe"], input=json.dumps(request), text=True,
        capture_output=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["protocol"] == "autosim.observation/v1"
    assert result["status"] == "complete"


def test_an_application_supplies_the_semantics_block_and_summary(monkeypatch):
    import dataset_registry
    import types

    seen = {}

    def observation_semantics(dataset_id, context):
        seen.update(dataset_id=dataset_id, fields=context["fieldNames"], shape=context["spatialShape"])
        return {"semantics": {"schema": "tensor_ds/v1", "fieldCount": len(context["fieldNames"])},
                "summary": ["a sentence from the application"]}

    app = types.SimpleNamespace(module=types.SimpleNamespace(observation_semantics=observation_semantics))
    monkeypatch.setattr(dataset_registry, "application_for", lambda dataset_id: app)
    request = _request()
    request["accessCode"] = "def load_samples(): return {'train': _SAMPLES}"
    _inject_samples(monkeypatch, {"samples": _tensor_samples()})
    result = observe_profile(request)

    assert result["status"] == "complete", result["summary"]
    assert result["measurements"]["datasetSemantics"] == {"schema": "tensor_ds/v1", "fieldCount": 11}
    assert result["summary"].endswith("; a sentence from the application")
    assert seen == {"dataset_id": "tensor_ds", "fields": FIELD_NAMES, "shape": (8, 10)}


def test_a_dataset_without_data_access_names_the_app_option():
    """A dataset known only by name (no application loaded, no seed) has no access code or no
    loader; the failure says in one line how to give it one."""
    for access_code in ("", "X = 1\n"):
        result = observe_profile({"datasetId": "rotation", "accessCode": access_code})
        assert result["status"] == "failed"
        assert "--app <dir>" in result["summary"] and "--seed" in result["summary"]
        assert "\n" not in result["summary"]


def _series_samples(n: int = 3, input_frames: int = 48, output_frames: int = 168):
    """Time series without spatial axes: arrays [time, field] with a 12-frame oscillation (`eta`)
    and a slow decay (`decay`)."""
    out = []
    for sample_index in range(n):
        t = np.arange(input_frames + output_frames, dtype=float) + 24 * sample_index
        eta = np.sin(2 * np.pi * t / 12.0) + 0.3 * np.sin(2 * np.pi * t / 24.0 + 1.0)
        decay = np.exp(-t / 400.0)
        seq = np.stack([eta, decay], axis=-1)
        out.append({
            "data_in": seq[:input_frames], "data_out": seq[input_frames:],
            "scalars": np.array([]), "dt": 0.5,
        })
    return out


def test_a_time_series_without_spatial_axes_gets_a_profile_and_a_line_card(monkeypatch, tmp_path):
    request = {
        "datasetId": "series_ds", "toolName": "profile", "fieldNames": ["eta", "decay"],
        "accessCode": "def load_samples(): return {'train': _SAMPLES}", "maxSamples": 3,
        "visualOutPath": str(tmp_path / "dataset_observation.png"),
    }
    _inject_samples(monkeypatch, {"samples": _series_samples()})
    result = observe_profile(request)

    assert result["status"] == "complete", result["summary"]
    assert result["applicability"]["status"] == "valid"
    dimensions = result["measurements"]["dimensions"]
    assert dimensions["layout"] == ["time", "field"]
    assert dimensions["spatialShape"] == [] and dimensions["spatialRank"] == 0
    assert dimensions["inputFrames"] == [48] and dimensions["outputFrames"] == [168]
    fields = {field["name"]: field for field in result["measurements"]["fields"]}
    eta = fields["eta"]
    assert eta["spatialSpectral"] == {"applicability": "inapplicable", "reason": "no spatial axes"}
    assert eta["spectralEvolution"] == {"applicability": "inapplicable", "reason": "no spatial axes"}
    spectrum = eta["temporalSpectral"]
    assert spectrum["applicability"] == "valid"
    assert spectrum["frames"] == 216 and spectrum["sampleCount"] == 3
    periods = spectrum["dominantPeriods"]
    # The periodogram uses every stored frame: the 12-frame period is not aliased by the 32-frame
    # stride of the other measurements.
    assert abs(periods[0]["periodFrames"] - 12.0) < 0.3
    assert abs(periods[0]["period"] - 6.0) < 0.15  # dt = 0.5
    assert abs(periods[1]["periodFrames"] - 24.0) < 1.0
    assert periods[0]["powerFraction"] > periods[1]["powerFraction"] >= 0.01
    assert 0.0 < spectrum["lag1Autocorrelation"] < 1.0
    assert spectrum["decorrelationFrames"] is not None
    assert eta["temporal"]["variationRms"] > 0
    assert "time series without spatial axes" in result["summary"]
    assert "strongest period in stored frames: eta 12" in result["summary"]

    visual = result["measurements"]["visual"]
    artifact_bytes = (tmp_path / "dataset_observation.png").read_bytes()
    assert result["artifactRefs"] == ["dataset_observation.png"]
    assert visual["layout"] == "time series"
    assert visual["width"] == int.from_bytes(artifact_bytes[16:20], "big") <= 1600
    assert visual["height"] == int.from_bytes(artifact_bytes[20:24], "big") <= 1200
    assert visual["bytes"] == len(artifact_bytes)
    assert visual["fields"][0] == "eta" and len(visual["fields"]) == len(visual["normalization"]) == 2
    assert visual["frameIndices"] == sorted(set(visual["frameIndices"]))
    assert 1 <= len(visual["frameIndices"]) <= 4 and visual["frameIndices"][-1] < 216
    for entry in visual["normalization"]:
        assert entry["kind"] == "per-field robust p02-p98"
        assert entry["min"] < entry["max"] and entry["differenceMin"] < entry["differenceMax"]

    request["visualOutPath"] = str(tmp_path / "dataset_observation_again.png")
    repeated = observe_profile(request)
    assert repeated["measurements"]["visual"]["sha256"] == visual["sha256"]
    assert repeated["measurements"]["fields"] == result["measurements"]["fields"]


def test_a_short_or_constant_time_series_has_no_periods(monkeypatch):
    samples = _series_samples(n=2, input_frames=3, output_frames=3)
    for sample in samples:
        sample["data_in"][:, 1] = 2.0
        sample["data_out"][:, 1] = 2.0
    request = {
        "datasetId": "series_ds", "toolName": "profile", "fieldNames": ["eta", "level"],
        "accessCode": "def load_samples(): return {'train': _SAMPLES}",
    }
    holder = {"samples": samples}
    _inject_samples(monkeypatch, holder)
    result = observe_profile(request)

    assert result["status"] == "complete", result["summary"]
    fields = {field["name"]: field for field in result["measurements"]["fields"]}
    assert fields["eta"]["temporalSpectral"] == {
        "applicability": "inapplicable", "reason": "fewer than 8 stored frames",
    }
    assert any(c["kind"] == "constant" and c["fields"] == ["level"] for c in result["measurements"]["constraints"])
    assert "strongest period" not in result["summary"]

    long_samples = _series_samples(n=2)
    for sample in long_samples:
        sample["data_in"][:, 1] = 2.0
        sample["data_out"][:, 1] = 2.0
    holder["samples"] = long_samples
    result = observe_profile(request)
    fields = {field["name"]: field for field in result["measurements"]["fields"]}
    assert fields["level"]["temporalSpectral"]["applicability"] == "inapplicable"
    assert fields["eta"]["temporalSpectral"]["applicability"] == "valid"


def test_samples_without_a_field_axis_are_refused(monkeypatch):
    """[time] arrays have no field axis: the profile fails with the layout it expects."""
    samples = [{"data_in": np.arange(4.0), "data_out": np.arange(4.0, 8.0), "scalars": np.array([]), "dt": 1.0}]
    request = {"datasetId": "bad_ds", "toolName": "profile", "accessCode": "def load_samples(): return {'train': _SAMPLES}"}
    _inject_samples(monkeypatch, {"samples": samples})
    result = observe_profile(request)
    assert result["status"] == "failed"
    assert result["summary"] == "samples must use [time, *spatial, field] arrays"


def test_a_time_series_on_one_grid_point_is_profiled_as_a_time_series(monkeypatch, tmp_path):
    """[time, 1, 1, field] arrays (one grid point) carry no spatial structure: same periods and card."""
    samples = _series_samples()
    for sample in samples:
        sample["data_in"] = sample["data_in"][:, None, None, :]
        sample["data_out"] = sample["data_out"][:, None, None, :]
    request = {
        "datasetId": "series_ds", "toolName": "profile", "fieldNames": ["eta", "decay"],
        "accessCode": "def load_samples(): return {'train': _SAMPLES}", "maxSamples": 3,
        "visualOutPath": str(tmp_path / "dataset_observation.png"),
    }
    _inject_samples(monkeypatch, {"samples": samples})
    result = observe_profile(request)

    assert result["status"] == "complete", result["summary"]
    assert result["measurements"]["dimensions"]["spatialShape"] == [1, 1]
    eta = result["measurements"]["fields"][0]
    assert eta["spectralEvolution"] == {"applicability": "inapplicable", "reason": "one grid point"}
    assert abs(eta["temporalSpectral"]["dominantPeriods"][0]["periodFrames"] - 12.0) < 0.3
    assert "as a time series on one grid point [1, 1]" in result["summary"]
    assert result["measurements"]["visual"]["layout"] == "time series"


def _measurement(index: int, name: str, change: float) -> dict:
    from autosim_eval.observation import _field_role

    return {
        "index": index, "name": name, "role": _field_role(name),
        "scale": {"standardDeviation": 1.0},
        "temporal": {"variationRms": change, "movingSpatialFraction": 1.0},
    }


def test_visual_fields_never_exceed_the_limit():
    """Three vector components fill the three slots; pressure and scalars do not add a fourth."""
    from autosim_eval.observation import _select_visual_fields

    names = ["energy", "position_x", "position_y", "position_z", "p", "mask", "angle_x"]
    measurements = [_measurement(index, name, 1.0 + index) for index, name in enumerate(names)]
    chosen = _select_visual_fields(measurements)
    assert len(chosen) == 3
    assert [names[index] for index in chosen] == ["angle_x", "position_x", "position_y"]
    assert len(_select_visual_fields(measurements[:5])) == 3
    assert len(_select_visual_fields(measurements, limit=2)) == 2


def test_visual_fields_fill_free_slots_with_pressure_then_the_most_changing_field():
    from autosim_eval.observation import _select_visual_fields

    names = ["mask", "still", "velocity_x", "velocity_y", "pressure", "moving"]
    changes = [9.0, 0.0, 1.0, 1.0, 0.5, 3.0]
    measurements = [_measurement(index, name, changes[index]) for index, name in enumerate(names)]
    assert [names[index] for index in _select_visual_fields(measurements)] == [
        "velocity_x", "velocity_y", "pressure"]
    without_pressure = [m for m in measurements if m["name"] != "pressure"]
    for position, measurement in enumerate(without_pressure):
        measurement["index"] = position
    chosen = _select_visual_fields(without_pressure)
    assert [without_pressure[index]["name"] for index in chosen] == [
        "velocity_x", "velocity_y", "moving"]
