"""The float32 decode era: dtype end-to-end, and the storage halving that motivated it.

Stored field data is decoded and transported as float32 (`autosim_eval.decode`). These tests pin the
two things that make that claim checkable rather than asserted:

* the dtype survives the whole path — access code -> split-decode cache -> request/train_fit npz ->
  the child's response npz — with no site quietly widening it back;
* the on-disk footprint of the cache entry and the eval npz actually halves, MEASURED against the
  float64 arrays the same fixture would have produced at a pre-era pin.

`scalars` and `dt` are deliberately excluded: they are physical control parameters, not data, and
they stay float64. A test that lumped them in would pass just as well against a change that silently
degraded them.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np

from autosim_eval.decode import DECODE_DTYPE, DECODE_DTYPE_NAME
from autosim_eval.runner import _cached_load, _write_request, run_eval

SEED = Path(__file__).resolve().parents[1] / "seed"
ACCESS = (SEED / "synthetic_rotation_access.py").read_text()
COMPARISON = (SEED / "rollout_rmse.py").read_text()

ROTATION = """
import numpy as np
def rollout(data, scalars, dt, n_steps):
    re = data[-1, :, :, 0]; im = data[-1, :, :, 1]
    th = scalars[0] * dt; c = np.cos(th); s = np.sin(th)
    out = []
    for _ in range(int(n_steps)):
        nxt = np.stack([c*re + s*im, -s*re + c*im], axis=-1)
        out.append(nxt); re = nxt[..., 0]; im = nxt[..., 1]
    return np.stack(out, axis=0)
"""

#: Field keys that carry decoded DATA. Everything else in a sample is metadata or a parameter.
FIELD_KEYS = ("data_in", "data_out", "static_fields")


def _load_samples(access_code: str) -> dict:
    ns: dict = {}
    exec(compile(access_code, "<access>", "exec"), ns)  # noqa: S102 - trusted seed code
    return ns["load_samples"]()


def _widen(by_split: dict) -> dict:
    """The same splits as a pre-era (float64) decode would have produced."""
    return {
        name: [
            {k: (np.asarray(v, dtype=np.float64) if k in FIELD_KEYS else v) for k, v in s.items()}
            for s in samples
        ]
        for name, samples in by_split.items()
    }


def _write_request_float64_era(scratch: str, by_split: dict) -> None:
    """`_write_request` exactly as it stood before the float32 era — the storage baseline.

    Kept deliberately verbatim rather than parameterising the real writer with a dtype: a knob would
    invite someone to set it, and the point of the era boundary is that there is only one dtype.
    """
    import json

    arrays: dict = {}
    for name, samples in by_split.items():
        arrays[f"{name}_in"] = np.stack(
            [np.asarray(s["data_in"], dtype=np.float64) for s in samples], axis=0)
        arrays[f"{name}_sc"] = np.stack(
            [np.asarray(s["scalars"], dtype=np.float64).ravel() for s in samples], axis=0)
        arrays[f"{name}_dt"] = np.array([float(s["dt"]) for s in samples], dtype=np.float64)
        out_shapes = [np.asarray(s["data_out"]).shape for s in samples]
        arrays[f"{name}_R"] = np.array([sh[0] for sh in out_shapes], dtype=np.int64)
        arrays[f"{name}_es"] = np.stack(
            [np.array(sh[1:], dtype=np.int64) for sh in out_shapes], axis=0)
    np.savez(os.path.join(scratch, "request.npz"), **arrays)
    with open(os.path.join(scratch, "splits.json"), "w") as f:
        json.dump({"splits": list(by_split)}, f)
    train = by_split.get("train")
    if train:
        fit_arr: dict = {"n": np.array(len(train))}
        for i, s in enumerate(train):
            fit_arr[f"in_{i}"] = np.asarray(s["data_in"], dtype=np.float64)
            fit_arr[f"out_{i}"] = np.asarray(s["data_out"], dtype=np.float64)
            fit_arr[f"sc_{i}"] = np.asarray(s["scalars"], dtype=np.float64).ravel()
            fit_arr[f"dt_{i}"] = np.array(float(s["dt"]))
        np.savez(os.path.join(scratch, "train_fit.npz"), **fit_arr)


def test_the_constant_and_its_name_agree():
    # The name is what lands in provenance records; a drift between the two would stamp an era the
    # data was not decoded in, which is worse than stamping nothing.
    assert np.dtype(DECODE_DTYPE).name == DECODE_DTYPE_NAME == "float32"


def test_access_code_decodes_fields_at_float32_and_leaves_parameters_alone():
    by_split = _load_samples(ACCESS)
    assert by_split, "the hermetic access code must return splits"
    for name, samples in by_split.items():
        for s in samples:
            for key in FIELD_KEYS:
                if key in s:
                    assert np.asarray(s[key]).dtype == DECODE_DTYPE, f"{name}.{key}"
            # Control parameters are NOT data: they stay exact.
            assert np.asarray(s["scalars"]).dtype == np.float64
            assert isinstance(s["dt"], float)


def test_the_cache_round_trips_float32_and_halves_on_disk(tmp_path, monkeypatch):
    """seed -> split-decode cache. The cache pickles the decode verbatim, so it inherits the dtype;
    this pins that it does, and measures the entry against its float64 counterpart."""
    narrow_dir, wide_dir = tmp_path / "narrow", tmp_path / "wide"
    by_split = _load_samples(ACCESS)

    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", str(narrow_dir))
    req = {"accessCode": ACCESS, "seed": 0, "splits": ["train", "val"],
           "rolloutHorizon": 3, "exposeStaticFields": False, "datasetId": "rotation"}
    _, status = _cached_load(req, lambda: by_split)
    assert status == "miss"                      # decoded and written
    cached, status = _cached_load(req, lambda: by_split)
    assert status == "hit"                       # read back from disk, not re-decoded
    for samples in cached.values():
        for s in samples:
            assert np.asarray(s["data_in"]).dtype == DECODE_DTYPE
            assert np.asarray(s["data_out"]).dtype == DECODE_DTYPE

    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", str(wide_dir))
    _cached_load(req, lambda: _widen(by_split))

    narrow = sum(p.stat().st_size for p in narrow_dir.iterdir())
    wide = sum(p.stat().st_size for p in wide_dir.iterdir())
    # Not exactly 0.5: the pickle also carries the (dtype-independent) container and the float64
    # scalars/dt. The bound is loose enough to survive that and tight enough that a single field
    # array left at float64 fails it.
    assert narrow < wide * 0.55, f"cache entry {narrow} B vs float64 {wide} B"


def test_the_request_npz_transports_float32_and_halves_on_disk(tmp_path):
    """cache -> the eval sandbox. `request.npz` + `train_fit.npz` are the bulk of a per-eval scratch
    directory, the second of the two node-local families this change targets."""
    by_split = _load_samples(ACCESS)
    narrow, wide = tmp_path / "narrow", tmp_path / "wide"
    narrow.mkdir()
    wide.mkdir()

    _write_request(str(narrow), by_split)
    # `_write_request` narrows whatever it is handed, so passing it float64 samples would NOT
    # produce the counterfactual — it would produce the same file. The float64-era baseline is
    # written here instead, as a faithful replica of the pre-change writer.
    _write_request_float64_era(str(wide), by_split)

    with np.load(narrow / "request.npz") as z:
        for name in by_split:
            assert z[f"{name}_in"].dtype == DECODE_DTYPE, f"{name}_in"
            assert z[f"{name}_sc"].dtype == np.float64, "control parameters stay exact"
            assert z[f"{name}_dt"].dtype == np.float64
    with np.load(narrow / "train_fit.npz") as z:
        assert z["in_0"].dtype == DECODE_DTYPE
        assert z["out_0"].dtype == DECODE_DTYPE      # the fit TARGETS, not just the inputs
        assert z["sc_0"].dtype == np.float64

    # Measure the saving against the FIELD payload rather than the whole file. An npz carries a
    # ~130-byte header per array, and this hermetic fixture's arrays are only a few KB, so fixed
    # overhead is ~16% of it here — at the sizes that motivated the change (RTI: 67 MB/frame) it is
    # unmeasurable. Asserting "exactly half of every field byte is saved" is the claim that scales;
    # a whole-file ratio would encode this fixture's overhead into the threshold.
    for fname, field_keys in (("request.npz", lambda z: [k for k in z if k.endswith("_in")]),
                              ("train_fit.npz", lambda z: [k for k in z if k[:3] in ("in_", "out")])):
        n, w = (narrow / fname).stat().st_size, (wide / fname).stat().st_size
        with np.load(wide / fname) as z:
            payload64 = sum(z[k].nbytes for k in field_keys(z.files))
        assert payload64 > 0, f"{fname}: nothing measured"
        assert abs((w - n) - payload64 // 2) < 512, (
            f"{fname}: saved {w - n} B, expected ~{payload64 // 2} B "
            f"(half of {payload64} B of float64 fields); file {n} B vs {w} B"
        )


def test_the_child_response_is_transported_at_float32_too(tmp_path):
    """The parent -> child -> parent hand-off. `response.npz` is the third file in the eval scratch;
    if it stayed float64 the sandbox would shrink by a third rather than halve.

    Driven by running the real child on a real staged request, because that is the only way to see
    what the child actually writes — a live eval deletes its scratch on the way out.
    """
    import subprocess
    import sys

    by_split = {"val": _load_samples(ACCESS)["val"]}
    _write_request(str(tmp_path), by_split, fit_enabled=False)
    (tmp_path / "run_code.py").write_text(ROTATION)

    py_dir = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(py_dir), AUTOSIM_INTERNAL_SIM_LANG="python",
               AUTOSIM_INTERNAL_SANDBOX_MODE="fallback")
    proc = subprocess.run(
        [sys.executable, "-m", "autosim_eval", "simulation-run", str(tmp_path)],
        cwd=py_dir, env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr

    with np.load(tmp_path / "response.npz") as z:
        keys = [k for k in z.files if k.endswith("_p")]
        assert keys, f"the child wrote no predictions: {proc.stderr}"
        for k in keys:
            assert z[k].dtype == DECODE_DTYPE, k


def test_a_full_eval_still_scores_through_the_narrowed_path():
    """End to end: access code -> cache -> request -> child -> scorer, on a solver that is exact.

    Proves nothing between the decode and the score widens the arrays back into a float64 pipeline,
    and that the exact solver still lands on the decode-rounding floor rather than drifting.
    """
    r = run_eval({"accessCode": ACCESS, "comparisonCode": COMPARISON,
                  "runCode": ROTATION, "fieldNames": ["re", "im"]})
    assert r["ran"] and r["shapeOk"] and r["finite"], r.get("message")
    from autosim_eval.decode import EXACT_RMSE_FLOOR

    assert r["valRmse"] is not None and r["valRmse"] < EXACT_RMSE_FLOOR


def test_scratch_budget_sizes_from_real_bytes_not_an_assumed_width():
    """The byte cap that bounds the split cache must track the dtype.

    `estimate_payload_bytes` sums each array's `nbytes`, so it followed this change with no edit. Had
    it hardcoded 8 bytes/element it would now over-count by 2x, and the cap would evict entries that
    fit — a silent throughput loss with no error anywhere.
    """
    from autosim_eval import scratch

    by_split = _load_samples(ACCESS)
    narrow = scratch.estimate_payload_bytes(by_split)
    wide = scratch.estimate_payload_bytes(_widen(by_split))
    assert narrow < wide * 0.55, f"estimator did not follow the dtype: {narrow} vs {wide}"

    # And it agrees with what actually lands on disk, which is the property the cap depends on.
    field_bytes = sum(
        np.asarray(s[k]).nbytes
        for samples in by_split.values() for s in samples for k in FIELD_KEYS if k in s
    )
    assert narrow >= field_bytes


def test_absence_of_the_era_stamp_is_the_float64_witness():
    """The documented convention, pinned so it cannot be "tidied" into a default.

    A seed generated before this era carries no `decodeDtype`, and that absence is what identifies
    it. If anything ever defaulted the field to "float32", every pre-era artifact would start
    claiming an era it was not produced in — and a cross-era gate miss would become undiagnosable
    exactly when someone needs to diagnose it.
    """
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import seed_kb

    assert seed_kb.DECODE_DTYPE == DECODE_DTYPE_NAME
    # The generated the_well access code decodes fields at the stamped dtype (checked on the CODE,
    # not the surrounding prose, which also contains the word float32).
    code = "\n".join(ln.split("#", 1)[0] for ln in seed_kb.WELL_ACCESS_TEMPLATE.splitlines())
    assert 'np.asarray(s["input_fields"], dtype=np.float32)' in code
    assert 'np.asarray(s["output_fields"], dtype=np.float32)' in code
    assert 'np.asarray(s["constant_fields"], dtype=np.float32)' in code
    assert "dtype=np.float64" not in code.replace(
        'np.asarray(sc_raw, dtype=np.float64)', "")     # only `scalars` may stay float64


