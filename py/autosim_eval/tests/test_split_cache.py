"""P3d — eval-split DECODE CACHE.

The drawn split is re-decoded from the HDF5 on every evaluation (the ~2.4x active-matter eval
overhead). The draw is deterministic in (accessCode, seed, splits, rolloutHorizon, staticFields), and
each eval is a fresh subprocess, so the cache is on disk keyed by exactly those inputs. Unset
`AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE` ⇒ no caching, byte-identical to before.
"""
import numpy as np
import pytest

from autosim_eval.runner import _cached_load, _split_cache_key


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", raising=False)
    yield


def _req(**over):
    base = {"accessCode": "code-A", "seed": 0, "splits": ["val"], "rolloutHorizon": 16,
            "exposeStaticFields": False, "datasetId": "d1"}
    base.update(over)
    return base


def _counting_load():
    calls = {"n": 0}
    def load():
        calls["n"] += 1
        return {"val": [{"data_out": np.arange(4.0).reshape(2, 2), "dt": 0.1}]}
    return load, calls


def test_no_cache_dir_decodes_every_time_and_reports_no_status():
    load, calls = _counting_load()
    d1, s1 = _cached_load(_req(), load)
    d2, s2 = _cached_load(_req(), load)
    assert calls["n"] == 2                 # decoded twice, exactly as before
    assert s1 is None and s2 is None
    assert d1.keys() == d2.keys()


def test_second_identical_eval_is_a_hit_that_skips_the_decode(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", str(tmp_path))
    load, calls = _counting_load()
    d1, s1 = _cached_load(_req(), load)
    d2, s2 = _cached_load(_req(), load)
    assert (s1, s2) == ("miss", "hit")
    assert calls["n"] == 1                 # the decode ran ONCE across the two evals
    # The cached arrays are the same numbers, not a stale/empty read.
    np.testing.assert_array_equal(d1["val"][0]["data_out"], d2["val"][0]["data_out"])


@pytest.mark.parametrize("changed", [
    {"seed": 1}, {"splits": ["train", "val"]}, {"rolloutHorizon": 32},
    {"exposeStaticFields": True}, {"accessCode": "code-B"},
])
def test_any_decode_determining_input_forces_a_fresh_decode(tmp_path, monkeypatch, changed):
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", str(tmp_path))
    load, calls = _counting_load()
    _cached_load(_req(), load)
    _, status = _cached_load(_req(**changed), load)
    assert status == "miss"                # a different key, so it re-decoded
    assert calls["n"] == 2


def test_post_load_transforms_are_NOT_in_the_key():
    # fitHorizon is applied AFTER the cache, so it must not change the key — else two evals that
    # decode identical arrays would miss each other.
    assert _split_cache_key(_req(fitHorizon=8)) == _split_cache_key(_req())


def test_a_corrupt_cache_file_is_ignored_not_fatal(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", str(tmp_path))
    load, calls = _counting_load()
    _cached_load(_req(), load)                      # writes the cache
    (tmp_path / f"{_split_cache_key(_req())}.pkl").write_bytes(b"not a pickle")
    data, status = _cached_load(_req(), load)       # corrupt → treated as a miss
    assert status == "miss"
    assert data["val"][0]["dt"] == 0.1              # re-decoded cleanly
    assert calls["n"] == 2
