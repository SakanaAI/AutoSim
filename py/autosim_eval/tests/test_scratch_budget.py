"""The node-local scratch budget: what bounds a run's disk footprint while it is HEALTHY, and what
removes the scratch when the process is killed rather than returning.

Both matter for the same reason. `/tmp` on the compute nodes is the 194 GB root disk, shared with
every other tenant; a `mixing_ds` run measured 48 GB of split cache and up to 29 GB
in a single eval scratch. Deleting at the end is not sufficient when the healthy peak is already too
large, and a `finally` is not sufficient when the control plane kills a timed-out eval's process
group.

Mutation checks (each performed, then restored):
  - drop the `admit_cache_write` call from `_cached_load`   → the cap/LRU tests fail;
  - make `admit_cache_write` return True unconditionally    → the headroom + oversize tests fail;
  - drop `_install_hooks()` from `make_eval_scratch`        → the SIGTERM test fails;
  - drop the `drop_paths` call after the child exits        → the delete-as-you-go test fails.
"""
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

from autosim_eval import scratch
from autosim_eval.runner import _cached_load, _split_cache_key


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for var in ("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", "AUTOSIM_EVAL_SCRATCH_DIR"):
        monkeypatch.delenv(var, raising=False)
    # The headroom check is about a shared disk; a unit test's tmp_path must not trip it. An unknown
    # free space (None) never blocks a write; the tests of the check give their own reading.
    monkeypatch.setattr(scratch, "free_bytes", lambda _p: None)
    # One attempt = no retry, so a test that asserts a refusal returns immediately instead of
    # sleeping the real backoff. The retry SCHEDULE has its own tests, which set this explicitly.
    monkeypatch.setattr(scratch, "RETRY_ATTEMPTS", 1)
    # The one-shot pressure dump is process-global; reset it so each test sees a first refusal.
    monkeypatch.setattr(scratch, "_PRESSURE_DIAGNOSED", False)
    yield


def _req(**over):
    base = {"accessCode": "code-A", "seed": 0, "splits": ["val"], "rolloutHorizon": 16,
            "exposeStaticFields": False, "datasetId": "d1"}
    base.update(over)
    return base


def _loader(nbytes: int = 8192):
    """A decode of a known size, counting how many times it actually ran."""
    calls = {"n": 0}

    def load():
        calls["n"] += 1
        return {"val": [{"data_out": np.zeros(nbytes // 8, dtype=np.float64), "dt": 0.1}]}
    return load, calls


# --- the cache cap ----------------------------------------------------------------------------

def test_payload_is_estimated_before_it_is_written():
    # The cap has to be enforced BEFORE the bytes land, so the estimate is from the arrays in hand.
    data = {"val": [{"a": np.zeros(1000, dtype=np.float64), "dt": 0.1},
                    {"a": np.zeros(500, dtype=np.float32)}]}
    assert scratch.estimate_payload_bytes(data) == 1000 * 8 + 500 * 4


def test_an_entry_larger_than_the_whole_cap_is_never_cached(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", str(tmp_path))
    monkeypatch.setattr(scratch, "CACHE_MAX_BYTES", 4096)
    load, calls = _loader(nbytes=65536)

    _, first = _cached_load(_req(), load)
    _, second = _cached_load(_req(), load)

    assert (first, second) == ("miss", "miss")   # never cached, so never hit
    assert calls["n"] == 2                       # it re-decoded, which is the whole cost of declining
    assert list(tmp_path.glob("*.pkl")) == []    # and nothing landed on the disk we are protecting


def test_the_cache_evicts_least_recently_written_entries_to_stay_under_the_cap(tmp_path, monkeypatch):
    # A run varies `splits` and `rolloutHorizon` between its selection, gate and control evals, so it
    # accumulates several entries holding the same windows. That is what made the directory 48 GB.
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", str(tmp_path))
    monkeypatch.setattr(scratch, "CACHE_MAX_BYTES", 3 * 16384)
    load, _ = _loader(nbytes=16384)

    horizons = [8, 16, 32, 64, 128]
    for horizon in horizons:
        _cached_load(_req(rolloutHorizon=horizon), load)
        time.sleep(0.01)  # distinct mtimes: eviction order is least-recently-written

    resident = {p.name for p in tmp_path.glob("*.pkl")}
    assert len(resident) <= 3, "the cache grew past its cap"
    # The newest key survived; the oldest was evicted.
    assert f"{_split_cache_key(_req(rolloutHorizon=128))}.pkl" in resident
    assert f"{_split_cache_key(_req(rolloutHorizon=8))}.pkl" not in resident


def test_an_evicted_key_re_decodes_to_the_same_arrays(tmp_path, monkeypatch):
    # Eviction is only ever a performance cost: the decode is deterministic in the key, so what comes
    # back after an eviction is what the cache would have returned. If this were not true, a storage
    # policy would be changing results.
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", str(tmp_path))
    values = iter([1.0, 1.0])

    def load():
        return {"val": [{"data_out": np.full(64, next(values)), "dt": 0.1}]}

    monkeypatch.setattr(scratch, "CACHE_MAX_BYTES", 64 * 1024)
    cached, status = _cached_load(_req(), load)
    assert status == "miss"
    monkeypatch.setattr(scratch, "CACHE_MAX_BYTES", 1)   # every entry now oversize
    fresh, status = _cached_load(_req(), load)
    np.testing.assert_array_equal(cached["val"][0]["data_out"], fresh["val"][0]["data_out"])


def test_a_full_filesystem_stops_the_cache_writing_rather_than_failing_the_eval(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", str(tmp_path))
    monkeypatch.setattr(scratch, "free_bytes", lambda _p: 2 * scratch.GIB)   # below the 4 GiB floor
    load, calls = _loader()

    data, status = _cached_load(_req(), load)

    assert status == "miss"                      # the eval proceeded...
    assert data["val"][0]["dt"] == 0.1           # ...with real decoded data
    assert list(tmp_path.glob("*.pkl")) == []    # ...and wrote nothing to the almost-full disk
    assert calls["n"] == 1


def test_an_unknown_free_space_does_not_stop_the_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", str(tmp_path))
    monkeypatch.setattr(scratch, "free_bytes", lambda _p: None)
    load, _ = _loader()
    assert _cached_load(_req(), load)[1] == "miss"
    assert len(list(tmp_path.glob("*.pkl"))) == 1


# --- the eval scratch -------------------------------------------------------------------------

def test_the_scratch_root_is_honoured_so_the_bulk_can_leave_the_shared_disk(tmp_path, monkeypatch):
    root = tmp_path / "roomier-filesystem"
    monkeypatch.setenv("AUTOSIM_EVAL_SCRATCH_DIR", str(root))
    path = scratch.make_eval_scratch()
    try:
        assert os.path.dirname(path) == str(root)   # created under the nominated root, not TMPDIR
        assert os.path.basename(path).startswith("autosim-eval-")
    finally:
        scratch.drop_eval_scratch(path)
    assert not os.path.exists(path)


def test_it_refuses_LOUDLY_when_this_eval_would_not_fit(tmp_path, monkeypatch):
    # Failing this eval with a message naming the filesystem is the intended outcome. Writing tens of
    # GB onto an almost-full shared disk turns this run's optimism into somebody else's ENOSPC — and
    # an infrastructure failure that reads like a scientific result is the worse of the two bugs.
    monkeypatch.setenv("AUTOSIM_EVAL_SCRATCH_DIR", str(tmp_path))
    monkeypatch.setattr(scratch, "free_bytes", lambda _p: 20 * scratch.GIB)

    with pytest.raises(OSError) as excinfo:
        scratch.make_eval_scratch(required_bytes=29 * scratch.GIB)

    assert str(tmp_path) in str(excinfo.value)                    # names the filesystem it refused
    assert "scratch free-space floor" in str(excinfo.value)       # and the check that refused it
    assert "AUTOSIM_EVAL_SCRATCH_DIR" in str(excinfo.value)       # and the setting that moves it


def test_the_guard_is_sized_against_the_eval_not_an_absolute_floor(tmp_path, monkeypatch):
    # The same 10 GiB-free node must RUN a small 2D eval and REFUSE a 3D one. An absolute floor
    # cannot express that, so it would either strand healthy 2D rows or admit the ENOSPC.
    monkeypatch.setenv("AUTOSIM_EVAL_SCRATCH_DIR", str(tmp_path))
    monkeypatch.setattr(scratch, "free_bytes", lambda _p: 10 * scratch.GIB)

    path = scratch.make_eval_scratch(required_bytes=scratch.GIB // 2)
    try:
        assert os.path.isdir(path)
    finally:
        scratch.drop_eval_scratch(path)


# --- the proportional headroom ----------------------------------------------------

def test_the_default_headroom_is_proportional_to_the_eval_not_a_flat_constant(monkeypatch):
    # The arithmetic, stated directly, because it is what the 0.2 GiB miss turned on.
    assert scratch.min_free_bytes(0) == 4 * scratch.GIB                 # no estimate => the floor
    assert scratch.min_free_bytes(scratch.GIB) == 4 * scratch.GIB       # small eval => still floor
    assert scratch.min_free_bytes(3 * scratch.GIB) == 6 * scratch.GIB   # 2x, once 2x exceeds it
    assert scratch.min_free_bytes(29 * scratch.GIB) == 58 * scratch.GIB  # the 3D class asks for more


def test_156758_now_runs_where_the_flat_floor_refused_it_by_0_2_GiB(tmp_path, monkeypatch):
    # THE regression case, in its measured numbers: node-8 sat at a steady 18.2 GiB free and the
    # shear_ds eval needed 2.4 GiB. Under the flat 16 GiB floor, 18.2 - 2.4 = 15.8 < 16.0 refused
    # it three iterations running and the fail-fast guard destroyed the cell at iteration 20/30.
    monkeypatch.setenv("AUTOSIM_EVAL_SCRATCH_DIR", str(tmp_path))
    monkeypatch.setattr(scratch, "free_bytes", lambda _p: int(18.2 * scratch.GIB))
    required = int(2.4 * scratch.GIB)

    path = scratch.make_eval_scratch(required_bytes=required)            # ...it runs now
    try:
        assert os.path.isdir(path)
    finally:
        scratch.drop_eval_scratch(path)

    # ...and the protection the floor exists for is INTACT: the same node still refuses a 3D eval.
    with pytest.raises(OSError):
        scratch.make_eval_scratch(required_bytes=29 * scratch.GIB)


# --- the bounded retry --------------------------------------------------------------------------

def test_a_transient_squeeze_is_re_checked_instead_of_counting_as_an_abort(tmp_path, monkeypatch):
    # 156758's own trace is the evidence: iteration 15 SUCCEEDED between refused iterations 14 and
    # 17. A condition that clears on its own must not spend one of the three consecutive infra
    # failures that end a run.
    monkeypatch.setenv("AUTOSIM_EVAL_SCRATCH_DIR", str(tmp_path))
    monkeypatch.setattr(scratch, "RETRY_ATTEMPTS", 3)
    slept: list[float] = []
    monkeypatch.setattr(scratch, "_sleep", slept.append)
    readings = iter([scratch.GIB, 40 * scratch.GIB])       # squeezed, then recovered
    monkeypatch.setattr(scratch, "free_bytes", lambda _p: next(readings))

    path = scratch.make_eval_scratch(required_bytes=2 * scratch.GIB)
    try:
        assert os.path.isdir(path)          # the eval ran on the second look
    finally:
        scratch.drop_eval_scratch(path)
    assert slept == [60.0]                  # ...having waited exactly one backoff, not a schedule


def test_a_genuinely_full_disk_still_aborts_within_a_bounded_wall_time(tmp_path, monkeypatch):
    # The bound is the load-bearing half. A retry that never gives up would spend a 3-day wall
    # against a standing condition, and one that outran the control plane's eval timeout would be
    # re-read as a CANDIDATE failure — the misattribution the infra guard exists to prevent.
    monkeypatch.setenv("AUTOSIM_EVAL_SCRATCH_DIR", str(tmp_path))
    monkeypatch.setattr(scratch, "RETRY_ATTEMPTS", 3)
    slept: list[float] = []
    monkeypatch.setattr(scratch, "_sleep", slept.append)
    monkeypatch.setattr(scratch, "free_bytes", lambda _p: scratch.GIB)

    with pytest.raises(OSError) as excinfo:
        scratch.make_eval_scratch(required_bytes=2 * scratch.GIB)

    assert slept == [60.0, 120.0]                       # doubling, and exactly attempts-1 of them
    assert sum(slept) == 180.0                          # 3 min << the 3720 s eval timeout
    assert sum(slept) <= scratch.RETRY_MAX_SECONDS
    assert "Re-checked 3 time(s)" in str(excinfo.value)  # the message says what it waited out
    assert "scratch free-space floor" in str(excinfo.value)


def test_the_total_wait_is_capped_even_when_the_attempt_count_is_raised(tmp_path, monkeypatch):
    # Two knobs on purpose: raising the attempt count must not silently walk the wait into the eval
    # timeout, so the ceiling truncates the schedule and then gives up.
    monkeypatch.setenv("AUTOSIM_EVAL_SCRATCH_DIR", str(tmp_path))
    monkeypatch.setattr(scratch, "RETRY_ATTEMPTS", 99)
    monkeypatch.setattr(scratch, "RETRY_MAX_SECONDS", 200.0)
    slept: list[float] = []
    monkeypatch.setattr(scratch, "_sleep", slept.append)
    monkeypatch.setattr(scratch, "free_bytes", lambda _p: scratch.GIB)

    with pytest.raises(OSError):
        scratch.make_eval_scratch(required_bytes=2 * scratch.GIB)

    assert sum(slept) <= 200.0
    assert len(slept) < 99


def test_retry_is_off_when_the_attempt_count_is_one(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOSIM_EVAL_SCRATCH_DIR", str(tmp_path))
    monkeypatch.setattr(scratch, "RETRY_ATTEMPTS", 1)
    slept: list[float] = []
    monkeypatch.setattr(scratch, "_sleep", slept.append)
    monkeypatch.setattr(scratch, "free_bytes", lambda _p: scratch.GIB)

    with pytest.raises(OSError):
        scratch.make_eval_scratch(required_bytes=2 * scratch.GIB)
    assert slept == []


# --- the one-shot pressure dump -----------------------------------------------------------------

def test_the_first_refusal_dumps_df_and_the_top_consumers_exactly_once(tmp_path, monkeypatch, capsys):
    # A refusal log that names neither how full the filesystem is nor what holds it leaves the
    # answer (for example a foreign 87 GiB orphan) to a search across nodes, when it is visible in
    # one `du`. Log-only: no admission decision, no score, no byte on disk depends on it.
    monkeypatch.setenv("AUTOSIM_EVAL_SCRATCH_DIR", str(tmp_path))
    (tmp_path / "foreign-orphan").mkdir()
    (tmp_path / "foreign-orphan" / "blob").write_bytes(b"x" * 200_000)
    monkeypatch.setattr(scratch, "free_bytes", lambda _p: scratch.GIB)

    with pytest.raises(OSError):
        scratch.make_eval_scratch(required_bytes=2 * scratch.GIB)
    first = capsys.readouterr().err
    assert "disk pressure on" in first
    assert "[scratch] df:" in first          # how full the filesystem is...
    assert "foreign-orphan" in first         # ...and who is holding it

    # ONE-SHOT: the second refusal must not repeat the listing, or a stuck run buries its own log.
    with pytest.raises(OSError):
        scratch.make_eval_scratch(required_bytes=2 * scratch.GIB)
    assert "disk pressure on" not in capsys.readouterr().err


def test_the_diagnostic_never_fails_the_eval_it_is_diagnosing(tmp_path, monkeypatch, capsys):
    # It runs on a node that is already in trouble. A `du` that hangs, or a `df` that is missing,
    # must cost a log line and nothing else.
    def explode(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd="du", timeout=scratch.DIAGNOSTIC_TIMEOUT_SECONDS)
    monkeypatch.setattr(scratch.subprocess, "run", explode)

    scratch.diagnose_disk_pressure(str(tmp_path))    # must not raise

    err = capsys.readouterr().err
    assert "one-shot diagnostic follows" in err
    assert "diagnostic `df` unavailable" in err      # it reported the failure instead of hiding it


def test_finished_inputs_are_released_before_the_response_is_read(tmp_path):
    request = tmp_path / "request.npz"
    fit = tmp_path / "train_fit.npz"
    response = tmp_path / "response.npz"
    for path in (request, fit, response):
        path.write_bytes(b"x" * 1024)

    scratch.drop_paths([str(request), str(fit), str(tmp_path / "never-written.npz")])

    assert not request.exists() and not fit.exists()   # the child's inputs are dead weight
    assert response.exists()                           # the parent still needs this one


# The control plane kills a timed-out eval's whole process group. Before the registry below, the
# `finally` never ran on that path and EVERY timed-out eval stranded its entire scratch — tens of GB
# — while the run carried calmly on to the next iteration.
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_a_signalled_eval_takes_its_scratch_with_it(tmp_path):
    marker = tmp_path / "path.txt"
    program = (
        "import sys, time\n"
        "sys.path.insert(0, %r)\n"
        "from autosim_eval import scratch\n"
        "scratch.free_bytes = lambda _p: None\n"
        "p = scratch.make_eval_scratch()\n"
        "open(%r, 'w').write(p)\n"
        "open(p + '/response.npz', 'wb').write(b'x' * 4096)\n"
        "time.sleep(30)\n"
    ) % (os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(scratch.__file__)))),
         str(marker))
    env = {**os.environ, "AUTOSIM_EVAL_SCRATCH_DIR": str(tmp_path / "root")}
    child = subprocess.Popen([sys.executable, "-c", program], env=env)
    try:
        for _ in range(400):
            if marker.exists():
                break
            time.sleep(0.025)
        created = marker.read_text().strip()
        assert os.path.isdir(created)

        child.send_signal(signal.SIGTERM)
        child.wait(timeout=30)

        assert not os.path.exists(created), "a SIGTERMed eval stranded its scratch"
        # It died OF the signal: cleaning up must never turn a walltime kill into a clean exit.
        assert child.returncode in (-signal.SIGTERM, 128 + signal.SIGTERM)
    finally:
        if child.poll() is None:
            child.kill()
