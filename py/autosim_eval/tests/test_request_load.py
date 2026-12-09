"""The sandboxed child reads each request member once.

`NpzFile[key]` returns a new full array on every access and a per-sample index is a view that keeps
it alive, so reading `z[key][i]` per sample held one copy of the whole split per sample (memory grew
with the square of the window count). The loader must share one array per member.
"""
import numpy as np

from autosim_eval import runner, simulation_runner


def test_load_request_shares_one_array_per_member(tmp_path):
    rng = np.random.default_rng(0)
    samples = [{"data_in": rng.normal(size=(20, 1, 3)).astype(np.float32),
                "data_out": np.zeros((5, 1, 3), dtype=np.float32),
                "scalars": np.array([1.0, float(i)]), "dt": 1.0} for i in range(40)]
    runner._write_request(str(tmp_path), {"val": samples}, fit_enabled=False)
    loaded = simulation_runner._load_request(str(tmp_path))["val"]
    assert len(loaded) == len(samples)
    for s, got in zip(samples, loaded):
        np.testing.assert_array_equal(got["data_in"], s["data_in"])
        np.testing.assert_array_equal(got["scalars"], s["scalars"])
        assert got["horizon"] == 5 and got["expected_step"] == (1, 3) and got["dt"] == 1.0
    assert len({id(g["data_in"].base) for g in loaded}) == 1
    assert len({id(g["scalars"].base) for g in loaded}) == 1
