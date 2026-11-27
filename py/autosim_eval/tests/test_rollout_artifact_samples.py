"""Which selection samples the viewer artifact stages: the first ones, or the dataset's retained cases."""
import numpy as np
import pytest

from autosim_eval import rollout_artifact as R


def _stage_scalars(tmp_path, retained, n_pool=10):
    truth = [np.full((3, 2, 4, 1), float(i)) for i in range(n_pool)]
    rolled = [{"preds": t + 0.5} for t in truth]
    # Two leading scalars per sample, as a calendar (year, day of year), in a shuffled order.
    order = [7, 2, 9, 0, 5, 1, 8, 3, 6, 4][:n_pool]
    samples = [{"data_in": np.full((2, 2, 4, 1), float(i)), "data_out": truth[i],
                "scalars": [2000.0 + order[i], float(10 * order[i]), 0.25], "dt": 1.0} for i in range(n_pool)]
    path = str(tmp_path / "scalars.npz")
    profile = None if retained is None else {"retainedCases": retained}
    R.stage_rollout_artifact(path, rolled, samples, {"datasetId": "d"}, {"valRmse": 0.5}, ["z"], n_samples=3,
                             scoring_profile=profile)
    return np.load(path, allow_pickle=True)


def test_the_first_samples_are_staged_without_retained_cases(tmp_path):
    art = _stage_scalars(tmp_path, None)
    assert int(art["n_samples"]) == 3 and "sample_index" not in art.files
    assert [float(art[f"truth_{i}"].flat[0]) for i in range(3)] == [0.0, 1.0, 2.0]


def test_retained_cases_stage_the_named_samples_in_the_listed_order(tmp_path):
    art = _stage_scalars(tmp_path, [[2005, 50], [2009, 90], [2001, 10]])
    # order index of year 2005 is position 4, 2009 position 2, 2001 position 5
    assert int(art["n_samples"]) == 3 and list(art["sample_index"]) == [4, 2, 5]
    assert [list(art[f"scalars_{i}"][:2]) for i in range(3)] == [[2005.0, 50.0], [2009.0, 90.0], [2001.0, 10.0]]
    assert [float(art[f"truth_{i}"].flat[0]) for i in range(3)] == [4.0, 2.0, 5.0]


def test_a_retained_case_without_a_match_is_skipped(tmp_path):
    art = _stage_scalars(tmp_path, [[2003, 30], [1999, 1], [2003, 30]])
    assert int(art["n_samples"]) == 1 and list(art["sample_index"]) == [7]


def test_malformed_retained_cases_are_refused(tmp_path):
    with pytest.raises(ValueError, match="retainedCases"):
        _stage_scalars(tmp_path, [2003, 30])
