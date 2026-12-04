"""Version ids: the stored form `<dataset>-v<n>`, the earlier form `<dataset>-s<nnn>`, and `V<n>`."""

import pytest

from autosim_eval.version_ids import parse_version_id, version_id, version_label, version_number, version_sort_key


def test_new_and_earlier_forms_parse_to_the_same_number():
    assert version_id("plankton_patches", 3) == "plankton_patches-v3"
    assert parse_version_id("plankton_patches-v3") == ("plankton_patches", 3, False)
    assert parse_version_id("plankton_patches-s003") == ("plankton_patches", 3, True)
    assert version_number("grid-s1-v12") == 12


def test_other_ids_are_not_versions():
    for other in ("rotation-a001", "rotation-c002", "rotation-o-0123abcd", "rotation", "rotation-v0", "", None):
        assert parse_version_id(other) is None
    assert version_label("rotation-a001") == "rotation-a001"


def test_labels_and_numeric_order():
    assert version_label("rotation-v7") == "V7"
    assert version_label("rotation-s007") == "V7"
    assert version_label("rotation-v7", dataset_prefix=True) == "rotation V7"
    ids = ["rotation-v10", "rotation-v2", "rotation-s001", "rotation-v9"]
    assert sorted(ids, key=version_sort_key) == ["rotation-s001", "rotation-v2", "rotation-v9", "rotation-v10"]


def test_version_numbers_start_at_one():
    with pytest.raises(ValueError):
        version_id("rotation", 0)
