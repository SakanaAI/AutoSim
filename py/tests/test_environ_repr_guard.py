"""The test session must never print environment values (see ``py/conftest.py``)."""
import os


def test_environment_repr_hides_values(monkeypatch):
    marker = "guard-marker-value-5f1c"
    monkeypatch.setenv("AUTOSIM_TEST_GUARD_MARKER", marker)
    # Compute the booleans first: an assert on the repr itself would print it on failure.
    leaked = marker in repr(os.environ)
    name_leaked = "AUTOSIM_TEST_GUARD_MARKER" in repr(os.environ)
    assert not leaked
    assert not name_leaked


def test_environment_lookups_are_unchanged(monkeypatch):
    monkeypatch.setenv("AUTOSIM_TEST_GUARD_MARKER", "x")
    value = os.environ.get("AUTOSIM_TEST_GUARD_MARKER")
    assert value == "x"
