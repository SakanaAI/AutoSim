"""Test-session guard: keep environment values out of test reports.

pytest's assertion introspection prints the repr of every object an ``assert`` touches. An
``assert`` that mentions the process environment (``"X" not in os.environ``,
``os.environ.get("X") is None``) therefore prints every environment variable with its value when
it fails, including the credentials of the machine that runs the tests. This guard replaces the
repr of the process environment for the test session. Lookups and mutation are unchanged.

Prefer asserting on a local value all the same (``value = os.environ.get("X")`` and then
``assert value is None``): the report then shows the one value that matters.
"""
import os


def _environ_repr_without_values(self) -> str:
    return f"environ(<{len(self)} variables; values hidden in test reports>)"


def pytest_configure(config) -> None:
    type(os.environ).__repr__ = _environ_repr_without_values
