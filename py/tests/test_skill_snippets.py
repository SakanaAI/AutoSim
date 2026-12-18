"""The JSON snippets of the bundled skills (``skills/*/SKILL.md``) pass the draft validation of
``autosim problem new`` (schema ``autosim-problem/1``, ``autosim_eval/scaffold.py``).

A coding agent copies these snippets into a user's ``draft.json``. Every fenced ``json`` block of a
skill is one of the shapes below and is validated as part of a draft:

  * a whole draft (it has ``schema``);
  * a split object (it has ``rule``), or a list of split objects, placed in ``split`` of a base draft;
  * a metric draft (it has ``functions``), placed in ``metrics`` with a stub metric file that defines
    the named functions;
  * a goal (it has ``question``), placed in ``goal``;
  * a rubric (it has ``components`` or ``cheatSignatures``), validated against the ``rubrics/<id>.json``
    schema (``components``, ``cheatSignatures``, ``notes``).

A block of any other shape fails the test, so a new kind of snippet gets a validation here first.
"""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pytest

PY = Path(__file__).resolve().parents[1]  # py/
sys.path.insert(0, str(PY))

from autosim_eval.scaffold import SCHEMA, ScaffoldError, parse_draft  # noqa: E402

SKILLS = PY.parent / "skills"
_FENCE = re.compile(r"^```json[ \t]*\n(.*?)^```", re.MULTILINE | re.DOTALL)

BASE_DRAFT = {
    "schema": SCHEMA,
    "id": "skill_snippet",
    "description": "Base draft that a skill snippet is placed in.",
    "fields": {"u": {"unit": "m/s", "description": "velocity"}},
    "dt": 0.1,
    "windows": {"input": 4, "horizon": 8},
    "split": {"rule": "trajectory", "seed": 0, "fractions": {"val": 0.25, "test": 0.25}},
}

BASE_PREDICT_DRAFT = {
    "schema": SCHEMA,
    "id": "skill_snippet_predict",
    "protocol": "predict",
    "description": "Base predict draft that a skill snippet is placed in.",
    "inputs": {"x": {"unit": "1", "description": "input feature"}},
    "targets": {"y": {"unit": "1", "description": "target output"}},
    "split": {"rule": "random", "seed": 0, "fractions": {"val": 0.2, "test": 0.2}},
}


def _blocks() -> list[tuple[str, int, str]]:
    """(skill file, line number, block text) of every fenced json block of the bundled skills."""
    out = []
    for path in sorted(SKILLS.glob("*/SKILL.md")):
        text = path.read_text()
        for m in _FENCE.finditer(text):
            out.append((f"{path.parent.name}/SKILL.md", text.count("\n", 0, m.start()) + 1, m.group(1)))
    return out


def _draft_with(key: str, value, base: dict | None = None) -> dict:
    draft = copy.deepcopy(BASE_DRAFT if base is None else base)
    draft[key] = value
    return draft


def _validate_split(split: dict, tmp_path: Path) -> None:
    base = BASE_PREDICT_DRAFT if split.get("rule") == "random" else BASE_DRAFT
    parse_draft(_draft_with("split", split, base), str(tmp_path))


def _validate(snippet, tmp_path: Path) -> None:
    if isinstance(snippet, dict) and "schema" in snippet:
        parse_draft(snippet, str(tmp_path))
    elif isinstance(snippet, list) and snippet and all(isinstance(s, dict) and "rule" in s for s in snippet):
        for split in snippet:
            _validate_split(split, tmp_path)
    elif isinstance(snippet, dict) and "rule" in snippet:
        _validate_split(snippet, tmp_path)
    elif isinstance(snippet, dict) and "functions" in snippet:
        names = {str(f.get("function", "")) for f in snippet.get("functions") or [] if isinstance(f, dict)}
        if snippet.get("file"):
            stubs = "".join(f"def {n}(pred, truth, sample, profile):\n    return 0.0\n\n" for n in sorted(names) if n)
            (tmp_path / str(snippet["file"])).write_text(stubs)
        for helper in snippet.get("helpers") or []:
            (tmp_path / str(helper)).write_text("")
        parse_draft(_draft_with("metrics", snippet), str(tmp_path))
    elif isinstance(snippet, dict) and "question" in snippet:
        parse_draft(_draft_with("goal", snippet), str(tmp_path))
    elif isinstance(snippet, dict) and ("components" in snippet or "cheatSignatures" in snippet):
        _validate_rubric(snippet)
    else:
        raise AssertionError("unrecognized json block: add its validation to py/tests/test_skill_snippets.py")


def _validate_rubric(snippet: dict) -> None:
    allowed = {"components", "cheatSignatures", "notes"}
    unknown = sorted(set(snippet) - allowed)
    if unknown:
        raise ScaffoldError(f"rubric takes only {sorted(allowed)}, got {unknown}")
    for key in ("components", "cheatSignatures"):
        if key in snippet:
            val = snippet[key]
            if not isinstance(val, list) or not all(isinstance(item, str) and item.strip() for item in val):
                raise ScaffoldError(f"rubric.{key} must be a list of non-empty strings")
    if "notes" in snippet and not isinstance(snippet["notes"], str):
        raise ScaffoldError("rubric.notes must be a string")


def test_skills_have_json_snippets():
    assert any(name.startswith("autosim-prepare-data/") for name, _, _ in _blocks())


@pytest.mark.parametrize("name,line,block", _blocks(), ids=[f"{n}:{ln}" for n, ln, _ in _blocks()])
def test_skill_json_snippet_is_a_valid_draft_part(name, line, block, tmp_path):
    try:
        snippet = json.loads(block)
    except json.JSONDecodeError as exc:
        pytest.fail(f"{name} line {line}: the json block does not parse: {exc}")
    try:
        _validate(snippet, tmp_path)
    except ScaffoldError as exc:
        pytest.fail(f"{name} line {line}: autosim problem new refuses the snippet: {exc}")


def test_validation_refuses_the_old_split_key(tmp_path):
    """The check catches a snippet that names the split key of a group split `by` (the key is `key`)."""
    with pytest.raises(ScaffoldError, match="split takes only"):
        _validate({"rule": "group", "by": "<array>", "seed": 0, "fractions": {"val": 0.25, "test": 0.25}}, tmp_path)


def test_validation_refuses_unknown_rubric_key(tmp_path):
    with pytest.raises(ScaffoldError, match="rubric takes only"):
        _validate({"components": ["mass conservation"], "extra": True}, tmp_path)
