"""Math-to-code mapping of a program version: the equations beside the code lines that implement them.

A mapping is a JSON file in the run directory, one file per program version::

    <run>/analysis-content/mappings/<version id>.json

    {
      "schema": "autosim.math-code-mapping/v1",
      "versionId": "my_problem-s009",
      "language": "python",
      "sourceSha256": "<sha256 of the version's source text, UTF-8>",
      "overview": "One or two sentences on what the program models.",
      "symbols": [{"symbol": "u", "meaning": "concentration", "unit": "1"}],
      "entries": [
        {
          "term": "diffusion of u",
          "category": "diffusion",
          "equation": "D_u \\nabla^2 u",
          "description": "One sentence for a scientist who does not program.",
          "lines": [[120, 134], [140, 141]],
          "parameters": ["D_u"]
        }
      ]
    }

``symbols``, ``overview``, ``parameters`` and ``sourceSha256`` are optional. When
``sourceSha256`` is given and differs from the source the run holds, the view warns that the
line numbers may not match. See ``docs/analysis-content.md``.
"""

from __future__ import annotations

import hashlib
import html as _html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .run import Run, display_unit

SCHEMA = "autosim.math-code-mapping/v1"
CONTENT_DIR = "analysis-content"
# Background and border color of entry n (cycled): the code lines of entry n carry the same color.
PALETTE = [
    ("#e8f0fe", "#2a78d6"),
    ("#e6f4ea", "#1e7b3a"),
    ("#fef7e0", "#c27c0e"),
    ("#fce8e6", "#b42318"),
    ("#f3e8fd", "#7b3fb8"),
    ("#e4f7fb", "#0b7f93"),
    ("#fdeee0", "#c25a0e"),
    ("#eceff1", "#5f6b73"),
]
HOW_TO_PRODUCE = (
    "A mapping is stored in `analysis-content/mappings/<version id>.json` (see `docs/analysis-content.md`). "
    "Run `autosim analyze --kb <run>/kb.sqlite` to generate mappings, parameter tracking, and discoveries."
)


def _mo():
    import marimo as mo

    return mo


@dataclass
class Entry:
    """One mathematical term and the code lines that implement it."""

    term: str
    category: str
    equation: str
    description: str = ""
    lines: list[tuple[int, int]] = field(default_factory=list)
    parameters: list[str] = field(default_factory=list)

    def line_text(self) -> str:
        if not self.lines:
            return "no lines"
        if len(self.lines) == 1 and self.lines[0][0] == self.lines[0][1]:
            return f"line {self.lines[0][0]}"
        return "lines " + ", ".join(f"{a}" if a == b else f"{a} to {b}" for a, b in self.lines)


@dataclass
class Mapping:
    """The mapping of one program version."""

    version_id: str
    entries: list[Entry]
    language: str = ""
    overview: str = ""
    source_sha256: str = ""
    symbols: list[dict] = field(default_factory=list)
    path: Path | None = None


class MappingError(ValueError):
    """The mapping file exists but does not follow the format."""


def content_dir(run: Run) -> Path:
    """The directory of generated analysis content in a run directory."""
    return run.root / CONTENT_DIR


def mapping_path(run: Run, version_id: str) -> Path:
    return content_dir(run) / "mappings" / f"{version_id}.json"


def _ranges(value) -> list[tuple[int, int]]:
    out = []
    for item in value or []:
        if isinstance(item, int):
            item = [item, item]
        if not (isinstance(item, (list, tuple)) and len(item) == 2 and all(isinstance(n, int) for n in item)):
            raise MappingError(f"line range {item!r} is not [start, end]")
        start, end = item
        if start < 1 or end < start:
            raise MappingError(f"line range {item!r} is empty or starts before line 1")
        out.append((start, end))
    return out


def parse_mapping(data: dict, path: Path | None = None) -> Mapping:
    """A :class:`Mapping` from the decoded JSON of a mapping file."""
    if not isinstance(data, dict):
        raise MappingError("the file does not hold a JSON object")
    if data.get("schema") != SCHEMA:
        raise MappingError(f"schema is {data.get('schema')!r}, expected {SCHEMA!r}")
    entries = []
    for i, raw in enumerate(data.get("entries") or []):
        if not isinstance(raw, dict) or not raw.get("equation") or not raw.get("term"):
            raise MappingError(f"entry {i + 1} needs a term and an equation")
        entries.append(
            Entry(
                term=str(raw["term"]),
                category=str(raw.get("category") or "other"),
                equation=str(raw["equation"]),
                description=str(raw.get("description") or ""),
                lines=_ranges(raw.get("lines")),
                parameters=[str(p) for p in raw.get("parameters") or []],
            )
        )
    return Mapping(
        version_id=str(data.get("versionId") or ""),
        entries=entries,
        language=str(data.get("language") or ""),
        overview=str(data.get("overview") or ""),
        source_sha256=str(data.get("sourceSha256") or ""),
        symbols=[s for s in data.get("symbols") or [] if isinstance(s, dict)],
        path=path,
    )


def load_mapping(run: Run, version_id: str) -> Mapping | None:
    """The mapping of a version, or ``None`` when the run has none. Raises :class:`MappingError`
    when the file exists and does not follow the format."""
    vid = run.resolve(version_id) or version_id
    path = mapping_path(run, vid)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except ValueError as error:
        raise MappingError(f"{path.name} is not valid JSON: {error}") from error
    mapping = parse_mapping(data, path)
    mapping.version_id = mapping.version_id or vid
    return mapping


def source_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def check_mapping(run: Run, mapping: Mapping) -> list[str]:
    """Problems of a mapping against the version's source: missing source, changed source,
    ranges outside the file, entries without lines. An empty list means no problem was found;
    whether each range implements its equation is checked by reading."""
    problems = []
    source = run.source(mapping.version_id)
    if source is None:
        return [f"the source of {mapping.version_id} is not in this copy of the run"]
    if mapping.source_sha256 and mapping.source_sha256 != source_sha256(source):
        problems.append("the source differs from the one the mapping was written for; line numbers may not match")
    n = len(source.splitlines())
    for i, entry in enumerate(mapping.entries, 1):
        if not entry.lines:
            problems.append(f"entry {i} ({entry.term}) maps to no lines")
        for start, end in entry.lines:
            if end > n:
                problems.append(f"entry {i} ({entry.term}): lines {start} to {end} end after the last line ({n})")
    return problems


# ---------------------------------------------------------------- views


def _content_calls(run: Run) -> list[dict]:
    path = content_dir(run) / "calls.jsonl"
    rows = []
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def content_status(run: Run, version_id: str | None = None) -> str:
    """Why a run has no mapping for a version (in progress, call failed, or analysis content disabled),
    in one or two sentences; with ``version_id=None`` the same for tracking and discoveries.
    Empty when the run has no analysis-content logs."""
    directory = content_dir(run)
    spec = (run.run_info.get("spec") or {}) if isinstance(run.run_info, dict) else {}
    if spec.get("analysisContent") is False:
        return "The run was started with `--no-analysis-content`, so it wrote no analysis content; `autosim analyze --kb <run>/kb.sqlite` writes it afterwards."
    if not (directory / "state.json").is_file() and not (directory / "calls.jsonl").is_file():
        return ""
    try:
        state = json.loads((directory / "state.json").read_text()) if (directory / "state.json").is_file() else {}
    except ValueError:
        state = {}
    calls = _content_calls(run)
    if version_id is None:
        failed = [c for c in calls if c.get("kind") == "discoveries" and not c.get("ok")]
        if failed and not any(c.get("kind") == "discoveries" and c.get("ok") for c in calls[calls.index(failed[-1]):]):
            problems = "; ".join(str(p) for p in failed[-1].get("problems") or [failed[-1].get("failure") or "no reason recorded"])
            return f"The run's last call for its discoveries text failed ({problems[:300]})."
        return "AutoSim writes the mappings, the tracking and the discoveries text after each iteration; the run has not written them yet."
    label = run.versions[version_id].label if version_id in run.versions else version_id
    failures = (state.get("failed") or {}).get(version_id)
    if failures:
        last = next((c for c in reversed(calls) if c.get("kind") == "mapping" and c.get("versionId") == version_id and not c.get("ok")), {})
        problems = "; ".join(str(p) for p in last.get("problems") or [last.get("failure") or "no reason recorded"])
        times = "once" if failures == 1 else f"{failures} times"
        return (f"The run's call for the mapping of {label} failed {times} (with its repair round), so the run wrote no mapping for it. "
                f"Last problems: {problems[:300]}. `autosim analyze --kb <run>/kb.sqlite --retry-failed` tries it again.")
    version = run.versions.get(version_id)
    if version is not None and not version.admitted:
        return f"{label} is a rejected attempt; the run writes mappings of admitted versions only."
    return f"AutoSim writes the mapping of each admitted version after its iteration; the run has not written one for {label} yet."


def _notice(run: Run, version_id: str):
    mo = _mo()
    label = run.versions[version_id].label if version_id in run.versions else version_id
    status = content_status(run, version_id)
    if status:
        return mo.callout(mo.md(f"**No math-to-code mapping is recorded for {label}.** {status}"), kind="neutral")
    return mo.callout(mo.md(f"**No math-to-code mapping is recorded for {label}.** {HOW_TO_PRODUCE}"), kind="neutral")


def _line_owner(mapping: Mapping) -> dict[int, list[int]]:
    owner: dict[int, list[int]] = {}
    for i, entry in enumerate(mapping.entries):
        for start, end in entry.lines:
            for n in range(start, end + 1):
                owner.setdefault(n, []).append(i)
    return owner


_CODE_CSS = (
    "<style>.am-code{font:12px/1.5 ui-monospace,Menlo,monospace;overflow:auto;border:1px solid #e4e8e9}"
    ".am-l{display:flex;border-left:3px solid transparent}.am-n{flex:0 0 44px;text-align:right;padding-right:8px;color:#8a949b;user-select:none}"
    ".am-t{flex:1 1 auto;white-space:pre;overflow:hidden}.am-gap{color:#8a949b;padding:2px 0 2px 52px}"
    ".am-b{display:inline-block;min-width:16px;margin-left:4px;padding:0 4px;border-radius:8px;color:#fff;font-size:10px;text-align:center}</style>"
)


def _code_html(source: str, mapping: Mapping, context: int = 2, whole: bool = False, max_height: int = 640) -> str:
    """The source with line numbers; lines of entry n carry entry n's color and number."""
    lines = source.splitlines()
    owner = _line_owner(mapping)
    show = set(range(1, len(lines) + 1)) if whole else {m for n in owner for m in range(n - context, n + context + 1) if 1 <= m <= len(lines)}
    rows, previous = [], 0
    for n in sorted(show):
        if n > previous + 1:
            gap = f"lines {previous + 1} to {n - 1}" if previous + 1 < n - 1 else f"line {n - 1}"
            rows.append(f'<div class="am-gap">{gap} not mapped</div>')
        previous = n
        hits = owner.get(n, [])
        text = _html.escape(lines[n - 1]) or " "
        if hits:
            background, border = PALETTE[hits[0] % len(PALETTE)]
            badge = "".join(f'<span class="am-b" style="background:{PALETTE[i % len(PALETTE)][1]}">{i + 1}</span>' for i in hits)
            rows.append(f'<div class="am-l" style="background:{background};border-left-color:{border}"><span class="am-n">{n}</span><span class="am-t">{text}</span><span>{badge}</span></div>')
        else:
            rows.append(f'<div class="am-l"><span class="am-n">{n}</span><span class="am-t">{text}</span></div>')
    return f'{_CODE_CSS}<div class="am-code" style="max-height:{max_height}px">{"".join(rows)}</div>'


_SPACING = ("\\qquad", "\\quad", "\\;", "\\ ", "~", "\\,")
_EQ_CSS = "<style>.am-eq .katex-display{overflow-x:auto;overflow-y:hidden;margin:4px 0;padding:2px 0}</style>"


def split_equation(equation: str, quad_after: int = 30) -> list[str]:
    r"""Display lines of an equation: split at ``\qquad`` and at commas followed by a spacing
    command (``\quad``, ``\;``, ``\ ``), and at ``\quad`` once the current line has ``quad_after``
    characters. Only top-level separators count: nothing inside braces, brackets, parentheses or an
    environment (``cases``, ``aligned``) is split."""
    parts, current, depth, env, i = [], [], 0, 0, 0

    def flush():
        text = "".join(current).strip()
        if text:
            parts.append(text)
        current.clear()

    while i < len(equation):
        ch = equation[i]
        if ch == "\\":
            match = re.match(r"\\([A-Za-z]+|.)", equation[i:])
            command = match.group(0) if match else ch
            if command == "\\begin":
                env += 1
            elif command == "\\end":
                env -= 1
            top = depth == 0 and env == 0
            if top and (command == "\\qquad" or (command == "\\quad" and len("".join(current).strip()) >= quad_after)):
                flush()
            else:
                current.append(command)
            i += len(command)
            continue
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        elif ch == "," and depth == 0 and env == 0:
            rest = equation[i + 1:].lstrip()
            if rest.startswith(_SPACING[:4]):
                flush()
                i += 1
                while True:  # drop the spacing that followed the comma
                    stripped = equation[i:].lstrip()
                    i = len(equation) - len(stripped)
                    hit = next((sp for sp in _SPACING if stripped.startswith(sp)), None)
                    if hit is None:
                        break
                    i += len(hit)
                continue
        current.append(ch)
        i += 1
    flush()
    return parts or [equation]


def _equation_md(equation: str) -> str:
    return "\n\n".join(f"$$\n{part}\n$$" for part in split_equation(equation))


def _entry_card(i: int, entry: Entry):
    mo = _mo()
    _, border = PALETTE[i % len(PALETTE)]
    params = f" Parameters: {', '.join(f'`{p}`' for p in entry.parameters)}." if entry.parameters else ""
    body = mo.md(f"**{i + 1}. {entry.term}** ({entry.category}, {entry.line_text()})\n\n{_equation_md(entry.equation)}\n\n{entry.description}{params}")
    return mo.Html(f'<div class="am-eq" style="border-left:4px solid {border};padding:2px 0 2px 10px;margin-bottom:6px;min-width:0">{body.text}</div>')


def _excerpt_html(source: str, entry: Entry, i: int, max_height: int = 360) -> str:
    """Only the lines of one entry, with line numbers, in the entry's color."""
    lines = source.splitlines()
    background, border = PALETTE[i % len(PALETTE)]
    rows = []
    for k, (start, end) in enumerate(entry.lines):
        if k:
            rows.append(f'<div class="am-gap">lines {entry.lines[k - 1][1] + 1} to {start - 1} are not part of this term</div>' if start > entry.lines[k - 1][1] + 1 else "")
        for n in range(start, min(end, len(lines)) + 1):
            rows.append(f'<div class="am-l" style="background:{background};border-left-color:{border}"><span class="am-n">{n}</span><span class="am-t">{_html.escape(lines[n - 1]) or " "}</span></div>')
    return f'{_CODE_CSS}<div class="am-code" style="max-height:{max_height}px">{"".join(rows)}</div>'


LAYOUTS = ("file", "by_term")


def mapping_view(run: Run, version_id: str, layout: str = "file", whole_source: bool = False):
    """The equations of a version beside the code lines they map to. Without a mapping file: a
    notice on how to produce one.

    ``layout="file"``: all equations on the left, the source on the right with the mapped lines
    marked by the entry's number and color. ``layout="by_term"``: one row per equation, with only
    the code lines of that equation beside it."""
    mo = _mo()
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, not {layout!r}")
    vid = run.resolve(version_id) or version_id
    if vid not in run.versions:
        return mo.md(f"Version `{version_id}` is not in this run.")
    try:
        mapping = load_mapping(run, vid)
    except MappingError as error:
        return mo.callout(mo.md(f"The mapping file of {run.versions[vid].label} cannot be read: {error}"), kind="warn")
    if mapping is None:
        return _notice(run, vid)
    source = run.source(vid)
    items = []
    head = f"**Math-to-code mapping of {run.versions[vid].label}**: {len(mapping.entries)} terms."
    items.append(mo.md(head + (f" {mapping.overview}" if mapping.overview else "")))
    problems = check_mapping(run, mapping)
    if problems:
        items.append(mo.callout(mo.md("Check of this mapping against the source: " + "; ".join(problems) + "."), kind="warn"))
    if mapping.symbols:
        rows = "\n".join(f"| ${s.get('symbol', '')}$ | {s.get('meaning', '')} | {display_unit(s.get('unit', ''), dimensionless=False)} |" for s in mapping.symbols)
        items.append(mo.accordion({"Symbols": mo.md("| Symbol | Meaning | Unit |\n|---|---|---|\n" + rows)}))
    grid = '<div style="display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);gap:16px;align-items:start;margin-bottom:10px">'
    missing_source = mo.md("The source of this version is not in this copy of the run.").text
    if layout == "by_term":
        for i, entry in enumerate(mapping.entries):
            code = _excerpt_html(source, entry, i) if source is not None else missing_source
            items.append(mo.Html(f'{_EQ_CSS}{grid}<div style="min-width:0">{_entry_card(i, entry).text}</div><div style="min-width:0">{code}</div></div>'))
    else:
        cards = mo.vstack([_entry_card(i, e) for i, e in enumerate(mapping.entries)])
        code = _code_html(source, mapping, whole=whole_source) if source is not None else missing_source
        items.append(mo.Html(f'{_EQ_CSS}{grid}<div style="min-width:0">{cards.text}</div><div style="min-width:0">{code}</div></div>'))
    if source is not None and not whole_source:
        items.append(mo.accordion({"Whole source with the mapped lines marked": mo.lazy(lambda: mo.Html(_code_html(source, mapping, whole=True)))}))
    source_note = f"Source of the mapping: `{mapping.path.relative_to(run.root)}`" if mapping.path else ""
    provenance = content_dir(run) / "provenance.json"
    if provenance.is_file():
        try:
            info = json.loads(provenance.read_text())
            source_note += f", generated by {info.get('generatedBy', 'an unknown producer')} ({info.get('model', 'model not recorded')}, {info.get('date', 'date not recorded')})"
        except ValueError:
            pass
    items.append(mo.md(f"<small>{source_note}.</small>" if source_note else ""))
    return mo.vstack(items)


def comparison_rows(run: Run, version_ids) -> tuple[list[str], list[dict]]:
    """Rows of the comparison: one per ``term`` across the versions (first version's order first).

    Each row: ``term``, ``category`` and per version id one of ``None`` (the version has no
    mapping), ``""`` (the term is absent in that version) or the equation. Returns the version ids
    resolved and the rows.
    """
    ids = [run.resolve(v) or v for v in version_ids]
    mappings = {}
    for vid in ids:
        try:
            mappings[vid] = load_mapping(run, vid)
        except MappingError:
            mappings[vid] = None
    order: list[str] = []
    info: dict[str, dict] = {}
    for vid in ids:
        for entry in (mappings[vid].entries if mappings[vid] else []):
            if entry.term not in info:
                order.append(entry.term)
                info[entry.term] = {"term": entry.term, "category": entry.category}
            info[entry.term].setdefault(vid, entry.equation)
    rows = []
    for term in order:
        row = info[term]
        for vid in ids:
            if mappings[vid] is None:
                row[vid] = None
            else:
                row.setdefault(vid, "")
        rows.append(row)
    return ids, rows
