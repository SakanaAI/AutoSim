"""Slim copies of large run files, made once in a separate process and cached.

Some runs record window-sized values in ``notebooks/index.json`` and ``trace.jsonl`` (hundreds of
megabytes). Parsing them in the server would raise its memory to gigabytes and keep it there, so
the server asks this module, in a child process, for a copy that holds only what the interface
reads, and caches it beside the knowledge base copies (``AUTOSIM_VIZ_CACHE``):

    python -m autosim_viz.slim index <notebooks/index.json> <out.json>
    python -m autosim_viz.slim trace <trace.jsonl> <out.jsonl>
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Fields of a trace line the interface reads; everything else is dropped at load.
_TRACE_KEYS = {"iteration", "attemptId", "ts", "datasetId", "agent", "simulationId", "declaredParents", "decision", "proposal", "selection", "summary", "language", "timingMs", "tokens"}
# Recorded values larger than this (in JSON characters) are dropped at load: window-sized parameter
# dumps of some applications would otherwise take gigabytes.
_MAX_FIELD_CHARS = 50_000
_STREAM_ABOVE_BYTES = 20_000_000


def _slim_trace_row(row: dict) -> dict:
    slim = {k: v for k, v in row.items() if k in _TRACE_KEYS}
    evaluation = row.get("eval") or {}
    kept = {k: v for k, v in evaluation.items() if isinstance(v, (int, float, bool, str)) or k in ("valPerStepRmse", "fitParameters")}
    if "fitParameters" in kept and len(json.dumps(kept["fitParameters"], default=str)) > _MAX_FIELD_CHARS:
        kept.pop("fitParameters")
    slim["eval"] = kept
    return slim


def _slim_record(record: dict) -> dict:
    protocol = record.get("protocol")
    if isinstance(protocol, dict):
        for key in list(protocol):
            if not isinstance(protocol[key], (int, float, bool, str, type(None))) and len(json.dumps(protocol[key], default=str)) > _MAX_FIELD_CHARS:
                protocol.pop(key)
    return record


def _read_index(path: Path) -> dict | None:
    """An index file with its version records slimmed; large files are parsed one record at a time."""
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if size <= _STREAM_ABOVE_BYTES:
        data = _load(path)
        if isinstance(data, dict) and isinstance(data.get("versions"), list):
            data["versions"] = [_slim_record(r) for r in data["versions"] if isinstance(r, dict)]
        return data
    decoder = json.JSONDecoder()
    with path.open() as handle:
        buffer = handle.read(4_000_000)
        marker = buffer.find('"versions"')
        if marker < 0:
            return _load(path)
        start = buffer.index("[", marker) + 1
        try:
            header = json.loads(buffer[:marker] + '"versions": []}')
        except ValueError:
            header = {}
        versions, position = [], start
        while True:
            while True:
                while position < len(buffer) and buffer[position] in " \t\r\n,":
                    position += 1
                if position < len(buffer):
                    break
                chunk = handle.read(8_000_000)
                if not chunk:
                    header["versions"] = versions
                    return header
                buffer, position = buffer[position:] + chunk, 0
            if buffer[position] == "]":
                header["versions"] = versions
                return header
            try:
                record, end = decoder.raw_decode(buffer, position)
            except ValueError:
                chunk = handle.read(8_000_000)
                if not chunk:
                    header["versions"] = versions
                    return header
                buffer, position = buffer[position:] + chunk, 0
                continue
            if isinstance(record, dict):
                versions.append(_slim_record(record))
            buffer, position = buffer[end:], 0



def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def slim_trace(src: Path, dst: Path) -> None:
    with Path(src).open() as fin, _atomic(dst) as fout:
        for line in fin:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                fout.write(json.dumps(_slim_trace_row(row)) + "\n")


def slim_index(src: Path, dst: Path) -> None:
    data = _read_index(Path(src))
    with _atomic(dst) as fout:
        json.dump(data, fout)


class _atomic:
    def __init__(self, dst: Path):
        self.dst = Path(dst)

    def __enter__(self):
        self.dst.parent.mkdir(parents=True, exist_ok=True)
        fd, self.tmp = tempfile.mkstemp(dir=self.dst.parent, suffix=".part")
        self.handle = os.fdopen(fd, "w")
        return self.handle

    def __exit__(self, kind, value, traceback):
        self.handle.close()
        if kind is None:
            os.replace(self.tmp, self.dst)
        else:
            os.unlink(self.tmp)


def _cache_dir() -> Path:
    path = Path(os.environ.get("AUTOSIM_VIZ_CACHE") or Path(tempfile.gettempdir()) / "autosim-ui-kb-cache") / "slim"
    path.mkdir(parents=True, exist_ok=True)
    return path


def slim_copy(path: Path, kind: str) -> Path:
    """The path to read for ``path``: the file itself when small, else a cached slim copy."""
    path = Path(path)
    try:
        stat = path.stat()
    except OSError:
        return path
    if stat.st_size <= _STREAM_ABOVE_BYTES:
        return path
    stamp = hashlib.sha256(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{kind}".encode()).hexdigest()[:20]
    dst = _cache_dir() / f"{stamp}-{path.name}"
    if not dst.exists():
        code = "import sys; from autosim_viz.slim import main; sys.exit(main(sys.argv[1:]))"
        subprocess.run([sys.executable, "-c", code, kind, str(path), str(dst)], check=True)
    return dst


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    kind, src, dst = argv
    (slim_index if kind == "index" else slim_trace)(Path(src), Path(dst))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
