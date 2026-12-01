"""Read-only access to an AutoSim knowledge base (``kb.sqlite``).

A knowledge base is opened so that nothing is ever written next to it:

* without a write-ahead log, it is opened with ``mode=ro&immutable=1``, which creates no
  ``-shm`` or ``-wal`` file;
* with a non-empty write-ahead log (a live or uncheckpointed database), the database and its log
  are copied to a private cache directory and the copy is opened read-only.

Every connection also refuses writes, ``ATTACH`` and pragmas that change state, so free-form SQL
typed by a reader or an agent cannot modify the run or read other files.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd

# Authorizer action codes from sqlite3.h that a read-only query needs.
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}
_ALLOWED_PRAGMAS = {
    "table_info",
    "table_xinfo",
    "table_list",
    "index_list",
    "index_info",
    "foreign_key_list",
}


def _authorizer(action, arg1, arg2, db_name, trigger):  # noqa: ARG001 - sqlite3 signature
    if action in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() in _ALLOWED_PRAGMAS:
        # These pragmas only read the schema; their argument is a table or index name.
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _cache_dir() -> Path:
    """Where copies of databases with a write-ahead log go (``AUTOSIM_VIZ_CACHE`` overrides)."""
    path = Path(os.environ.get("AUTOSIM_VIZ_CACHE") or Path(tempfile.gettempdir()) / "autosim-ui-kb-cache")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def connect_readonly(path: str | Path) -> sqlite3.Connection:
    """Open ``path`` for reading only, without creating files beside it."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size > 0:
        stamp = f"{path}:{path.stat().st_mtime_ns}:{wal.stat().st_mtime_ns}:{wal.stat().st_size}"
        copy_dir = _cache_dir() / hashlib.sha256(stamp.encode()).hexdigest()[:16]
        copy = copy_dir / path.name
        if not copy.exists():
            copy_dir.mkdir(mode=0o700, exist_ok=True)
            shutil.copy2(wal, copy_dir / wal.name)
            shutil.copy2(path, copy)
        uri = f"file:{copy}?mode=ro"
    else:
        uri = f"file:{path}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.execute("PRAGMA query_only = 1")
    conn.set_authorizer(_authorizer)
    return conn


class KnowledgeBase:
    """A read-only knowledge base with small helpers for the tables the interface reads."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.conn = connect_readonly(self.path)
        self.tables = {
            name: [row[1] for row in self.conn.execute(f"PRAGMA table_info('{name}')")]
            for (name,) in self.conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
        }

    def has(self, table: str, *columns: str) -> bool:
        return table in self.tables and all(c in self.tables[table] for c in columns)

    def rows(self, sql: str, params: tuple = ()) -> list[dict]:
        cursor = self.conn.execute(sql, params)
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, row)) for row in cursor.fetchall()]

    def query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        """Run a read-only query and return a dataframe. Writes raise ``sqlite3.DatabaseError``."""
        cursor = self.conn.execute(sql, params)
        names = [d[0] for d in cursor.description] if cursor.description else []
        return pd.DataFrame(cursor.fetchall(), columns=names)

    def counts(self) -> dict[str, int]:
        return {name: self.conn.execute(f"SELECT count(*) FROM '{name}'").fetchone()[0] for name in self.tables}

    def close(self) -> None:
        self.conn.close()
