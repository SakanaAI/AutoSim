// Opening a KB file without changing it: no journal-mode change, no schema creation or migration,
// and no `-wal` or `-shm` file created beside a closed KB.
//
// A KB written by `KB` is in WAL mode. SQLite reads such a file read-only only through the `-shm`
// index, and creates `-wal` and `-shm` when they are absent. When no `-wal` file exists no writer has
// the database open, and every committed page is in the main file, so the file is opened with
// `immutable=1`, which reads it without any side file. When a `-wal` file exists (a run that holds
// the KB open, or one that stopped without a checkpoint), the file is opened with the read-only flag
// only, which reads the committed state including the WAL and writes nothing to the main file.
// A writer that opens the KB after an immutable open is not seen by that reader.

import { existsSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import type { DatabaseSync as SqliteDb } from "node:sqlite";

const { DatabaseSync } = createRequire(import.meta.url)("node:sqlite") as typeof import("node:sqlite");

export function openReadOnlyDatabase(path: string): SqliteDb {
  if (!existsSync(path)) throw new Error(`no knowledge base at ${path}`);
  if (!existsSync(`${path}-wal`)) {
    try {
      const url = pathToFileURL(resolve(path));
      url.searchParams.set("immutable", "1");
      const db = new DatabaseSync(url.href, { readOnly: true });
      db.prepare("SELECT count(*) FROM sqlite_master").get();
      return db;
    } catch {
      // A SQLite build without URI filenames: the read-only flag alone.
    }
  }
  const db = new DatabaseSync(path, { readOnly: true });
  db.exec("PRAGMA busy_timeout = 5000;");
  return db;
}

/** Copy the KB at `src` to `dest` through SQLite (`VACUUM INTO` on a read-only connection), so that
 *  records still in the source's `-wal` file are included. A run that stopped without a checkpoint
 *  (cancelled, killed, or still running) keeps its records there, and a byte copy of `kb.sqlite`
 *  alone then holds an empty or partial KB. The source file is not written: the connection is
 *  read-only, and a KB that another process holds open is copied as one consistent snapshot of its
 *  committed state. An existing `dest` (and its `-wal` and `-shm`) is replaced. */
export function copyKbFile(src: string, dest: string): void {
  if (resolve(src) === resolve(dest)) throw new Error(`copy of a knowledge base onto itself: ${dest}`);
  for (const f of [dest, `${dest}-wal`, `${dest}-shm`]) rmSync(f, { force: true });
  const db = openReadOnlyDatabase(src);
  try {
    db.exec(`VACUUM INTO '${resolve(dest).replace(/'/g, "''")}'`);
  } finally {
    db.close();
  }
}
