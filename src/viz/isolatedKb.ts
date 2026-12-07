// A read-only view of a run's KB through a temporary copy of `kb.sqlite` and its `-wal` and `-shm`
// files: committed WAL content is visible, and the run directory (a running run, or a pulled bundle)
// is never changed.

import { copyFileSync, existsSync, mkdtempSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { KB } from "../kb/store.js";

/** Run `fn` on a copy of the KB at `sourcePath`. The copy is taken again (up to three times) when a
 *  file changed while it was copied; the copy is removed afterwards. */
export function withIsolatedKb<T>(sourcePath: string, fn: (kb: KB) => T): T {
  const tempDir = mkdtempSync(join(tmpdir(), "autosim-kb-copy-"));
  const tempPath = join(tempDir, "kb.sqlite");
  try {
    const suffixes = ["", "-wal", "-shm"] as const;
    const state = () => suffixes.flatMap((suffix) => {
      const path = `${sourcePath}${suffix}`;
      if (!existsSync(path)) return [];
      const info = statSync(path, { bigint: true });
      return [[suffix, info.size.toString(), info.mtimeNs.toString()]];
    });
    let copied = false;
    for (let attempt = 0; attempt < 3 && !copied; attempt += 1) {
      const before = state();
      try {
        for (const suffix of suffixes) {
          rmSync(`${tempPath}${suffix}`, { force: true });
          if (before.some(([present]) => present === suffix)) copyFileSync(`${sourcePath}${suffix}`, `${tempPath}${suffix}`);
        }
      } catch {
        continue;
      }
      copied = JSON.stringify(state()) === JSON.stringify(before);
    }
    if (!copied) {
      throw new Error(`kb.sqlite changed during each of three copies: ${sourcePath}; try again, or read a copy of the finished run`);
    }
    const kb = new KB(tempPath);
    try {
      return fn(kb);
    } finally {
      kb.close();
    }
  } finally {
    rmSync(tempDir, { recursive: true, force: true });
  }
}
