import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { KB } from "../kb/store.js";
import { withIsolatedKb } from "./isolatedKb.js";

const hash = (path: string) => createHash("sha256").update(readFileSync(path)).digest("hex");
const sqliteState = (dir: string) => Object.fromEntries(
  readdirSync(dir)
    .filter((name) => name === "kb.sqlite" || name === "kb.sqlite-wal" || name === "kb.sqlite-shm")
    .sort()
    .map((name) => [name, hash(join(dir, name))]),
);

describe("withIsolatedKb", () => {
  it("does not change the source files or create WAL and SHM files beside them", () => {
    const dir = mkdtempSync(join(tmpdir(), "isolated-kb-"));
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "ds" });
    kb.close();
    const before = sqliteState(dir);
    const names = readdirSync(dir).sort();
    expect(withIsolatedKb(join(dir, "kb.sqlite"), (copy) => copy.listDatasets().map((d) => d.id))).toEqual(["ds"]);
    expect(sqliteState(dir)).toEqual(before);
    expect(readdirSync(dir).sort()).toEqual(names);
  });

  it("reads committed WAL content of a KB that is still open", () => {
    const dir = mkdtempSync(join(tmpdir(), "isolated-kb-wal-"));
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "wal-dataset" });
    kb.addSimulation({ id: "wal-sim", datasetId: "wal-dataset", runCode: "x" });
    expect(existsSync(join(dir, "kb.sqlite-wal"))).toBe(true);
    const before = sqliteState(dir);
    expect(withIsolatedKb(join(dir, "kb.sqlite"), (copy) => copy.listSimulations().map((s) => s.id))).toContain("wal-sim");
    expect(sqliteState(dir)).toEqual(before);
    kb.close();
  });
});
