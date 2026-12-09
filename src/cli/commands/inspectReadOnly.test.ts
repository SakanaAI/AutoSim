// The read commands of `inspect.ts` open the KB read-only: the file's bytes and mtime, and the set
// of files beside it, are unchanged after each one, on a closed KB and on a KB that a writer holds
// open.
import { afterEach, describe, expect, it, vi } from "vitest";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { KB } from "../../kb/store.js";
import {
  analysisLs, calibrationLs, capabilityLs, datasetLs, journalLs, kbQuery,
  kbStatus, observationLs, simulationBest, simulationLs, simulationShow,
} from "./inspect.js";


const dirs: string[] = [];
afterEach(() => {
  vi.restoreAllMocks();
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});

function fixture(): string {
  const dir = mkdtempSync(join(tmpdir(), "autosim-inspect-ro-"));
  dirs.push(dir);
  const path = join(dir, "kb.sqlite");
  const kb = new KB(path);
  kb.addDataset({ id: "d", description: "a test problem" });
  kb.addSimulation({ id: "d-s001", datasetId: "d", runCode: "def rollout(): pass", metrics: { valRmse: 0.2 } });
  kb.addSimulation({ id: "d-s002", datasetId: "d", runCode: "def rollout(): return 1", metrics: { valRmse: 0.1 } });
  kb.addLineage({ childId: "d-s002", parentId: "d-s001" });
  kb.close();
  return path;
}

/** Every read command, each printing to stdout. */
const READS: Array<[string, (kb: string) => void]> = [
  ["kb status", (kb) => kbStatus(kb)],
  ["kb query", (kb) => kbQuery(kb, "rollout", 3)],
  ["dataset ls", (kb) => datasetLs(kb)],
  ["simulation ls", (kb) => simulationLs(kb, {})],
  ["simulation show", (kb) => simulationShow(kb, "d-s002")],
  ["simulation best", (kb) => simulationBest(kb, { dataset: "d" })],
  ["analysis ls", (kb) => analysisLs(kb, {})],
  ["observation ls", (kb) => observationLs(kb, {})],
  ["calibration ls", (kb) => calibrationLs(kb, {})],
  ["kb capability ls", (kb) => capabilityLs(kb)],
  ["kb journal", (kb) => journalLs(kb, {})],
];

function snapshot(path: string) {
  return { bytes: readFileSync(path), mtime: statSync(path).mtimeMs, files: readdirSync(join(path, "..")).sort() };
}

function captureStdout(fn: () => void): string {
  let text = "";
  vi.spyOn(process.stdout, "write").mockImplementation((chunk: unknown) => {
    text += String(chunk);
    return true;
  });
  try {
    fn();
  } finally {
    vi.restoreAllMocks();
  }
  return text;
}

describe("read commands leave the KB file unchanged", () => {
  it.each(READS)("%s on a closed KB: same bytes, same mtime, no file created", (_name, read) => {
    const path = fixture();
    const before = snapshot(path);
    const text = captureStdout(() => read(path));
    expect(text.length).toBeGreaterThan(0);
    const after = snapshot(path);
    expect(after.bytes.equals(before.bytes)).toBe(true);
    expect(after.mtime).toBe(before.mtime);
    expect(after.files).toEqual(before.files);
  });

  it("reads the committed state of a KB that a writer holds open, without writing to it", () => {
    const path = fixture();
    const writer = new KB(path);
    try {
      writer.addSimulation({ id: "d-s003", datasetId: "d", runCode: "x", metrics: { valRmse: 0.05 } });
      expect(existsSync(`${path}-wal`)).toBe(true);
      const before = snapshot(path);
      const walBefore = readFileSync(`${path}-wal`);
      const text = captureStdout(() => simulationLs(path, {}));
      expect(JSON.parse(text).map((s: { id: string }) => s.id)).toContain("d-s003");
      expect(snapshot(path).bytes.equals(before.bytes)).toBe(true);
      expect(statSync(path).mtimeMs).toBe(before.mtime);
      expect(readFileSync(`${path}-wal`).equals(walBefore)).toBe(true);
    } finally {
      writer.close();
    }
  });

  it("write methods fail on the read-only handle", () => {
    const path = fixture();
    const kb = KB.openReadOnly(path);
    try {
      expect(() => kb.addDataset({ id: "e" })).toThrow();
    } finally {
      kb.close();
    }
  });
});
