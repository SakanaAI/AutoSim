// Fail fast on a dataset name that is not registered.
//
// Without the check an unregistered name does NOT raise: `ensureDataset` in the loop invents a
// placeholder whose access code is a COMMENT, every iteration produces nothing evaluable, and the
// process exits 0, so a run that spent its entire agent budget ends up labelled successful.
//
// Both polarities are asserted in every case that matters: the unknown name must be refused AND the
// known name must still start. A refusal test alone would pass just as well if the check refused
// everything.

import { describe, it, expect } from "vitest";
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, readdirSync, existsSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { runCommand, assertDeclaredDatasetsSeeded } from "./run.js";
import { KB } from "../../kb/store.js";
import { RunSpec } from "../../protocol/runspec.js";

/** A seed file of the shape `py/seed_kb.py` emits, carrying two registered datasets. */
function writeSeed(dir: string, ids: string[]): string {
  const path = join(dir, "seed.json");
  writeFileSync(path, JSON.stringify({
    comparisonCode: "def compare():\n    return 0.0\n",
    datasets: ids.map((id) => ({
      id,
      accessCode: `def load_${id}():\n    return None\n`,
      description: `${id} description`,
      tags: [],
      fieldNames: ["u"],
      references: [],
    })),
  }));
  return path;
}

const spec = (over: Partial<RunSpec>): RunSpec => RunSpec.parse({
  id: "t", datasets: [], agent: "a",
  iterations: 0,
  ...over,
});

describe("assertDeclaredDatasetsSeeded — the unit", () => {
  const withKb = <T>(ids: string[], fn: (kb: KB) => T): T => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-seeded-unit-"));
    const kb = new KB(join(dir, "kb.sqlite"));
    try {
      for (const id of ids) kb.addDataset({ id });
      return fn(kb);
    } finally {
      kb.close();
      rmSync(dir, { recursive: true, force: true });
    }
  };

  it("passes when every declared dataset is in the KB", () => {
    withKb(["known_ds", "rotation"], (kb) => {
      expect(() => assertDeclaredDatasetsSeeded(
        kb, spec({ datasets: [{ id: "rotation" }, { id: "known_ds" }] }), ["known_ds", "rotation"],
      )).not.toThrow();
    });
  });

  it("refuses an unknown dataset, naming it and the ids that do exist", () => {
    withKb(["known_ds"], (kb) => {
      expect(() => assertDeclaredDatasetsSeeded(
        kb, spec({ datasets: [{ id: "discover" }] }), ["known_ds"],
      )).toThrow(/unknown dataset: 'discover'.*known_ds/s);
    });
  });

  it("refuses an unknown dataset anywhere in the list, not only the last", () => {
    withKb(["known_ds"], (kb) => {
      expect(() => assertDeclaredDatasetsSeeded(
        kb, spec({ datasets: [{ id: "known_ds" }, { id: "typo_dataset" }] }), ["known_ds"],
      )).toThrow(/'typo_dataset'/);
    });
  });

  it("says WHY, so the message is actionable", () => {
    withKb([], (kb) => {
      expect(() => assertDeclaredDatasetsSeeded(kb, spec({ datasets: [{ id: "nope" }] }), []))
        .toThrow(/exit 0 after spending its whole agent budget/s);
    });
  });

  it("accepts a dataset carried in from a previous KB but absent from the seed", () => {
    // `--previous-kb` legitimately runs a dataset the current registry no longer emits.
    // The predicate is KB presence, NOT seed membership, exactly so this case keeps working.
    withKb(["retired_dataset"], (kb) => {
      expect(() => assertDeclaredDatasetsSeeded(
        kb, spec({ datasets: [{ id: "retired_dataset" }] }), ["known_ds"],
      )).not.toThrow();
    });
  });
});

describe.skipIf(process.platform === "win32")("runCommand — both polarities, end to end", () => {
  it("refuses the unknown name BEFORE any iteration, and starts on the known one", async () => {
    const root = mkdtempSync(join(tmpdir(), "autosim-seeded-e2e-"));
    try {
      const seed = writeSeed(root, ["known_ds"]);

      // NEGATIVE polarity: an unregistered name is refused, and nothing is spent. The bundle is
      // never written; without the check the run would produce a full run.json, a trace, and an
      // exit code of 0.
      const badDir = join(root, "bad");
      mkdirSync(badDir);
      await expect(runCommand({
        kb: join(badDir, "kb.sqlite"), datasets: "discover", agent: "a",
        iterations: 30,
        eval: "stub", analysis: "stub", quiet: true, seed,
      })).rejects.toThrow(/unknown dataset: 'discover'/);
      // Nothing was written: the refusal precedes the KB and the bundle, so the same directory
      // takes the corrected command.
      expect(readdirSync(badDir)).toEqual([]);
      await runCommand({
        kb: join(badDir, "kb.sqlite"), datasets: "known_ds", agent: "a", iterations: 1,
        eval: "stub", analysis: "stub", quiet: true, seed,
      });
      expect(existsSync(join(badDir, "run.json"))).toBe(true);

      // POSITIVE polarity: the registered name on the SAME seed runs to completion and writes the
      // bundle. Without this half, a check that refused everything would pass the test above.
      const goodDir = join(root, "good");
      mkdirSync(goodDir);
      await runCommand({
        kb: join(goodDir, "kb.sqlite"), datasets: "known_ds", agent: "a",
        iterations: 1,
        eval: "stub", analysis: "stub", quiet: true, seed,
      });
      const runJson = JSON.parse(readFileSync(join(goodDir, "run.json"), "utf8"));
      expect(runJson.datasets).toEqual([expect.objectContaining({ id: "known_ds", seeded: true })]);
      expect(readFileSync(join(goodDir, "trace.jsonl"), "utf8").trim().split("\n")).toHaveLength(1);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("leaves a run with NO seed file alone — the placeholder path is a legitimate dev flow", async () => {
    // Unit tests, hermetic smokes and KBs warm-started another way pass no `--seed` and rely on the
    // loop's placeholder. A run on a registered dataset passes a seed, so scoping the refusal to
    // the seeded path costs no production coverage.
    const root = mkdtempSync(join(tmpdir(), "autosim-seeded-noseed-"));
    try {
      await runCommand({
        kb: join(root, "kb.sqlite"), datasets: "never_registered_anywhere", agent: "a",
        iterations: 1,
        eval: "stub", analysis: "stub", quiet: true,
      });
      expect(existsSync(join(root, "trace.jsonl"))).toBe(true);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});
