import { describe, it, expect, vi } from "vitest";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import { KB } from "../../kb/store.js";
import { BundleReuseError } from "../../loop/bundle.js";
import { previousKbEmptyMessage, runCommand } from "./run.js";

describe("--previous-kb", () => {
  it("copies a prior run's KB and continues the probe from it", async () => {
    const dir = mkdtempSync(join(tmpdir(), "prevkb-"));
    const prev = join(dir, "prev.sqlite");
    const next = join(dir, "next.sqlite");

    // A "completed" prior run made before the `v` form of version ids: two versions stored as
    // `<dataset>-s<nnn>`, with a gap in their numbers.
    const p = new KB(prev);
    p.addDataset({ id: "cylinder", role: "probe" });
    p.addSimulation({ id: "cylinder-s001", datasetId: "cylinder", mcTier: "mc1_finite", metrics: { valRmse: 0.01 } });
    p.addSimulation({ id: "cylinder-s003", datasetId: "cylinder", mcTier: "mc1_finite", metrics: { valRmse: 0.02 } });
    p.close();

    const log = vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    try {
      await runCommand({
        kb: next,
        datasets: "cylinder",
        agent: "agent-a",
        previousKb: prev, // a path (contains "/") → used directly
        iterations: 1,
        eval: "stub",
        analysis: "stub",
      });
    } finally {
      log.mockRestore();
    }

    const kb = new KB(next);
    const cyl = kb.listSimulations({ datasetId: "cylinder" });
    kb.close();
    // The copied versions survive, and the new version is numbered after the highest earlier one.
    expect(cyl.map((m) => m.id).sort()).toEqual(["cylinder-s001", "cylinder-s003", "cylinder-v4"]);
  });
});

describe("a start that fails before run.json", () => {
  const quietRun = async (o: Parameters<typeof runCommand>[0]): Promise<void> => {
    const out = vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    const err = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    try { await runCommand(o); } finally { out.mockRestore(); err.mockRestore(); }
  };
  const priorRun = (dir: string): string => {
    const prev = join(dir, "prev", "kb.sqlite");
    mkdirSync(dirname(prev), { recursive: true });
    const p = new KB(prev);
    p.addDataset({ id: "cylinder", role: "probe" });
    p.addSimulation({ id: "cylinder-v1", datasetId: "cylinder", mcTier: "mc1_finite", metrics: { valRmse: 0.01 } });
    p.close();
    return prev;
  };

  it("leaves nothing behind after a refused --previous-kb, and the same directory then takes a plain run", async () => {
    const dir = mkdtempSync(join(tmpdir(), "failed-start-"));
    const prev = priorRun(dir);
    // A new run directory: the refused continuation removes the copied KB and the directory it created.
    const fresh = join(dir, "runs", "fresh", "kb.sqlite");
    await expect(quietRun({ kb: fresh, datasets: "other", agent: "agent-a", previousKb: prev, iterations: 1, eval: "stub", analysis: "stub" }))
      .rejects.toThrow(previousKbEmptyMessage(prev, ["other"]));
    expect(existsSync(dirname(fresh))).toBe(false);
    // An existing empty directory stays, empty.
    const existing = join(dir, "runs", "existing");
    mkdirSync(existing, { recursive: true });
    await expect(quietRun({ kb: join(existing, "kb.sqlite"), datasets: "other", agent: "agent-a", previousKb: prev, iterations: 1, eval: "stub", analysis: "stub" }))
      .rejects.toThrow(/holds no simulation for other/);
    expect(readdirSync(existing)).toEqual([]);
    // A plain run there holds only its own version: no version of the refused continuation.
    await quietRun({ kb: join(existing, "kb.sqlite"), datasets: "other", agent: "agent-a", iterations: 1, eval: "stub", analysis: "stub" });
    const kb = new KB(join(existing, "kb.sqlite"));
    const ids = kb.listSimulations().map((s) => s.id);
    kb.close();
    expect(ids).toEqual(["other-v1"]);
  });

  it("refuses a run directory whose KB has no run.json, without changing it", async () => {
    const dir = mkdtempSync(join(tmpdir(), "failed-start-"));
    const prev = priorRun(dir);
    const leftover = join(dir, "runs", "leftover");
    mkdirSync(leftover, { recursive: true });
    copyFileSync(prev, join(leftover, "kb.sqlite"));
    await expect(quietRun({ kb: join(leftover, "kb.sqlite"), datasets: "cylinder", agent: "agent-a", iterations: 1, eval: "stub", analysis: "stub" }))
      .rejects.toBeInstanceOf(BundleReuseError);
    expect(readdirSync(leftover)).toEqual(["kb.sqlite"]);
  });
});
