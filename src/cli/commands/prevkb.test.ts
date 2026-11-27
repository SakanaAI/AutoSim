import { describe, it, expect, vi } from "vitest";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { KB } from "../../kb/store.js";
import { runCommand } from "./run.js";

describe("--previous-kb", () => {
  it("copies a prior run's KB and continues the probe from it", async () => {
    const dir = mkdtempSync(join(tmpdir(), "prevkb-"));
    const prev = join(dir, "prev.sqlite");
    const next = join(dir, "next.sqlite");

    // A "completed" prior run: a probe dataset with one simulation already.
    const p = new KB(prev);
    p.addDataset({ id: "cylinder", role: "probe" });
    p.addSimulation({ id: "cylinder-s001", datasetId: "cylinder", mcTier: "mc1_finite", metrics: { valRmse: 0.01 } });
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
    // the copied simulation survives, and one new probe simulation was added on top
    expect(cyl.map((m) => m.id)).toContain("cylinder-s001");
    expect(cyl.length).toBe(2);
  });
});
