import { describe, expect, it } from "vitest";
import { REFIT_FULL_MAX, refitVersions } from "./refitSelection.js";

describe("refit tables in the selection prompt", () => {
  const sims = Array.from({ length: 40 }, (_, i) => ({
    id: `d-s${String(i + 1).padStart(3, "0")}`,
    parents: i === 0 ? [] : [`d-s${String(i).padStart(3, "0")}`],
    metrics: { valRmse: i === 4 ? 0.01 : i === 9 ? 0.02 : 1 + i },
  }));

  it("shows the parent, the best and the most recent in full, at most four", () => {
    const { full, others } = refitVersions(sims, "d-s020");
    expect(full.map((s) => s.id)).toEqual(["d-s005", "d-s010", "d-s020", "d-s040"]);
    expect(full.length).toBeLessThanOrEqual(REFIT_FULL_MAX);
    expect(others.length).toBe(36);
  });

  it("takes the newest version's parent when none is given, and fills with recent versions", () => {
    const { full } = refitVersions(sims.slice(0, 3));
    expect(full.map((s) => s.id)).toEqual(["d-s001", "d-s002", "d-s003"]);
  });
});
