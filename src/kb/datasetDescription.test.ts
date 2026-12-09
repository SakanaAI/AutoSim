/**
 * The description overwrite of the selection call. The framework stays the single KB writer; an
 * empty write is a no-op, never an erasure, and an unknown dataset is refused.
 */
import { describe, expect, it } from "vitest";
import { KB } from "./store.js";

const withKb = <T>(fn: (kb: KB) => T): T => {
  const kb = new KB(":memory:");
  try {
    kb.addDataset({ id: "d" });
    return fn(kb);
  } finally {
    kb.close();
  }
};

describe("setDatasetDescription — the selection call's overwrite", () => {
  it("REPLACES the description rather than appending to it", () => {
    withKb((kb) => {
      kb.setDatasetDescription("d", "seeded statement");
      kb.setDatasetDescription("d", "a 2D reaction-diffusion system with two species");
      const d = kb.getDataset("d")!;
      expect(d.description).toBe("a 2D reaction-diffusion system with two species");
      expect(d.description).not.toContain("seeded statement");
    });
  });

  it("an empty write leaves the existing description alone", () => {
    withKb((kb) => {
      kb.setDatasetDescription("d", "kept");
      kb.setDatasetDescription("d", "   ");
      expect(kb.getDataset("d")!.description).toBe("kept");
    });
  });

  it("refuses an unknown dataset loudly rather than writing nothing", () => {
    withKb((kb) => expect(() => kb.setDatasetDescription("nope", "x")).toThrow(/unknown dataset/));
  });
});
