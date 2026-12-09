import { describe, expect, it } from "vitest";

import {
  compareVersionIds, nextVersionNumber, parseVersionId, versionId, versionLabel, versionLabelNumbers, versionNumber,
} from "./versionIds.js";

describe("version ids", () => {
  it("writes <dataset>-v<n> without zero padding", () => {
    expect(versionId("plankton_patches", 3)).toBe("plankton_patches-v3");
    expect(versionId("plankton_patches", 12)).toBe("plankton_patches-v12");
    expect(() => versionId("rotation", 0)).toThrow();
  });

  it("parses the stored form and the earlier -s<nnn> form to the same number", () => {
    expect(parseVersionId("rotation-v3")).toEqual({ datasetId: "rotation", number: 3, legacy: false });
    expect(parseVersionId("rotation-s003")).toEqual({ datasetId: "rotation", number: 3, legacy: true });
    expect(parseVersionId("grid-s1-v12")).toEqual({ datasetId: "grid-s1", number: 12, legacy: false });
    for (const other of ["rotation-a001", "rotation-c002", "rotation-o-0123abcd", "rotation", "rotation-v0"]) {
      expect(parseVersionId(other)).toBeNull();
    }
  });

  it("names a version V<n> in text for people", () => {
    expect(versionLabel("rotation-v7")).toBe("V7");
    expect(versionLabel("rotation-s007")).toBe("V7");
    expect(versionLabel("rotation-v7", { datasetPrefix: true })).toBe("rotation V7");
    expect(versionLabel("rotation-a001")).toBe("rotation-a001");
    expect(versionLabelNumbers("**V3** improves on **V12**; v4 and XV5 are not names")).toEqual([3, 12]);
  });

  it("orders the versions of a dataset by number and other ids as a plain sort", () => {
    const ids = ["rotation-v10", "rotation-v2", "rotation-s001", "rotation-v9", "rotation-a001"];
    expect([...ids].sort(compareVersionIds)).toEqual(["rotation-a001", "rotation-s001", "rotation-v2", "rotation-v9", "rotation-v10"]);
    expect(compareVersionIds("b-v1", "a-v2")).toBeGreaterThan(0);
  });

  it("numbers a new version after the highest existing one, including earlier-form ids", () => {
    expect(nextVersionNumber([])).toBe(1);
    expect(nextVersionNumber(["rotation-v1", "rotation-v2"])).toBe(3);
    // A run continued from a knowledge base with s001 to s005 writes v6 next.
    expect(nextVersionNumber(["rotation-s001", "rotation-s002", "rotation-s003", "rotation-s004", "rotation-s005"])).toBe(6);
    // A gap in the numbers never leads to a number already taken.
    expect(nextVersionNumber(["rotation-s001", "rotation-s003"])).toBe(4);
    expect(versionNumber(versionId("rotation", nextVersionNumber(["rotation-v9"])))).toBe(10);
  });
});
