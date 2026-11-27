import { describe, expect, it } from "vitest";

import { CandidateArtifactChoice } from "./candidateArtifactProtocol.js";

const hash = "a".repeat(64);

describe("candidate artifact choice", () => {
  it.each(["inline", "author"] as const)("accepts %s without a base", (kind) => {
    expect(CandidateArtifactChoice.parse({
      schema: "autosim.candidate-choice/v1",
      kind,
    }).kind).toBe(kind);
  });

  it.each(["configure", "fork"] as const)("requires an immutable base for %s", (kind) => {
    expect(CandidateArtifactChoice.parse({
      schema: "autosim.candidate-choice/v1",
      kind,
      baseCapabilityHash: hash,
    }).baseCapabilityHash).toBe(hash);
    expect(() => CandidateArtifactChoice.parse({
      schema: "autosim.candidate-choice/v1",
      kind,
    })).toThrow(/requires baseCapabilityHash/);
  });

  it("rejects ambiguous bases on inline and author choices", () => {
    expect(() => CandidateArtifactChoice.parse({
      schema: "autosim.candidate-choice/v1",
      kind: "inline",
      baseCapabilityHash: hash,
    })).toThrow(/must not declare/);
  });

  describe("uses (the importable mode)", () => {
    const other = "b".repeat(64);

    it.each(["inline", "author", "configure", "fork"] as const)(
      "is orthogonal to %s",
      (kind) => {
        const needsBase = kind === "configure" || kind === "fork";
        expect(CandidateArtifactChoice.parse({
          schema: "autosim.candidate-choice/v1",
          kind,
          ...(needsBase ? { baseCapabilityHash: hash } : {}),
          uses: [other],
        }).uses).toEqual([other]);
      },
    );

    it("is absent, not empty, when the candidate declares nothing", () => {
      expect(CandidateArtifactChoice.parse({
        schema: "autosim.candidate-choice/v1",
        kind: "inline",
      }).uses).toBeUndefined();
    });

    it("fails closed on duplicates, malformed hashes and over-cap lists", () => {
      expect(() => CandidateArtifactChoice.parse({
        schema: "autosim.candidate-choice/v1", kind: "inline", uses: [hash, hash],
      })).toThrow(/duplicate used capability/);
      expect(() => CandidateArtifactChoice.parse({
        schema: "autosim.candidate-choice/v1", kind: "inline", uses: ["nope"],
      })).toThrow();
      expect(() => CandidateArtifactChoice.parse({
        schema: "autosim.candidate-choice/v1",
        kind: "inline",
        uses: Array.from({ length: 9 }, (_, i) => String(i).repeat(64)),
      })).toThrow();
    });
  });
});
