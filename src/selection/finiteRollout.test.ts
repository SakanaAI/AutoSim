import { describe, expect, it } from "vitest";
import { hasFiniteRollout, preferFiniteRollouts } from "./finiteRollout.js";

describe("finite rollout of a stored version", () => {
  it("reads fewer finite validation cases than cases as non-finite", () => {
    expect(hasFiniteRollout({ valRmse: 7.23, valNScoredIc: 0, valNTotalIc: 8 })).toBe(false);
    expect(hasFiniteRollout({ valRmse: 9.75, valNScoredIc: 5, valNTotalIc: 8 })).toBe(false);
    expect(hasFiniteRollout({ valRmse: 10.1, valNScoredIc: 8, valNTotalIc: 8 })).toBe(true);
  });

  it("reads a record without both counts as finite (older KBs)", () => {
    expect(hasFiniteRollout({ valRmse: 0.5 })).toBe(true);
    expect(hasFiniteRollout({ valRmse: 0.5, valNTotalIc: 8 })).toBe(true);
    expect(hasFiniteRollout({})).toBe(true);
    expect(hasFiniteRollout(undefined)).toBe(true);
    expect(hasFiniteRollout(null)).toBe(true);
  });

  it("keeps the finite versions, and all versions when none is finite", () => {
    const cut = { id: "cut", metrics: { valRmse: 7.2, valNScoredIc: 0, valNTotalIc: 8 } };
    const kept = { id: "kept", metrics: { valRmse: 10.1, valNScoredIc: 8, valNTotalIc: 8 } };
    const old = { id: "old", metrics: { valRmse: 11 } };
    expect(preferFiniteRollouts([cut, kept, old])).toEqual({ versions: [kept, old], allNonFinite: false });
    expect(preferFiniteRollouts([cut])).toEqual({ versions: [cut], allNonFinite: true });
    expect(preferFiniteRollouts([])).toEqual({ versions: [], allNonFinite: false });
  });
});
