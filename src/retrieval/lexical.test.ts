import { describe, it, expect } from "vitest";
import { query, tokenize } from "./lexical.js";

describe("lexical retrieval", () => {
  it("tokenizes, lowercasing and dropping stopwords/short tokens", () => {
    expect(tokenize("The Helmholtz wave equation")).toEqual(["helmholtz", "wave", "equation"]);
  });

  it("ranks by query-token coverage", () => {
    const items = [
      { id: "a", text: "reaction diffusion gray scott" },
      { id: "b", text: "helmholtz wave equation acoustic" },
      { id: "c", text: "wave propagation in a medium" },
    ];
    const hits = query("helmholtz wave", items);
    expect(hits[0]?.id).toBe("b"); // covers both query tokens
    expect(hits.map((h) => h.id)).toContain("c"); // covers one
    expect(hits.map((h) => h.id)).not.toContain("a"); // covers none
  });

  it("returns empty for an all-stopword query", () => {
    expect(query("the of and", [{ id: "a", text: "wave" }])).toEqual([]);
  });

  it("respects k", () => {
    const items = Array.from({ length: 5 }, (_, i) => ({ id: `m${i}`, text: "wave" }));
    expect(query("wave", items, 2)).toHaveLength(2);
  });
});
