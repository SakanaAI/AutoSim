import { describe, it, expect } from "vitest";
import { KB } from "../../kb/store.js";
import { seedInto } from "./seed.js";
import { SeedFile } from "../../protocol/seed.js";

const seed = SeedFile.parse({
  comparisonCode: "",
  datasets: [{
    id: "ds", accessCode: "ac", description: "desc", tags: ["t"], fieldNames: ["f0"],
    staticFieldNames: ["coefficient"],
    references: [{ runCode: "def generate():\n    return 1", notes: "adapt me", source: "repo@abc" }],
  }],
});

describe("seedInto", () => {
  it("seeds the reference SOURCE, the description and the static field names", () => {
    const kb = new KB(":memory:");
    seedInto(kb, seed);
    const d = kb.getDataset("ds")!;
    kb.close();
    expect(d.references).toHaveLength(1);
    expect(d.references[0]!.code).toContain("def generate");
    expect(d.references[0]!.source).toBe("repo@abc");
    expect(d.description).toBe("desc");
    expect(d.staticFieldNames).toEqual(["coefficient"]);
  });

  it("refuses a dataset without a description when asked to", () => {
    const bare = SeedFile.parse({ comparisonCode: "", datasets: [{ id: "bare", accessCode: "ac" }] });
    const kb = new KB(":memory:");
    expect(() => seedInto(kb, bare, { requireDescription: true })).toThrow(/has no description/);
    kb.close();
  });
});

describe("seedInto carries the dataset's interface contract", () => {
  const withContract = SeedFile.parse({
    comparisonCode: "",
    datasets: [{ id: "ds", accessCode: "ac", description: "desc", promptContract: "## Axis contract\naxis 0 is H" }],
  });

  it("keeps it and round-trips it through the KB file", () => {
    const kb = new KB(":memory:");
    seedInto(kb, withContract);
    expect(kb.getDataset("ds")!.promptContract).toBe("## Axis contract\naxis 0 is H");
    kb.close();
  });

  it("is null for a dataset without one", () => {
    const kb = new KB(":memory:");
    seedInto(kb, seed);
    expect(kb.getDataset("ds")!.promptContract).toBeNull();
    kb.close();
  });
});
