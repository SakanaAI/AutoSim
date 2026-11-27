import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { parseRunViewV1 } from "./runView.js";

const fixturePath = join(process.cwd(), "fixtures", "run-view-v1-current.json");

describe("autosim.run-view/v1 contract", () => {
  it("accepts the synchronized current conformance fixture", () => {
    const fixture = JSON.parse(readFileSync(fixturePath, "utf8"));
    expect(parseRunViewV1(fixture).simulations[0]?.id).toBe("rotation-s001");
  });

  it("tolerates additive fields within v1", () => {
    const fixture = JSON.parse(readFileSync(fixturePath, "utf8"));
    fixture.futureTopLevel = { safe: true };
    fixture.datasets[0].futureDatasetField = 1;
    expect(parseRunViewV1(fixture).schema).toBe("autosim.run-view/v1");
  });

  it("rejects unknown major versions with a clear message", () => {
    const fixture = JSON.parse(readFileSync(fixturePath, "utf8"));
    fixture.schema = "autosim.run-view/v2";
    expect(() => parseRunViewV1(fixture)).toThrow(/unsupported run-view schema.*v2/);
  });
});
