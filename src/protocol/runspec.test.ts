import { describe, expect, it } from "vitest";
import { RunSpec } from "./runspec.js";
import { DEFAULT_SIMULATION_LANG } from "./simulationLang.js";

const base = () => ({ id: "r", datasets: [{ id: "wake_sim" }], agent: "codex" });

// The per-dataset iteration budget. One number, spent on EACH dataset — there is no prior/probe
// split left to give two counts to.
describe("RunSpec.iterations", () => {
  it("defaults to 0 and accepts a plain count", () => {
    expect(RunSpec.parse(base()).iterations).toBe(0);
    expect(RunSpec.parse({ ...base(), iterations: 30 }).iterations).toBe(30);
  });

  it("rejects an object rather than silently reading 0", () => {
    expect(() => RunSpec.parse({ ...base(), iterations: { prior: 5, probe: 30 } })).toThrow();
  });
});

describe("RunSpec datasets and agent", () => {
  it("takes datasets as {id} entries and one agent", () => {
    expect(RunSpec.parse(base()).datasets).toEqual([{ id: "wake_sim" }]);
    expect(RunSpec.parse(base()).agent).toBe("codex");
  });

  it("rejects a dataset given as a bare string and a missing agent", () => {
    expect(() => RunSpec.parse({ ...base(), datasets: ["wake_sim"] })).toThrow();
    expect(() => RunSpec.parse({ id: "r", datasets: [] })).toThrow();
  });
});

// The run defaults: a spec that names no language writes Python candidates.
describe("RunSpec run defaults", () => {
  const empty = () => ({ id: "r", agent: "codex" });

  it("resolves an empty spec to python", () => {
    const spec = RunSpec.parse(empty());
    expect(spec.modelLang).toBe("python");
    expect(spec.modelLang).toBe(DEFAULT_SIMULATION_LANG);
  });

  it("keeps an explicit julia language", () => {
    const spec = RunSpec.parse({ ...empty(), modelLang: "julia" });
    expect(spec.modelLang).toBe("julia");
  });
});
