// `--simulation-lang` must be REFUSED for a language the data plane cannot run: an unknown id would
// otherwise render the Python prompt and reach an eval child under another language's label.

import { describe, expect, it } from "vitest";
import { RunSpec } from "./runspec.js";
import { SUPPORTED_SIMULATION_LANGS, isSupportedSimulationLang } from "./simulationLang.js";

const base = () => ({ id: "r", datasets: [{ id: "wake_sim" }], agent: "codex" });

describe("simulation language admission", () => {
  it("accepts every language the data plane actually runs", () => {
    for (const lang of SUPPORTED_SIMULATION_LANGS) {
      expect(RunSpec.parse({ ...base(), modelLang: lang }).modelLang).toBe(lang);
    }
    // ...and the default is one of them (an unset flag must not need the refusal to be lenient).
    expect(isSupportedSimulationLang(RunSpec.parse(base()).modelLang)).toBe(true);
  });

  it("REFUSES an unknown language rather than defaulting it to python", () => {
    for (const lang of ["jax", "rust", "Julia", "python3", ""]) {
      expect(() => RunSpec.parse({ ...base(), modelLang: lang })).toThrow();
    }
  });
});
