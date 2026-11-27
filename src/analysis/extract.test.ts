import { describe, it, expect } from "vitest";
import {
  extractFit,
  extractRollout,
  parseDeclaredOperator,
  parseParentDeclarations,
} from "./extract.js";

describe("parseParentDeclarations (lineage recovery)", () => {
  it("recovers the structured '# PARENT: <id>' form", () => {
    expect(parseParentDeclarations("# PARENT: wake_sim-s007\n# OPERATOR: tune\ndef rollout(): ...").ids).toEqual([
      "wake_sim-s007",
    ]);
  });
  it("parses declarations throughout the leading comment block but not prose below it", () => {
    const source = [
      "# child-specific note",
      "# PARENT: ds-s001",
      "def rollout(): ...",
      "# PARENT: ds-s002",
    ].join("\n");
    expect(parseParentDeclarations(source).ids).toEqual(["ds-s001"]);
  });
  it("returns [] when nothing is declared (a v0 root)", () => {
    expect(parseParentDeclarations("import numpy as np\ndef rollout(): ...").ids).toEqual([]);
  });
  it("preserves multiplicity and malformed raw lines from the leading comment block", () => {
    const source = [
      "# PARENT: ds-s001",
      "# Parent: ds-s002",
      "# PARENT: ds-s003",
      "def rollout(): ...",
    ].join("\n");
    expect(parseParentDeclarations(source)).toEqual({
      ids: ["ds-s001", "ds-s003"],
      malformed: ["# Parent: ds-s002"],
    });
  });
});

describe("parseDeclaredOperator", () => {
  it("recovers a structured operator enum, case-insensitively", () => {
    expect(parseDeclaredOperator("# OPERATOR: add_component")).toBe("add_component");
    expect(parseDeclaredOperator("# operator : TUNE")).toBe("tune");
    // remove_component round-trips (the agent can declare it and it is recovered)
    expect(parseDeclaredOperator("# OPERATOR: remove_component")).toBe("remove_component");
  });
  it("returns null when absent or not one of the enum values", () => {
    expect(parseDeclaredOperator("# OPERATOR: frobnicate")).toBeNull();
    expect(parseDeclaredOperator("def rollout(): ...")).toBeNull();
  });
});

describe("extractRollout — Julia", () => {
  it("pulls a ```julia block defining `function rollout` when language=julia", () => {
    const text = "Here:\n```julia\nfunction rollout(w, s, dt, n)\n    return w\nend\n```\nDone.";
    expect(extractRollout(text, "julia")).toBe("function rollout(w, s, dt, n)\n    return w\nend");
  });
  it("is language-separated: a julia block is not mistaken for python and vice versa", () => {
    const jl = "```julia\nfunction rollout(w,s,dt,n)\n return w\nend\n```";
    const py = "```python\ndef rollout(w,s,dt,n):\n return w\n```";
    expect(extractRollout(jl, "python")).toBeNull(); // no `def rollout` in the julia block
    expect(extractRollout(py, "julia")).toBeNull();  // no `function rollout` in the python block
    expect(extractRollout(py)).toContain("def rollout"); // default python still works
  });

  // A Julia run whose agent tagged its block ```python. A fence table that accepts only
  // ```julia/```jl/``` on a julia run finds no match and falls through to
  // `if (text.includes(def)) return text.trim()`, returning the agent's WHOLE output, fence
  // markers included. That string would be written to run_code.jl and `jl.include`d, where Julia reads
  // ``` as a backtick Cmd literal:
  //   LoadError: parsing command `python …`: special characters "#{}()[]<>|&*?~;" must be quoted
  // The discriminator is the DEFINITION TOKEN, not the fence tag — so select on the token and
  // treat the tag as advisory.
  it("extracts a julia rollout from a wrongly ```python-tagged block", () => {
    const text = [
      "Here is the simulation.",
      "",
      "```python",
      "# PARENT: wake_sim-s007",
      "using WaterLily",
      "function rollout(w, s, dt, n)",
      "    return w",
      "end",
      "```",
      "",
      "That should shed at the right rate.",
    ].join("\n");
    expect(extractRollout(text, "julia")).toBe(
      "# PARENT: wake_sim-s007\nusing WaterLily\nfunction rollout(w, s, dt, n)\n    return w\nend",
    );
  });

  it("never returns a string containing a fence marker, even via the whole-text fallback", () => {
    // An UNTERMINATED fence: no closing ```, so no fence regex can match at all and the whole-text
    // fallback is the only path. It must still not write ``` into run_code.jl.
    const unterminated = "```python\nfunction rollout(w, s, dt, n)\n    return w\nend";
    const jl = extractRollout(unterminated, "julia");
    expect(jl).not.toBeNull();
    expect(jl).not.toContain("```");
    expect(jl).toContain("function rollout");

    // Same on the python path with a stray ```julia tag — symmetric in code, and the reason the
    // defect is a latent one on python rather than an absent one.
    const py = extractRollout("```julia\ndef rollout(d, s, dt, n):\n    return d\n```", "python");
    expect(py).toBe("def rollout(d, s, dt, n):\n    return d");
    expect(py).not.toContain("```");
  });
});

describe("extractRollout", () => {
  it("pulls a fenced python block defining rollout", () => {
    const text = "Here it is:\n```python\nimport numpy as np\ndef rollout(d, s, dt):\n    return d\n```\nDone.";
    expect(extractRollout(text)).toBe("import numpy as np\ndef rollout(d, s, dt):\n    return d");
  });

  it("ignores fenced blocks that lack the definition, takes the right one", () => {
    const text = "```\nprint('hi')\n```\n```python\ndef rollout(d,s,dt):\n    return d\n```";
    expect(extractRollout(text)).toContain("def rollout");
  });

  it("falls back to raw text that already looks like the source", () => {
    expect(extractRollout("def rollout(d,s,dt):\n    return d")).toContain("def rollout");
  });

  it("returns null when no definition is present", () => {
    expect(extractRollout("sorry, no idea")).toBeNull();
  });

  it("accepts a capitalized / alternate language tag", () => {
    const text = "```Python\ndef rollout(d,s,dt):\n    return d\n```";
    expect(extractRollout(text)).toBe("def rollout(d,s,dt):\n    return d");
  });

  it("accepts a bare (untagged) fence", () => {
    const text = "result:\n```\ndef rollout(d,s,dt):\n    return d\n```";
    expect(extractRollout(text)).toContain("def rollout");
  });
});

describe("extractFit", () => {
  const SRC = [
    "import numpy as np",
    "_P = {}",
    "def fit(train):",
    "    _P['k'] = 1.0",
    "    return 'k calibrated'",
    "",
    "def rollout(data, scalars, dt, n_steps):",
    "    return np.repeat(data[-1:], n_steps, axis=0) * _P['k']",
  ].join("\n");

  it("harvests the def fit block, stopping at the next top-level def", () => {
    const fit = extractFit(SRC);
    expect(fit).toBe("def fit(train):\n    _P['k'] = 1.0\n    return 'k calibrated'");
    expect(fit).not.toContain("def rollout");
  });

  it("returns null when the simulation defines no fit()", () => {
    expect(extractFit("def rollout(d,s,dt,n):\n    return d")).toBeNull();
  });

  // Julia candidates write `function fit(train) … end`. Both of this harvester's assumptions were
  // Python-only — the `def` spelling AND the indentation-delimited body — so every Julia fit that
  // did run would still have been dropped on the floor rather than recorded as a calibration.
  // The fixtures below deliberately carry the two things an indentation reader gets wrong: a NESTED
  // `for … end`, and `end` used as an INDEX (`x[end, …]`), which is not a block terminator.
  const JL = [
    "using Statistics",
    "const _P = Dict{String,Float64}()",
    "",
    "function fit(train)",
    "    for s in train",
    "        _P[\"k\"] = mean(s[\"data_out\"])",
    "        _P[\"last\"] = s[\"data_in\"][end, 1, 1, 1]",
    "    end",
    "    return \"k calibrated\"",
    "end",
    "",
    "function rollout(data, scalars, dt, n_steps)",
    "    return repeat(data[end:end, :, :, :], n_steps)",
    "end",
  ].join("\n");

  it("harvests an end-delimited julia fit block, balancing nested blocks and `end` indices", () => {
    const fit = extractFit(JL);
    expect(fit).toBe([
      "function fit(train)",
      "    for s in train",
      "        _P[\"k\"] = mean(s[\"data_out\"])",
      "        _P[\"last\"] = s[\"data_in\"][end, 1, 1, 1]",
      "    end",
      "    return \"k calibrated\"",
      "end",
    ].join("\n"));
    expect(fit).not.toContain("rollout");
  });

  it("harvests the julia short-form `fit(train) = …` assignment body", () => {
    const src = [
      "const _P = Dict{String,Float64}()",
      "fit(train) = begin",
      "    _P[\"k\"] = 1.0",
      "    \"k calibrated\"",
      "end",
      "function rollout(d, s, dt, n)",
      "    return d",
      "end",
    ].join("\n");
    const fit = extractFit(src);
    expect(fit).toBe("fit(train) = begin\n    _P[\"k\"] = 1.0\n    \"k calibrated\"\nend");
    expect(fit).not.toContain("rollout");
  });

  it("returns null for a julia simulation that only CALLS fit", () => {
    expect(extractFit("function rollout(d, s, dt, n)\n    p = bestfit(d)\n    return d\nend")).toBeNull();
  });
});
