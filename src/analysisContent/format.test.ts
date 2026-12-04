import { describe, expect, it } from "vitest";

import { checkMapping, checkPlainSummary, checkStoredMapping, extractJsonObject, lineCount, numberedSource, sha256Text, wordCount } from "./format.js";
import { checkDiscoveries } from "./generate.js";
import { agentVisibleMetric, flattenFitParameters, lineageOrder, type RunFacts, type VersionFacts } from "./facts.js";

const SOURCE = "a = 1\nb = 2\n\nfunction rollout(x)\n  x\nend\n";
const version = { versionId: "d-v1", language: "julia", source: SOURCE };
const entry = { term: "update", category: "numerical scheme", equation: "x_{n+1} = x_n", description: "Keeps the state.", lines: [[4, 6]] };

describe("mapping checks", () => {
  it("counts lines as the notebook reader does", () => {
    expect(lineCount(SOURCE)).toBe(6);
    expect(lineCount("a\nb")).toBe(2);
    expect(lineCount("")).toBe(0);
    expect(numberedSource("x\ny\n")).toBe("1| x\n2| y");
  });

  it("accepts a valid reply and sets the fields the framework knows", () => {
    const { mapping, problems } = checkMapping({ overview: "Keeps the state.", entries: [entry] }, version);
    expect(problems).toEqual([]);
    expect(mapping).toMatchObject({ schema: "autosim.math-code-mapping/v1", versionId: "d-v1", language: "julia", sourceSha256: sha256Text(SOURCE) });
    expect(checkStoredMapping(mapping, SOURCE)).toEqual([]);
    expect(checkStoredMapping(mapping, SOURCE + "x\n")).toContain("the source differs from the one the mapping was written for");
  });

  it("names every problem of an invalid reply", () => {
    const { mapping, problems } = checkMapping({
      versionId: "V2",
      entries: [
        { ...entry, lines: [[5, 9]] },
        { ...entry, category: "decay", equation: "$x$", lines: [] },
        { term: "", equation: "", lines: [[0, 1]] },
      ],
    }, version);
    expect(mapping).toBeNull();
    expect(problems).toEqual(expect.arrayContaining([
      'versionId is "V2", expected "d-v1"',
      "entry 1 (update): lines 5 to 9 end after the last line (6)",
      "entry 2 (update): the term name is used twice",
      expect.stringContaining('entry 2 (update): category "decay" is not one of'),
      "entry 2 (update): the equation must be LaTeX without $ delimiters",
      "entry 2 (update) maps to no lines",
      "entry 3 has no term",
      "entry 3: line range [0, 1] is empty or starts before line 1",
      "the mapping has no overview",
    ]));
    expect(checkMapping(null, version).problems).toEqual(["the reply holds no JSON object"]);
  });

  it("reads the JSON object from a bare reply, a fenced block or surrounding prose", () => {
    expect(extractJsonObject('{"a": 1}')).toEqual({ a: 1 });
    expect(extractJsonObject('Here:\n```json\n{"a": 2}\n```\n')).toEqual({ a: 2 });
    expect(extractJsonObject('The mapping is {"a": 3}. Done.')).toEqual({ a: 3 });
    expect(extractJsonObject("no object")).toBeNull();
  });

  it("reads a backslash that is no JSON escape as a literal one, and keeps valid escapes", () => {
    // `\ ` and `\alpha` with one backslash are invalid JSON; `\\mathrm` and `\"` are valid.
    const reply = String.raw`{"equation": "u_{\\mathrm{last\ input}} = \alpha u", "quote": "a \"b\""}`;
    expect(() => JSON.parse(reply)).toThrow();
    expect(extractJsonObject(reply)).toEqual({ equation: String.raw`u_{\mathrm{last\ input}} = \alpha u`, quote: 'a "b"' });
    expect(extractJsonObject(String.raw`{"a": "unterminated}`)).toBeNull();
  });
});

describe("run facts", () => {
  it("keeps train and validation metrics only", () => {
    expect(["valRmse", "trainRmse", "objectiveScore"].every(agentVisibleMetric)).toBe(true);
    expect(["testRmse", "oodRmse", "testRmse@t+4", "valOodGap"].some(agentVisibleMetric)).toBe(false);
  });

  it("reads the fit record in each shape the evaluator returns", () => {
    expect(flattenFitParameters({ a: 1, b: { value: 2, units: "m", meaning: "length" }, c: "text" }))
      .toEqual({ a: { value: 1 }, b: { value: 2, unit: "m", description: "length" } });
    expect(flattenFitParameters({ model: "v0", parameters: [{ name: "r", value: 0.2, units: "1", fitted: true, bounds: [0, 1] }] }))
      .toEqual({ r: { value: 0.2, unit: "1", fitted: true, bounds: [0, 1] } });
    expect(flattenFitParameters(null)).toEqual({});
  });

  it("orders versions parent first", () => {
    const v = (id: string, parentId: string | null) => ({ id, parentId }) as VersionFacts;
    expect(lineageOrder([v("c", "b"), v("a", null), v("b", "a")]).map((x) => x.id)).toEqual(["a", "b", "c"]);
  });
});

describe("discoveries checks", () => {
  const facts = {
    versions: [{ id: "d-v1", label: "V1" }, { id: "d-v2", label: "V2" }],
    rejected: [{ simulationId: "d-v3", label: "V3" }],
  } as unknown as RunFacts;
  const words = (n: number) => Array.from({ length: n }, () => "word").join(" ");

  it("accepts a text that names the best version and only known versions", () => {
    expect(checkDiscoveries(`### What the run found\n\nThe best version is **V2**; **V3** was rejected. ${words(60)}`, facts, ["d-v2"])).toEqual([]);
  });

  it("refuses an unknown version, a missing best version, code and a long text", () => {
    const problems = checkDiscoveries(`**V9** is best.\n\`\`\`\ncode\n\`\`\`\n${words(320)}`, facts, ["d-v2"]);
    expect(problems).toEqual(expect.arrayContaining([
      "the text holds a code block; write Markdown prose and lists only",
      "the text does not name the best version V2",
      "the text names versions that the run does not have: V9",
    ]));
    expect(problems.some((p) => p.includes("write at most 250"))).toBe(true);
    expect(wordCount("### Heading\n\n- **V1** moved 0.1 to 0.2")).toBe(6);
  });
  it("accepts V<n> alone for a label with the dataset, and refuses the earlier s<nnn> names", () => {
    const multi = { versions: [{ id: "rot-v1", label: "rot V1" }, { id: "rot-v2", label: "rot V2" }], rejected: [] } as unknown as RunFacts;
    expect(checkDiscoveries(`The best version is **V2**, child of **rot V1**. ${words(60)}`, multi, ["rot-v2"])).toEqual([]);
    expect(checkDiscoveries(`The best version is **s002**. ${words(60)}`, facts, ["d-v2"])).toEqual([
      "the text does not name the best version V2",
      "the text names versions as s002; write them as in the table (V1, V2, ...)",
    ]);
    // Versions of a run made before the `v` form are named V<n> as well.
    const earlier = { versions: [{ id: "d-s001", label: "V1" }, { id: "d-s002", label: "V2" }], rejected: [] } as unknown as RunFacts;
    expect(checkDiscoveries(`The best version is **V2**. ${words(60)}`, earlier, ["d-s002"])).toEqual([]);
  });
});

describe("plain summary checks", () => {
  const good = "The search looks for a short program that predicts how a fading pattern on a grid changes from one moment "
    + "to the next. The first program shrank the pattern by a fixed amount at every step. The best program keeps the same "
    + "rule but learns the amount of shrinking from the recorded past, and it follows the recordings much more closely.";

  it("accepts one paragraph of plain sentences", () => {
    expect(checkPlainSummary(good)).toEqual([]);
    expect(checkPlainSummary(`\n${good}\n`)).toEqual([]);
  });

  it("refuses numbers, version names, mathematics, Markdown, lists, a second paragraph and a short text", () => {
    expect(checkPlainSummary(`${good} The best is V2.`)).toEqual(["the plain summary holds digits; write no numbers and no version names"]);
    expect(checkPlainSummary(`${good} It fits $k_d$ = **gain**.`)[0]).toMatch(/^the plain summary holds the characters \$ _ = \*; write no mathematics/);
    expect(checkPlainSummary(`${good}\n\n${good}`)).toEqual(["the plain summary has more than one paragraph; write one paragraph"]);
    expect(checkPlainSummary(`- ${good}`)).toEqual(["the plain summary holds a heading, a list or a table; write one paragraph of sentences"]);
    expect(checkPlainSummary("The search looks for a program.")).toEqual(["the plain summary has 6 words; write 60 to 120"]);
    expect(checkPlainSummary("  ")).toEqual(["the plain summary is empty"]);
  });
});
