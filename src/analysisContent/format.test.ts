import { describe, expect, it } from "vitest";

import {
  checkMapping, checkPlainSummary, checkStoredMapping, extractJsonObject, lineCount, mappingLengthProblems, numberedSource,
  sentenceCount, sha256Text, textWords, wordCount,
} from "./format.js";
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

  it("rejects long, wide and prose equations, and counts them with the numbers from other lines", () => {
    const source = "def rollout(w, s, dt, n):\n    k = 0.25\n    for i in range(n):\n        w = w * k\n    return w\n";
    const v = { versionId: "d-v1", language: "python", source };
    const long = { term: "long", category: "other", equation: `x = ${"a + ".repeat(150)}b`, description: "Long.", lines: [[1, 1]] };
    const wide = { term: "wide", category: "other", equation: "w^{n+1} = k w^n", description: "Wide.", lines: [[1, 1], [2, 2], [3, 3], [4, 4], [5, 5]] };
    const prose = { term: "prose", category: "other", equation: String.raw`w = \text{the state times the decay factor} \cdot k`, description: "Prose.", lines: [[4, 4]] };
    const constant = { term: "constant", category: "other", equation: "w^{n+1} = 0.3\\, w^n", description: "Elsewhere.", lines: [[4, 4]] };
    const local = { term: "local", category: "other", equation: String.raw`k = 0.25 \;\text{(fixed)}`, description: "Here.", lines: [[2, 2]] };
    const reply = { overview: "Decays the state.", entries: [long, wide, prose, constant, local] };

    const checked = checkMapping(reply, v);
    expect(checked.measures).toEqual({
      entries: 5, maxEquationChars: long.equation.length, longEquations: 1, manyRanges: 1, proseEquations: 1, numbersOutsideLines: 1,
    });
    expect(checked.mapping).toBeNull();
    expect(checked.problems).toEqual([
      `entry 1 (long): the equation has ${long.equation.length} characters; write at most 300, split the block into two entries, and leave out guards, fallbacks and constants from other lines`,
      "entry 2 (wide): the entry maps 5 line ranges; map at most 3, each inside one function, or split the entry",
      String.raw`entry 3 (prose): the \text{...} groups of the equation hold 6 words; use \text only for a word or two and put the explanation in the description`,
    ]);
    // A number from another line is counted, never rejected.
    const kept = checkMapping({ overview: "Decays the state.", entries: [local, constant] }, v);
    expect(kept.problems).toEqual([]);
    expect(kept.measures).toMatchObject({ entries: 2, numbersOutsideLines: 1 });
    expect(mappingLengthProblems([local, constant])).toEqual([]);
    expect(textWords(String.raw`u = \begin{cases} a & \text{if } x > 0 \\ b & \text{otherwise} \end{cases}`)).toBe(2);
    expect(checkMapping(null, v).measures).toBeUndefined();
  });

  it("allows at most 14 entries", () => {
    const entries = Array.from({ length: 15 }, (_, i) => ({ ...entry, term: `term ${i + 1}` }));
    expect(checkMapping({ overview: "Many.", entries: entries.slice(0, 14) }, version).problems).toEqual([]);
    expect(checkMapping({ overview: "Many.", entries }, version).problems).toEqual(["the mapping has 15 entries; at most 14 are allowed"]);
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
    objectiveKey: "valRmse",
    versions: [{ id: "d-v1", label: "V1", metrics: { valRmse: 0.9, trainRmse: 0.95 } }, { id: "d-v2", label: "V2", metrics: { valRmse: 0.4 } }],
    rejected: [{ simulationId: "d-v3", label: "V3" }],
  } as unknown as RunFacts;
  const good = [
    "The best version so far is V2, which fits the decay factor of the state on the training split.",
    "",
    "- V1: **fixed decay factor** applied to the state at every step.",
    "- V2 (from V1): **fitted decay factor** set from the training split; it improved on its parent.",
    "- V3 (from V1): **explicit growth term**, rejected because its rollout was not finite.",
  ].join("\n");
  const list = (n: number) => Array.from({ length: n }, (_, i) => `- V${(i % 2) + 1}: **change ${i + 1}** of the program.`).join("\n");

  it("accepts an opening of one or two sentences and one list line per version change", () => {
    expect(checkDiscoveries(good, facts, ["d-v2"])).toEqual([]);
    // Physical parameter values are allowed, an abbreviation does not end the opening sentence, and
    // version ids may be bold beside the mechanism.
    const values = "The best version is **V2**, e.g. a decay with a fitted factor near 0.85 per step. It keeps the grid of V1.\n\n- **V2** (from V1): **fitted decay** with a rate of 0.85 instead of 1.\n";
    expect(checkDiscoveries(values, facts, ["d-v2"])).toEqual([]);
    expect(checkDiscoveries(`The best version is V2, a decay.\n\n${list(10)}`, facts, ["d-v2"])).toEqual([]);
  });

  it("refuses a heading, a table, a long opening, a long list, text after the list and a missing list", () => {
    expect(checkDiscoveries(`### What the run found\n\n${good}`, facts, ["d-v2"])).toEqual(["the text holds a heading; write no heading"]);
    expect(checkDiscoveries(`${good}\n| a | b |`, facts, ["d-v2"])).toEqual(expect.arrayContaining(["the text holds a table; write sentences and a list only"]));
    expect(checkDiscoveries(`The best version is V2. It fits a factor. It keeps the grid.\n\n${list(2)}`, facts, ["d-v2"]))
      .toEqual(["the opening has 3 sentences before the list; write one or two"]);
    expect(checkDiscoveries(`The best version is V2, a decay.\n\n${list(11)}`, facts, ["d-v2"]))
      .toEqual(["the list has 11 lines; write at most 10, one line covering consecutive steps where needed"]);
    expect(checkDiscoveries(`${good}\n\nTried without improvement: V3.`, facts, ["d-v2"])).toEqual(["the text goes on after the list; end the text with the list"]);
    expect(checkDiscoveries("The best version is V2, which fits the decay factor of the state on the training split of the run.", facts, ["d-v2"]))
      .toEqual(["the text has no list; after the opening, write one line per version change, each starting with `- `"]);
    expect(checkDiscoveries(list(3), facts, ["d-v2"])[0]).toMatch(/^the text does not open with sentences/);
  });

  it("refuses two changes on one line, a line without a bold mechanism, score changes and score values", () => {
    expect(checkDiscoveries(good.replace("- V3 (from V1)", "- V2 (from V1): **fit**; V3 (from V1)"), facts, ["d-v2"]))
      .toEqual(["list line 3 joins two version changes with a semicolon; write one change per line"]);
    expect(checkDiscoveries(good.replace("**fixed decay factor**", "fixed decay factor"), facts, ["d-v2"]))
      .toEqual(["list line 1 has no mechanism in bold; put the added or changed mechanism in **bold**"]);
    expect(checkDiscoveries(good.replace("**fixed decay factor**", "**V1**"), facts, ["d-v2"]))
      .toEqual(["list line 1 has no mechanism in bold; put the added or changed mechanism in **bold**"]);
    for (const change of ["0.0721 -> 0.0709", "0.9 → 0.4", "0.9 to 0.4", "7.5e-6 => 6e-6"]) {
      expect(checkDiscoveries(good.replace("; it improved on its parent", `, ${change}`), facts, ["d-v2"]))
        .toEqual([`the text holds a score change (${change}); write no score values and no score arrows`]);
    }
    for (const value of ["valRmse 0.4", "RMSE of 0.4", "0.4 RMSE", "trainRmse = 0.45", "a score of 0.4"]) {
      expect(checkDiscoveries(good.replace("; it improved on its parent", ` (${value})`), facts, ["d-v2"]))
        .toEqual([`the text gives a score value (${value.replace(/^a /, "")}); write no score values`]);
    }
    // Version ranges and step counts are not score changes.
    expect(checkDiscoveries(good.replace("- V3 (from V1)", "- V2 to V3 (from V1) over 2 to 4 steps"), facts, ["d-v2"])).toEqual([]);
  });

  it("refuses an unknown version, a missing best version, code and a long text", () => {
    const problems = checkDiscoveries(`The best is V9.\n\n- V9: **x**\n\`\`\`\ncode\n\`\`\`\n${"- V1: **word** " + "word ".repeat(300)}`, facts, ["d-v2"]);
    expect(problems).toEqual(expect.arrayContaining([
      "the text holds a code block; write sentences and a list only",
      "the text does not name the best version V2",
      "the text names versions that the run does not have: V9",
    ]));
    expect(problems.some((p) => p.includes("write at most 200"))).toBe(true);
    expect(wordCount("### Heading\n\n- **V1** moved 0.1 to 0.2")).toBe(6);
  });

  it("accepts V<n> alone for a label with the dataset, and refuses the earlier s<nnn> names", () => {
    const multi = { objectiveKey: "valRmse", versions: [{ id: "rot-v1", label: "rot V1", metrics: {} }, { id: "rot-v2", label: "rot V2", metrics: {} }], rejected: [] } as unknown as RunFacts;
    expect(checkDiscoveries("The best version is V2, a damped copy of the frame.\n\n- rot V1: **frame copy**.\n- V2 (from rot V1): **damping** of the copy.", multi, ["rot-v2"])).toEqual([]);
    expect(checkDiscoveries("The best version is V2, a damped copy of the frame.\n\n- rot V1: **frame copy**; rot V2 (from rot V1): **damping** of the copy.", multi, ["rot-v2"]))
      .toEqual(["list line 1 joins two version changes with a semicolon; write one change per line"]);
    expect(checkDiscoveries(good.replace("The best version so far is V2", "The best version so far is s002").replaceAll("V2", "s002"), facts, ["d-v2"])).toEqual([
      "the text does not name the best version V2",
      "the text names versions as s002; write them as in the table (V1, V2, ...)",
    ]);
    // Versions of a run made before the `v` form are named V<n> as well.
    const earlier = { objectiveKey: "valRmse", versions: [{ id: "d-s001", label: "V1", metrics: {} }, { id: "d-s002", label: "V2", metrics: {} }], rejected: [{ simulationId: "d-s003", label: "V3" }] } as unknown as RunFacts;
    expect(checkDiscoveries(good, earlier, ["d-s002"])).toEqual([]);
  });
});

describe("sentence count", () => {
  it("ends a sentence at a mark before a capital letter or at the end of the text", () => {
    expect(sentenceCount("")).toBe(0);
    expect(sentenceCount("One sentence without a final mark")).toBe(1);
    expect(sentenceCount("First one. Second one!")).toBe(2);
    expect(sentenceCount("Does it hold? Yes, it holds. Then a third")).toBe(3);
    expect(sentenceCount("It says \"done.\" Then it stops.")).toBe(2);
    expect(sentenceCount("A rate (in units.) Next one.")).toBe(2);
    expect(sentenceCount("It keeps the **decay**. **Damping** follows.")).toBe(2);
  });

  it("does not end a sentence after an abbreviation, an initial, or before a lower-case word", () => {
    expect(sentenceCount("It damps the waves, e.g. Rayleigh damping, and keeps the mean. It stops.")).toBe(2);
    // `et al.` before a capital letter stays inside the sentence: a missed end counts fewer sentences.
    expect(sentenceCount("It uses i.e. Fourier modes, as in Smith et al. Their model holds.")).toBe(1);
    expect(sentenceCount("It fits approx. Two terms, etc. The rest stays, etc. and so on.")).toBe(2);
    expect(sentenceCount("The model of J. Smith holds. It ends.")).toBe(2);
    expect(sentenceCount("It grows... then decays. It ends.")).toBe(2);
    expect(sentenceCount("It holds values etc.")).toBe(1);
  });
});

describe("plain summary checks", () => {
  const good = "The search looks for a short program that predicts how a fading pattern on a grid changes from one moment "
    + "to the next. The best program learns the amount of shrinking from the recorded past and follows the recordings closely.";

  it("accepts one or two plain sentences", () => {
    expect(checkPlainSummary(good)).toEqual([]);
    expect(checkPlainSummary(`\n${good}\n`)).toEqual([]);
    expect(checkPlainSummary("The search looks for a short program that predicts how a fading pattern on a grid changes, e.g. how fast it fades.")).toEqual([]);
  });

  it("refuses a third sentence, numbers, version names, mathematics, Markdown, lists, a second paragraph, a short and a long text", () => {
    expect(checkPlainSummary(`${good} It also fades.`)).toEqual(["the plain summary has 3 sentences; write at most 2"]);
    expect(checkPlainSummary(`${good.slice(0, -1)}, as V2 does.`)).toEqual(["the plain summary holds digits; write no numbers and no version names"]);
    expect(checkPlainSummary(`${good.slice(0, -1)}, with $k_d$ = **gain**.`)[0]).toMatch(/^the plain summary holds the characters \$ _ = \*; write no mathematics/);
    expect(checkPlainSummary(`${good}\n\n${good}`)).toEqual([
      "the plain summary has more than one paragraph; write one or two sentences in one paragraph",
      "the plain summary has 4 sentences; write at most 2",
      "the plain summary has 80 words; write at most 50",
    ]);
    expect(checkPlainSummary(`- ${good}`)).toEqual(["the plain summary holds a heading, a list or a table; write one or two plain sentences"]);
    expect(checkPlainSummary("The search looks for a program.")).toEqual(["the plain summary has 6 words; write 20 to 50"]);
    expect(checkPlainSummary(`${good.slice(0, -1)} ${"and keeps the shape of the pattern ".repeat(5)}too.`)).toEqual(["the plain summary has 76 words; write at most 50"]);
    expect(checkPlainSummary("  ")).toEqual(["the plain summary is empty"]);
  });
});
