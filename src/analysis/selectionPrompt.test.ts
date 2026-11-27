/**
 * The SELECTION prompt (call 1 of 3) and the parse of its reply.
 *
 * Two things are being guarded. The PROMPT must carry the whole tree and must not turn the choice
 * into a ranking exercise — this search has no scalar objective, and a prompt that hands over a
 * number and asks for the best node reintroduces one through the back door. The PARSE must be
 * tolerant of format drift (a strict parse turns a usable answer into a lost iteration) while
 * refusing an id that was never offered (which would put a dangling parent in the lineage).
 */
import { describe, expect, it } from "vitest";
import type { TreeNode } from "./method.js";
import { buildSelectionPrompt, buildSelectionRepairPrompt, countSelectionSections, parseSelection, type SelectionPromptContext } from "./selectionPrompt.js";

const node = (over: Partial<TreeNode> & { id: string }): TreeNode => ({
  parents: [], tags: [], ...over,
} as TreeNode);

const ctx = (over: Partial<SelectionPromptContext> = {}): SelectionPromptContext => ({
  datasetId: "pattern",
  description: "two coupled reacting species on a periodic grid",
  journal: "- [iteration 1 selection, parent pattern-s001] s001 froze; s002 added diffusion and moves but drifts",
  tree: [
    node({ id: "pattern-s001", valRmse: 0.5, failureMode: "frozen" }),
    node({ id: "pattern-s002", parents: ["pattern-s001"], valRmse: 0.2, dyn: 0.3 }),
  ],
  deadEnds: ["pure advection cannot produce the pattern"],
  discovered: ["the two channels are strongly anti-correlated"],
  metricBests: [{ metric: "valRmse", simulationId: "pattern-s002", value: 0.2 }],
  analyses: [{ id: "pattern-a001", findings: "under-diffusive", failureMode: "frozen" }],
  language: "python",
  iteration: 3,
  ...over,
});

describe("buildSelectionPrompt", () => {
  it("carries the whole tree, with lineage and facets, so the choice is over everything", () => {
    const p = buildSelectionPrompt(ctx());
    expect(p).toContain("pattern-s001");
    expect(p).toContain("pattern-s002");
    expect(p).toContain("← pattern-s001");   // the edge, not just the pair of ids
    expect(p).toContain("frozen");
    expect(p).toContain("valRMSE");
  });

  it("carries the description and the development log — the state it is asked to update", () => {
    const p = buildSelectionPrompt(ctx());
    expect(p).toContain("two coupled reacting species");
    expect(p).toContain("s002 added diffusion");
  });

  it("says the metrics are NOT an objective, in the same block that shows them", () => {
    // The no-in-search-objective rule. Surfacing numbers is protocol; surfacing them as a target is
    // not, and the disclaimer has to travel with the numbers or it does not travel at all.
    const p = buildSelectionPrompt(ctx());
    const block = p.slice(p.indexOf("## Measurements"));
    expect(block).toMatch(/NOT a score to maximise/);
    expect(block).toMatch(/no scalar objective/);
  });

  it("asks for judgement, naming the traps a rank-ordering would fall into", () => {
    const p = buildSelectionPrompt(ctx());
    expect(p).toMatch(/not on rank/i);
    expect(p).toMatch(/Going BACK is allowed/);
  });

  it("names ONLY the selectable ids, excluding a cheat-flagged node", () => {
    const p = buildSelectionPrompt(ctx({
      tree: [node({ id: "d-s001" }), node({ id: "d-s002", isCheat: true })],
    }));
    expect(p).toContain("Selectable ids: d-s001.");
    expect(p).not.toContain("Selectable ids: d-s001, d-s002");
    expect(p).toContain("d-s002");                    // still SHOWN, for context
    expect(p).toContain("NOT SELECTABLE");
  });

  it("a dataset with no description gets no inference instruction", () => {
    const p = buildSelectionPrompt(ctx({ description: null }));
    expect(p).not.toMatch(/WITHOUT its name/);
  });

  it("does not assume Python — it states the run's language", () => {
    const p = buildSelectionPrompt(ctx({ language: "julia", fieldNames: ["u", "v"] }));
    expect(p).toContain("Language: julia");
  });

  it("with an EMPTY tree it asks for the write-up only, and for `none` as the parent", () => {
    const p = buildSelectionPrompt(ctx({ tree: [] }));
    expect(p).toContain("Write `none`");
    expect(p).not.toMatch(/Selectable ids:/);
  });

  it("labels the trivial baselines as non-simulating rather than as scores to beat", () => {
    const p = buildSelectionPrompt(ctx({
      referenceControls: { persistence: { valRmse: 0.11 }, homogenizer: { valRmse: 0.4 } },
    }));
    expect(p).toMatch(/do NOT simulate anything/);
    expect(p).toContain("0.1100");
  });
});

describe("parseSelection", () => {
  const OFFERED = ["d-s001", "d-s002", "d-s0012"];

  it("reads all three sections from the requested format", () => {
    const out = parseSelection([
      "### DESCRIPTION",
      "A diffusion-dominated scalar field.",
      "",
      "### SELECTION",
      "s001 froze. s002 moves.",
      "",
      "### PARENT",
      "d-s002 — it is the only one that moves.",
    ].join("\n"), OFFERED);
    expect(out.description).toBe("A diffusion-dominated scalar field.");
    expect(out.selection).toBe("s001 froze. s002 moves.");
    expect(out.parentId).toBe("d-s002");
  });

  it("tolerates heading drift — `## PARENT`, `PARENT:`, bare `PARENT`", () => {
    for (const heading of ["## PARENT", "PARENT:", "PARENT", "#### parent"]) {
      const out = parseSelection(`${heading}\nd-s001\n`, OFFERED);
      expect(out.parentId).toBe("d-s001");
    }
  });

  it("returns nulls for sections that are absent, instead of failing the whole reply", () => {
    // A reply that gets the selection entry right and the parent wrong should still keep the entry.
    const out = parseSelection("### SELECTION\nkept\n", OFFERED);
    expect(out.selection).toBe("kept");
    expect(out.description).toBeNull();
    expect(out.parentId).toBeNull();
  });

  it("REFUSES an id that was not offered", () => {
    const out = parseSelection("### PARENT\nd-s999\n", OFFERED);
    expect(out.parentId).toBeNull();
  });

  it("matches the LONGEST offered id, so a prefix cannot steal the choice", () => {
    // `d-s001` is a prefix of `d-s0012`; naive containment picks the wrong node.
    const out = parseSelection("### PARENT\nd-s0012 is the best base.\n", OFFERED);
    expect(out.parentId).toBe("d-s0012");
  });

  it("does not match an id embedded in a longer token", () => {
    const out = parseSelection("### PARENT\nxx-d-s001-yy\n", OFFERED);
    expect(out.parentId).toBeNull();
  });

  it("does not open a section on the WORD appearing in prose", () => {
    // "…choosing a PARENT is hard" must not start the parent section mid-sentence.
    const out = parseSelection(
      "### SELECTION\nPicking a PARENT is the hard part of this problem.\n", OFFERED,
    );
    expect(out.selection).toContain("Picking a PARENT is the hard part");
    expect(out.parentId).toBeNull();
  });

  it("stops each section at the NEXT section, not at the end of the reply", () => {
    const out = parseSelection([
      "### DESCRIPTION", "just this", "### SELECTION", "and this", "### PARENT", "d-s001",
    ].join("\n"), OFFERED);
    expect(out.description).toBe("just this");
    expect(out.selection).toBe("and this");
  });

  it("returns nulls on an empty or junk reply rather than inventing content", () => {
    expect(parseSelection("", OFFERED)).toEqual({ parentId: null, description: null, selection: null });
    expect(parseSelection("I could not decide.", OFFERED))
      .toEqual({ parentId: null, description: null, selection: null });
  });
});

describe("the selection turn advertises reasoning and tool use", () => {
  // The prompt must expose the autosim tools and must not make it sound like the agent cannot
  // reason or use tool calling before responding.
  it("says outright that this is a turn, and that tool calls come BEFORE the answer", () => {
    const p = buildSelectionPrompt(ctx());
    expect(p).toMatch(/use your tools before you answer/i);
    expect(p).toMatch(/This is a turn, not a single-shot reply/);
    expect(p).toMatch(/only then write the three sections/);
  });

  it("names the READ commands individually, not as one vague pointer", () => {
    const p = buildSelectionPrompt(ctx());
    for (const cmd of [
      "autosim simulation show",
      "autosim simulation ls",
      "autosim analysis ls",
      "autosim calibration ls",
      "autosim kb query",
    ]) {
      expect(p, cmd).toContain(cmd);
    }
  });

  it("says WHY reading the source beats reading the summary", () => {
    // The specific failure it guards: a node's one-line summary and its actual source can disagree
    // about the mechanism, and only one of them is the thing being built on.
    expect(buildSelectionPrompt(ctx())).toMatch(/summary can say .*while its source says/s);
  });
  // ── the delivery contract ──────────────────────────────────────────────────────────────────────

  it("names the REPLY FILE as the delivery channel, at the top of the task and again at the end", () => {
    // The prompt is read by an agent that will make twenty tool calls before it answers. An
    // instruction stated once, in the middle, is an instruction it has scrolled past.
    const p = buildSelectionPrompt(ctx());
    expect(p).toContain("`reply.md`");
    expect(p).toMatch(/Write your answer into a file called `reply\.md`/);
    // and it says what happens if the file is not written — the consequence, not just the request
    expect(p).toMatch(/discarded whole/);
    // the closing restatement, after the parent-choice guidance
    expect(p.lastIndexOf("`reply.md`")).toBeGreaterThan(p.indexOf("### PARENT"));
  });

  it("counts the sections a reply actually opens", () => {
    expect(countSelectionSections("### DESCRIPTION\nx\n### SELECTION\ny\n### PARENT\nz")).toBe(3);
    expect(countSelectionSections("SELECTION:\nonly one")).toBe(1);
    // prose that merely mentions the words is not a section — the same anchoring parseSelection uses
    expect(countSelectionSections("I will write a DESCRIPTION and SELECTION for you")).toBe(0);
    expect(countSelectionSections("")).toBe(0);
  });

  it("the repair prompt carries the whole task, because the wrapper starts a fresh session", () => {
    const original = buildSelectionPrompt(ctx());
    const repair = buildSelectionRepairPrompt(original, "no sections");
    expect(repair).toContain(original);
    expect(repair).toMatch(/second and LAST attempt/);
    expect(repair).toMatch(/no sections/);
    // it asks for the file FIRST — the fix for a turn that explores until its budget is gone
    expect(repair).toMatch(/Write `reply\.md` FIRST/);
  });
});
