/**
 * The EVALUATION prompt (call 3 of 3) and the cleanup of its reply.
 *
 * The prompt's shape is CONDITIONAL on the gate verdict, and the two branches ask for genuinely
 * different documents with different homes. The tests below assert that the branches differ in the
 * ways that matter (target, length, what is asked for) rather than merely differing, and that the
 * character cap is real — an uncapped "summary" defeats the point of having one.
 */
import { describe, expect, it } from "vitest";
import {
  SUMMARY_MAX_CHARS, buildSummaryPrompt, buildSummaryRepairPrompt, cleanSummary,
  replyIsProgramNotProse, type SummaryPromptContext,
} from "./summaryPrompt.js";

const ctx = (over: Partial<SummaryPromptContext> = {}): SummaryPromptContext => ({
  datasetId: "pattern",
  simulationId: "pattern-s003",
  admitted: true,
  tier: "finite_in_band",
  runCode: "def rollout(w, s, dt, n):\n    return w\n",
  language: "python",
  parentId: "pattern-s002",
  intent: "added a laplacian term",
  diagnostics: "amplitude collapses after step 40",
  metrics: [{ label: "val RMSE", value: 0.031 }, { label: "stability", value: null }],
  ...over,
});

describe("buildSummaryPrompt — admitted", () => {
  it("asks for the physics in LaTeX and the rest in prose, under a hard character cap", () => {
    const p = buildSummaryPrompt(ctx());
    expect(p).toContain(String(SUMMARY_MAX_CHARS));
    expect(p).toMatch(/LaTeX/);
    expect(p).toContain("$\\partial_t u");            // a worked example, not just the instruction
    expect(p).toMatch(/high level/i);
    expect(p).toMatch(/no LaTeX for the parts that are just code/);
  });

  it("carries the candidate's source, its parent, its intent and its numbers", () => {
    const p = buildSummaryPrompt(ctx());
    expect(p).toContain("def rollout");
    expect(p).toContain("pattern-s002");
    expect(p).toContain("added a laplacian term");
    expect(p).toContain("0.03100");
  });

  it("renders a null metric as an em dash rather than dropping the row", () => {
    // A missing number and an absent measurement read identically once the row is gone.
    const p = buildSummaryPrompt(ctx());
    expect(p).toContain("stability: —");
  });

  it("fences the source with the RUN's language, not python", () => {
    const p = buildSummaryPrompt(ctx({ language: "julia", runCode: "function rollout(w,s,dt,n)\nend\n" }));
    expect(p).toContain("```julia");
    expect(p).not.toContain("```python");
  });

  it("does NOT talk about the minimum criteria at all", () => {
    // The MC verdict decides WHERE this write-up goes, and the framework has already decided that
    // by the time this call runs. Restating it to the author only crowds out the thing worth
    // writing about — the error and its cause.
    const p = buildSummaryPrompt(ctx());
    expect(p).not.toContain("Minimum criteria");
  });

  it("asks WHY the score is what it is, not just what the score was", () => {
    const p = buildSummaryPrompt(ctx());
    expect(p).toMatch(/WHY it scored what it scored/);
    expect(p).toMatch(/Not the number — the reason/);
    expect(p).toMatch(/cannot reconstruct from\s+the code alone/);
  });

  it("renders a SIDE-BY-SIDE table against the parent, and asks for the diff", () => {
    const p = buildSummaryPrompt(ctx({
      parentMetrics: [{ label: "val RMSE", value: 0.06 }, { label: "stability", value: 2 }],
    }));
    expect(p).toContain("| measurement | this candidate | parent `pattern-s002` |");
    expect(p).toContain("| val RMSE | 0.03100 | 0.06000 |");
    expect(p).toMatch(/The DIFF against the parent/);
    expect(p).toMatch(/an improvement\s+you cannot explain is as much a warning as a regression/);
  });

  it("omits the parent column and the diff instruction on a ROOT", () => {
    // An all-"—" parent column would imply a comparison that was not made.
    const p = buildSummaryPrompt(ctx({ parentId: null, parentMetrics: undefined }));
    expect(p).not.toContain("| measurement |");
    expect(p).not.toMatch(/The DIFF against the parent/);
    expect(p).toContain("- val RMSE: 0.03100"); // falls back to the flat list
  });

  it("tells it what to cut first when the cap bites", () => {
    // Without this the cap silently decides, and it decides by truncating the end — which is the
    // result, the part a reader most wants.
    expect(buildSummaryPrompt(ctx())).toMatch(/cut the description of the code before you cut the physics/);
  });
});

describe("buildSummaryPrompt — rejected", () => {
  const rejected = () => ctx({
    admitted: false, simulationId: undefined, tier: "none",
    rejectionMessage: "rollout raised ValueError",
  });

  it("asks for a development-log ENTRY, not a simulation summary", () => {
    const p = buildSummaryPrompt(rejected());
    expect(p).toMatch(/development log/);
    expect(p).toMatch(/^tried:|`tried:`/m);
    expect(p).not.toMatch(/LaTeX, inline with/);      // the admitted branch's instruction
  });

  it("KEEPS the criteria verdict here — on this branch the tier IS the subject", () => {
    // The asymmetry is deliberate: the reject entry has to say what failed, so the tier stays.
    const p = buildSummaryPrompt(rejected());
    expect(p).toContain("**NOT met**");
    expect(p).toContain("rollout raised ValueError");
  });

  it("asks the question that decides the next move: this attempt, or the whole approach?", () => {
    expect(buildSummaryPrompt(rejected())).toMatch(/limit of the whole approach/);
  });

  it("holds the entry to a TIGHTER cap than an admitted summary", () => {
    // It lands in a log that every later prompt renders, so it competes for that budget repeatedly.
    const p = buildSummaryPrompt(rejected());
    expect(p).toContain("400 characters");
    expect(p).not.toContain(`${SUMMARY_MAX_CHARS} characters`);
  });

  it("addresses the DATASET, since a rejected candidate has no id of its own", () => {
    const p = buildSummaryPrompt(rejected());
    expect(p).toContain("pattern");
    expect(p).not.toContain("pattern-s003");
  });
});

describe("cleanSummary", () => {
  it("keeps a reply that fits, verbatim", () => {
    expect(cleanSummary("  $\\nabla^2 u$ diffusion, RK2.  ")).toBe("$\\nabla^2 u$ diffusion, RK2.");
  });

  it("unwraps a whole-reply code fence", () => {
    expect(cleanSummary("```markdown\nthe summary\n```")).toBe("the summary");
    expect(cleanSummary("```\nthe summary\n```")).toBe("the summary");
  });

  it("does NOT unwrap a fence that is part of the content", () => {
    // A summary containing a snippet must survive intact; only a fence around the WHOLE reply is a
    // wrapper.
    const withCode = "Uses RK2:\n\n```python\nx += dt*f(x)\n```\n\nand it drifts.";
    expect(cleanSummary(withCode)).toBe(withCode);
  });

  it("enforces the cap and MARKS the truncation", () => {
    // An unmarked cut reads as a summary that simply stopped there.
    const long = "x".repeat(SUMMARY_MAX_CHARS + 200);
    const out = cleanSummary(long);
    expect(out.length).toBeLessThanOrEqual(SUMMARY_MAX_CHARS);
    expect(out.endsWith("…")).toBe(true);
  });

  it("does not mark a summary that fits", () => {
    expect(cleanSummary("short").endsWith("…")).toBe(false);
  });

  it("honours a caller-supplied tighter cap (the reject entry)", () => {
    const out = cleanSummary("y".repeat(900), 400);
    expect(out.length).toBeLessThanOrEqual(400);
  });
  // ── the delivery contract, and the program-not-prose refusal ───────────────────────────────────

  it("names the REPLY FILE and forbids emitting a program", () => {
    const admitted = buildSummaryPrompt(ctx({ admitted: true }));
    const rejected = buildSummaryPrompt(ctx({ admitted: false }));
    for (const p of [admitted, rejected]) {
      expect(p).toMatch(/Write your answer into a file called `reply\.md`/);
      expect(p).toMatch(/Do NOT write, edit or emit a simulation program/);
    }
  });

  it("recognises a reply that is the PROGRAM rather than prose about it", () => {
    // Both shapes occur: a bare fenced block, and a wrapper's fenced output
    // followed by its token-usage line (which defeats an anchored whole-reply test).
    const src = "function rollout(w, s, dt, n_steps, static_fields)\n  w\nend";
    expect(replyIsProgramNotProse("```julia\n" + src + "\n```")).toBe(true);
    expect(replyIsProgramNotProse("```julia\n" + src + '\n```\n{"input_tokens": 9, "output_tokens": 1}')).toBe(true);
    expect(replyIsProgramNotProse("```python\ndef rollout(w, s, dt, n):\n    return w\n```\ntokens: 4")).toBe(true);
  });

  it("does NOT reject a real write-up that happens to contain LaTeX or a short snippet", () => {
    // Guard the guard: the check has to be about the CANDIDATE coming back, not about formatting.
    expect(replyIsProgramNotProse(
      "Implements $\\partial_t u = c^2\\nabla^2 u$ with leapfrog stepping; the `dt` guard is why it is stable.",
    )).toBe(false);
    expect(replyIsProgramNotProse(
      "Second-order central differences. The one line that matters is `u .+= dt .* lap`, applied per channel.",
    )).toBe(false);
  });

  it("the repair prompt carries the whole task and says what went wrong", () => {
    const original = buildSummaryPrompt(ctx({ admitted: true }));
    const repair = buildSummaryRepairPrompt(original, "the reply was a program");
    expect(repair).toContain(original);
    expect(repair).toMatch(/Prose about the program\. Never the program\./);
  });
});
