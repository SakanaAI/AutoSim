// Image-feedback observability. The point of this record is to make a claim about image use
// measurable, so these tests are mostly about the record REFUSING to overclaim: unknowable must not
// read as zero, a truncated log must announce that its zero is a lower bound, and a mention must
// never be reported as an ingestion.

import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { collectImageFeedback } from "./imageFeedback.js";

const OBS = "dataset_observation.png";
const RES = "candidate_residual.png";

describe("collectImageFeedback", () => {
  let dir: string;
  beforeEach(() => { dir = mkdtempSync(join(tmpdir(), "autosim-imgfb-")); });
  afterEach(() => { rmSync(dir, { recursive: true, force: true }); });

  const log = (text: string, name = "codex.retry-001.log") => writeFileSync(join(dir, name), text);

  it("records what was staged and what was instructed, exactly", () => {
    log("nothing here");
    const fb = collectImageFeedback(dir, [OBS, RES], [OBS, RES]);
    expect(fb.staged).toEqual([OBS, RES]);
    expect(fb.instructed).toEqual([OBS, RES]);
  });

  it("counts a mention of each staged image in the agent's own log", () => {
    log([
      `$ view_image ${OBS}`,
      "thinking about the residual",
      `$ view_image ${RES}`,
      `$ view_image ${RES}`,
    ].join("\n"));
    const fb = collectImageFeedback(dir, [OBS, RES], [OBS, RES]);
    expect(fb.logAvailable).toBe(true);
    expect(fb.logMentions[OBS]).toBe(1);
    expect(fb.logMentions[RES]).toBe(2);
  });

  // --- the refusals: the whole reason this record is worth having ---------------------------------

  it("NO LOG means unknowable, not zero opens", () => {
    // No log file written at all. A reader must be able to tell "the agent did not open it" from
    // "nothing could have told us either way" — conflating them manufactures a finding out of a gap.
    const fb = collectImageFeedback(dir, [OBS], [OBS]);
    expect(fb.logAvailable).toBe(false);
    expect(fb.logMentions[OBS]).toBe(0);          // the number is 0…
    expect(fb.logTruncated).toBe(false);
    // …and it is ONLY interpretable together with the flag. This is the assertion that stops a
    // downstream reader treating the zero as evidence.
    expect(fb.logAvailable === false && fb.logMentions[OBS] === 0).toBe(true);
  });

  it("an unreadable log is also unknowable, not zero", () => {
    // A directory where a log file is expected: existsSync passes, readFileSync throws.
    mkdtempSync(join(dir, "x-"));
    const fb = collectImageFeedback(join(dir, "does-not-exist"), [OBS], [OBS]);
    expect(fb.logAvailable).toBe(false);
  });

  it("counts over the FULL log, and flags when the RETAINED copy is truncated", () => {
    // The bundle keeps a head+tail-capped copy. A mention living in the omitted middle is invisible
    // to anyone counting the retained text — so counting must run on the full file, and the record
    // must say when the copy a reader is looking at is not the text the counts came from.
    const middle = `\n$ view_image ${OBS}\n`;
    log("A".repeat(500) + middle + "B".repeat(500));
    const fb = collectImageFeedback(dir, [OBS], [OBS], (t) => t, 100 /* tiny retained cap */);
    expect(fb.logMentions[OBS]).toBe(1);   // found, though it sits in the middle
    expect(fb.logTruncated).toBe(true);    // …and the record says the retained copy is not this text
  });

  it("separates a read-like mention from a bare mention, and never reports more read-likes than mentions", () => {
    log([
      `$ view_image ${OBS}`,                       // read-like
      `I will not bother opening ${OBS} this time`, // a bare mention — prose, not an ingestion
    ].join("\n"));
    const fb = collectImageFeedback(dir, [OBS], [OBS]);
    expect(fb.logMentions[OBS]).toBe(2);
    expect(fb.readLikeMentions[OBS]).toBe(1);
    expect(fb.readLikeMentions[OBS]).toBeLessThanOrEqual(fb.logMentions[OBS]);
  });

  it("a mention is not an ingestion: echoing the prompt line counts as a mention only", () => {
    // The prompt itself names the file. A provider that echoes its instructions produces mentions
    // without ever decoding a pixel — which is exactly why the field is named `logMentions`.
    log(`prompt: Open \`${OBS}\` with your image-viewing tool NOW, before writing code.`);
    const fb = collectImageFeedback(dir, [OBS], [OBS]);
    expect(fb.logMentions[OBS]).toBe(1);
  });

  it("finds the claude and headless attempt logs too, not only codex", () => {
    for (const stem of ["claude", "headless"]) {
      rmSync(dir, { recursive: true, force: true });
      dir = mkdtempSync(join(tmpdir(), "autosim-imgfb-"));
      log(`$ Read ${RES}`, `${stem}.retry-001.log`);
      const fb = collectImageFeedback(dir, [RES], [RES]);
      expect(fb.logAvailable, stem).toBe(true);
      expect(fb.readLikeMentions[RES], stem).toBe(1);
    }
  });

  it("counts over the last attempt's log, the one whose output the call used", () => {
    log("first attempt: nothing", "codex.retry-001.log");
    log(`$ view_image ${OBS}`, "codex.retry-002.log");
    const fb = collectImageFeedback(dir, [OBS], [OBS]);
    expect(fb.logMentions[OBS]).toBe(1);
  });

  it("reports no log for the fixed names the adapter never writes", () => {
    log(`$ view_image ${OBS}`, "codex.log");
    expect(collectImageFeedback(dir, [OBS], [OBS]).logAvailable).toBe(false);
  });

  it("applies the redaction transform before counting", () => {
    // Counting must see the same text the bundle retains, so a redaction that rewrites a line
    // cannot leave the count describing text nobody can read.
    log(`$ view_image ${OBS} --key=SECRETVALUE`);
    const fb = collectImageFeedback(dir, [OBS], [OBS], (t) => t.replace("SECRETVALUE", "«redacted»"));
    expect(fb.logMentions[OBS]).toBe(1);
  });

  it("stages nothing when nothing was staged (text-only attempts are unchanged)", () => {
    log(`$ view_image ${OBS}`);
    const fb = collectImageFeedback(dir, [], []);
    expect(fb.staged).toEqual([]);
    expect(fb.logMentions).toEqual({});
    expect(fb.logAvailable).toBe(false);   // not consulted at all — no images, no question to ask
  });
});
