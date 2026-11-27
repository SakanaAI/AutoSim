import { describe, it, expect } from "vitest";
import { clipDiagnostic, DIAGNOSTIC_HEAD_CHARS, DIAGNOSTIC_TAIL_CHARS } from "./diagnostic.js";

/** A realistic Python traceback: a long noisy prologue, many frames, and the ONE line that names
 *  what was raised — last, as Python always writes it. */
function traceback(frames: number): string {
  const lines = [
    "[cache] not caching: 2.4 GiB free on /tmp/autosim-split-cache-inline-example-3140159 would " +
    "fall below the 16.0 GiB scratch free-space floor",
    "[cache] split decode miss for example_dataset",
    "Traceback (most recent call last):",
  ];
  for (let i = 0; i < frames; i += 1) {
    lines.push(`  File "/opt/autosim/py/autosim_eval/frame_${i}.py", line ${100 + i}, in step_${i}`);
    lines.push(`    return _inner_${i}(payload, split=${i})`);
  }
  lines.push("OSError: [Errno 28] No space left on device: '/tmp/autosim-split-cache-inline'");
  return `${lines.join("\n")}\n`;
}

describe("clipDiagnostic keeps the identifying tail of a captured diagnostic", () => {
  const long = traceback(60);

  it("preserves the final exception line of an arbitrarily long traceback", () => {
    const clipped = clipDiagnostic(long);
    expect(clipped).toContain("OSError: [Errno 28] No space left on device");
    // The exception line is the LAST thing in the record, as it is in the source text.
    expect(clipped.trimEnd().endsWith(
      "OSError: [Errno 28] No space left on device: '/tmp/autosim-split-cache-inline'")).toBe(true);
  });

  it("states how much it removed, so a clipped record is not mistaken for a short one", () => {
    const clipped = clipDiagnostic(long);
    const match = /… \[(\d+) characters elided\] …/.exec(clipped);
    expect(match, "no elision marker").not.toBeNull();
    const elided = Number(match![1]);
    expect(elided).toBe(long.trimEnd().length - DIAGNOSTIC_HEAD_CHARS - DIAGNOSTIC_TAIL_CHARS);
    expect(clipped.length).toBeLessThan(long.length);
  });

  it("keeps the opening bytes the head-only clip already stored", () => {
    expect(clipDiagnostic(long).startsWith(long.slice(0, DIAGNOSTIC_HEAD_CHARS))).toBe(true);
  });

  it("returns a diagnostic that fits the budget unchanged", () => {
    const short = "autosim-eval: compile failed\nSyntaxError: invalid syntax";
    expect(clipDiagnostic(short)).toBe(short);
    expect(clipDiagnostic("")).toBe("");
  });

  it("does not spend the tail budget on trailing whitespace", () => {
    const padded = `${long}\n\n${" ".repeat(2_000)}\n`;
    expect(clipDiagnostic(padded).trimEnd().endsWith("'/tmp/autosim-split-cache-inline'")).toBe(true);
  });

  it("honours explicit head/tail budgets", () => {
    const clipped = clipDiagnostic(long, { head: 10, tail: 20 });
    expect(clipped.startsWith(long.slice(0, 10))).toBe(true);
    expect(clipped.endsWith(long.trimEnd().slice(-20))).toBe(true);
    // A tail-only budget is legal (head: 0) and still carries the exception line.
    expect(clipDiagnostic(long, { head: 0, tail: DIAGNOSTIC_TAIL_CHARS }))
      .toContain("OSError: [Errno 28]");
  });
});
