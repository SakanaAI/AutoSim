// The development journal of a dataset: one row per entry, never rewritten.

import { describe, expect, it } from "vitest";

import { KB, JOURNAL_ENTRY_MAX_CHARS, capText } from "./store.js";
import { journalLs } from "../cli/commands/inspect.js";

const entry = (kb: KB, datasetIteration: number, kind: "selection" | "tried", text: string, parentId: string | null = null) =>
  kb.addJournalEntry({ datasetId: "d", iteration: datasetIteration, datasetIteration, kind, parentId, text });

describe("journal", () => {
  it("stores one row per entry in write order and caps each text at 400 characters", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    entry(kb, 1, "selection", "chose s001 because it moves", "d-s001");
    const long = entry(kb, 2, "tried", "x".repeat(JOURNAL_ENTRY_MAX_CHARS + 50))!;
    expect(long.entry.text.length).toBe(JOURNAL_ENTRY_MAX_CHARS);
    expect(long.entry.text.endsWith("[cut]")).toBe(true);
    expect(long.overflow).toBe(50);
    expect(kb.listJournal({ datasetId: "d" }).map((e) => [e.kind, e.datasetIteration, e.parentId]))
      .toEqual([["selection", 1, "d-s001"], ["tried", 2, null]]);
    // Whitespace is folded to one line, and an empty text writes nothing.
    expect(entry(kb, 3, "tried", "a\n\nb")!.entry.text).toBe("a b");
    expect(entry(kb, 4, "tried", "   ")).toBeNull();
    kb.close();
  });

  it("renders one line per entry, oldest first, prefixed by iteration and kind", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    expect(kb.journalText("d")).toBeNull();
    entry(kb, 1, "selection", "build on s001", "d-s001");
    entry(kb, 2, "tried", "implicit step diverged");
    expect(kb.journalText("d")).toBe(
      "- [iteration 1 selection, parent d-s001] build on s001\n- [iteration 2 tried] implicit step diverged",
    );
    kb.close();
  });

  it("keeps the most recent entries within the window and counts the omitted ones", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d" });
    for (let i = 0; i < 10; i++) entry(kb, i, "tried", `attempt ${i} ${"y".repeat(80)}`);
    const text = kb.journalText("d", 400)!;
    expect(text.length).toBeLessThanOrEqual(400 + 60);
    expect(text).toContain("attempt 9");
    expect(text).not.toContain("attempt 0 ");
    const omitted = /^\((\d+) earlier journal entries not shown\)/.exec(text);
    expect(omitted).not.toBeNull();
    expect(Number(omitted![1]) + text.split("\n").length - 1).toBe(10);
    kb.close();
  });

  it("refuses an entry for an unknown dataset", () => {
    const kb = new KB(":memory:");
    expect(() => entry(kb, 0, "tried", "x")).toThrow(/unknown dataset/);
    kb.close();
  });
});

describe("capText", () => {
  it("leaves a short text and marks a cut one", () => {
    expect(capText("  short  ", 10)).toEqual({ text: "short", overflow: 0 });
    const cut = capText("abcdefghijklmnop", 10);
    expect(cut.text.length).toBe(10);
    expect(cut.text.endsWith("[cut]")).toBe(true);
    expect(cut.overflow).toBe(6);
  });
});

describe("autosim kb journal", () => {
  it("is refused in agent context", () => {
    const saved = process.env.AUTOSIM_INTERNAL_AGENT_SHIM;
    process.env.AUTOSIM_INTERNAL_AGENT_SHIM = "1";
    try {
      expect(() => journalLs(":memory:", {})).toThrow(/not available to the agent/);
    } finally {
      if (saved === undefined) delete process.env.AUTOSIM_INTERNAL_AGENT_SHIM;
      else process.env.AUTOSIM_INTERNAL_AGENT_SHIM = saved;
    }
  });
});
