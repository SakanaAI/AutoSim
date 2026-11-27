// `docs/prompts.md` lists the sections of every agent prompt. This test keeps the page and the
// builders in step: every heading the page quotes exists in a builder, and every heading a builder
// prints is on the page.
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = join(__dirname, "..", "..");
const DOC = readFileSync(join(ROOT, "docs", "prompts.md"), "utf8");

/** The prompt builders whose headings the page documents. */
const BUILDERS = [
  "src/analysis/prompt.ts", "src/analysis/promptCommon.ts", "src/analysis/selectionPrompt.ts",
  "src/analysis/summaryPrompt.ts",
  "src/goal/prompt.ts",
  "src/analysis/horizonProfile.ts", "src/loop/inertIncrement.ts",
  "src/analysis/languages/julia.ts", "src/analysis/languages/python.ts",
  "src/analysis/agent.ts",
];

/** Headings printed inside other sections, per item or as repair titles, that the page describes in
 *  words rather than quoting. */
const NOT_QUOTED = [
  "### reference", "### calibration", "## Correction", "# Your previous attempt at this task",
"## Staged-axis contract (MANDATORY)",
];

function sourceText(): string {
  const all: string[] = [];
  const walk = (dir: string): void => {
    for (const name of readdirSync(dir)) {
      const p = join(dir, name);
      if (statSync(p).isDirectory()) walk(p);
      else if (p.endsWith(".ts") && !p.endsWith(".test.ts")) all.push(readFileSync(p, "utf8"));
    }
  };
  walk(join(ROOT, "src"));
  return all.join("\n");
}

/** Code spans of the page that start with a heading marker. */
function quotedHeadings(): string[] {
  const out: string[] = [];
  for (const m of DOC.matchAll(/``\s?(#{1,3} [^`]*?(?:`[^`]+`[^`]*?)*)\s?``|`(#{1,3} [^`]+)`/g)) {
    out.push((m[1] ?? m[2]!).trim());
  }
  return out;
}

/** The literal start of every heading a builder prints: `#`, `##` or `###`, a space, then text up
 *  to the first interpolation or end of the literal. A literal counts when it opens a `push(`, an
 *  array, an array element after a comma (`"", "## ..."`), a line, or follows a `\n`. */
function builderHeadings(): string[] {
  const out = new Set<string>();
  for (const file of BUILDERS) {
    // Comments name headings without printing them.
    const text = readFileSync(join(ROOT, file), "utf8")
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .split("\n").filter((l) => !/^\s*\/\//.test(l)).join("\n");
    for (const m of text.matchAll(/(?:push\(|\[|,|^\s+|\\n)\s*["`](?:\\n)*(#{1,3} [A-Za-z⚠][^"`$\\\n]*)/gm)) {
      const h = m[1]!.trim();
      if (/^# (MODEL|PARENT|OPERATOR|ADOPT|WHY)\b/.test(h)) continue;
      out.add(h);
    }
  }
  return [...out];
}

describe("docs/prompts.md", () => {
  it("quotes only headings that a builder prints", () => {
    const src = sourceText();
    const missing = quotedHeadings().filter((h) => !src.includes(h));
    expect(missing).toEqual([]);
  });

  it("documents every heading the builders print", () => {
    const quoted = quotedHeadings();
    const undocumented = builderHeadings().filter((h) =>
      !NOT_QUOTED.some((n) => h.startsWith(n))
      && !quoted.some((q) => h.startsWith(q) || q.startsWith(h)));
    expect(undocumented).toEqual([]);
  });
});
