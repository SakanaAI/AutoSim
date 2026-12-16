// Extract a `rollout` candidate from agent output. Pure + testable: the
// agent may write a fenced code block to stdout, or (preferred) a solution file
// the framework reads. Both paths funnel through this.

import { parseVersionId } from "../util/versionIds.js";

// Any fenced block, with its info tag captured separately. The tag is ADVISORY — the actual
// discriminator is the definition token below — because agents mistag routinely and a mistag must not
// destroy the attempt (see `extractRollout`).
const FENCE_BLOCK = /```([^\n`]*)\r?\n([\s\S]*?)```/g;
/** Fence tags that idiomatically name each language. A bare (empty) tag matches either. */
const FENCE_TAGS: Record<string, readonly string[]> = {
  python: ["", "python", "python3", "py"],
  julia: ["", "julia", "jl"],
};
/** Python defines `def rollout`; Julia defines `function rollout`. */
const ROLLOUT_DEF: Record<string, string> = { python: "def rollout", julia: "function rollout" };

/** Any line that is a markdown fence marker. */
const FENCE_LINE = /^[ \t]*```.*$/;

/** Drop fence-marker lines from source text. The last line of defence: whatever this function
 *  returns is written verbatim to `run_code.py` / `run_code.jl` and executed, and a ``` that
 *  survives into a `.jl` file is read by Julia as a backtick `Cmd` literal, which throws at parse
 *  time before `rollout` is ever defined. Nothing this function returns may contain one. */
function stripFenceLines(text: string): string {
  return text
    .split(/\r\n?|\n/)
    .filter((line) => !FENCE_LINE.test(line))
    .join("\n")
    .trim();
}

/**
 * Pull the source defining `rollout` out of free-form text, for the given simulation `language`
 * (default python). Prefers a fenced block containing the definition; falls back to the whole text
 * if it already looks like the bare source. Returns null if absent. Julia (`function rollout`) is
 * gated at the eval by the bwrap refuse-gate — extraction is language-agnostic infrastructure.
 *
 * FENCE-TAG TOLERANT. Requiring a language-matched tag (```julia / ```jl / bare, on a julia run)
 * and falling through to `return text.trim()` returns the WHOLE agent output, fence markers and
 * prose included, when the agent tags its block ```python; on julia runs that is the main cause of
 * backtick-parse failures. The python path is exposed in the same way when an agent is shown a
 * non-python tag.
 *
 * So: select on the DEFINITION TOKEN (the real discriminator — `def rollout` cannot appear in a
 * Julia program, nor `function rollout` in a Python one), prefer a language-tagged block when
 * several blocks qualify, and never return a string containing a fence marker.
 */
export function extractRollout(text: string, language = "python", entry = "rollout"): string | null {
  const lang = language === "julia" ? "julia" : "python";
  const tags = FENCE_TAGS[lang]!;
  // `entry` is the candidate's entry function: `rollout`, or the name a `predict` problem declares.
  const def = entry === "rollout" ? ROLLOUT_DEF[lang]! : `${lang === "julia" ? "function" : "def"} ${entry}`;

  let fallbackBlock: string | null = null;
  let match: RegExpExecArray | null;
  FENCE_BLOCK.lastIndex = 0;
  while ((match = FENCE_BLOCK.exec(text)) !== null) {
    const body = match[2] ?? "";
    if (!body.includes(def)) continue;
    const tag = (match[1] ?? "").trim().toLowerCase();
    if (tags.includes(tag)) return stripFenceLines(body);
    // A mistagged block that nonetheless defines rollout: keep it, but let a correctly-tagged
    // block later in the output win.
    fallbackBlock ??= body;
  }
  if (fallbackBlock !== null) return stripFenceLines(fallbackBlock);

  // No closing fence anywhere (an unterminated block is common when an agent is cut off mid-emit),
  // or no fence at all. Strip any dangling marker rather than writing it into the source file.
  if (text.includes(def)) return stripFenceLines(text);
  return null;
}

interface ParentDeclarations {
  ids: string[];
  /** Exact declaration-shaped lines that failed the canonical `# PARENT: <id>` contract. */
  malformed: string[];
}

/** Recover every parent declaration in the leading pre-code prefix of
 *  comment and blank lines. Indentation does not change a comment into code; the first line whose
 *  lstripped content is nonempty and noncomment ends the header. Parent code is embedded verbatim in
 *  the generation prompt, so declarations inside the program body are not fresh choices. Preserve
 *  multiplicity and malformed raw lines to fail closed and auditably. */
export function parseParentDeclarations(code: string): ParentDeclarations {
  const ids: string[] = [];
  const malformed: string[] = [];
  for (const line of code.split(/\r\n?|\n/)) {
    const header = line.trimStart();
    if (header === "") continue;
    if (!header.startsWith("#")) break;
    const m = /^# PARENT: (.+)$/.exec(header);
    if (m && parseVersionId(m[1]!)) {
      ids.push(m[1]!);
    } else if (/^#\s*parent\b/i.test(header)) {
      malformed.push(line);
    }
  }
  return { ids, malformed };
}

/** Recover the change-level OPERATOR the agent declared ("# OPERATOR:
 *  add_component"). Structured enum only (prose is too varied) — null when absent, so the heuristic
 *  stays the fallback. */
export function parseDeclaredOperator(code: string): string | null {
  const m = /\boperator\s*:\s*(new_branch|rewrite|add_component|remove_component|tune)\b/i.exec(code);
  return m ? m[1]!.toLowerCase() : null;
}

/** Strip the parts of a Julia line that can carry block keywords WITHOUT opening a block: `#` line
 *  comments, `#= … =#` block comments, and string/char literals. Single-line only — a `"""…"""`
 *  string spanning several lines is not tracked, so a multi-line docstring containing a bare `end`
 *  could still miscount. That is a documented limitation, not a silent one: it can only ever make
 *  the harvested block too short or too long, never mis-score a candidate. */
function stripJuliaNoise(line: string): string {
  let out = "";
  let i = 0;
  while (i < line.length) {
    const c = line[i]!;
    if (c === "#") {
      if (line.startsWith("#=", i)) {
        const close = line.indexOf("=#", i + 2);
        if (close < 0) return out;
        i = close + 2;
        continue;
      }
      return out;
    }
    if (c === "\"") {
      if (line.startsWith("\"\"\"", i)) {
        const close = line.indexOf("\"\"\"", i + 3);
        if (close < 0) return out;
        i = close + 3;
        continue;
      }
      i++;
      while (i < line.length && line[i] !== "\"") i += line[i] === "\\" ? 2 : 1;
      i++;
      continue;
    }
    if (c === "'") {
      // A char literal, or the postfix adjoint operator (`A'`). Only treat it as a literal when it
      // closes within a few characters on the same line; otherwise it is an adjoint and we keep going.
      const close = line.indexOf("'", i + 1);
      if (close > i && close - i <= 4) { i = close + 1; continue; }
      i++;
      continue;
    }
    out += c;
    i++;
  }
  return out;
}

/** Julia block openers, plus `end`, plus the square brackets that decide whether an `end` is a block
 *  terminator or an INDEX (`x[end, 1]` is the last index, not the end of a `for`). `elseif` does not
 *  match `\bif\b` (no word boundary after `else`), which is correct — it opens no new block. */
const JULIA_BLOCK_TOKEN =
  /\[|\]|\b(?:abstract|primitive)\s+type\b|\b(?:function|macro|if|for|while|let|begin|quote|try|struct|module|baremodule|do|end)\b/g;

/** Net change in `end`-block nesting contributed by one Julia line. */
function juliaBlockDelta(line: string): number {
  const src = stripJuliaNoise(line);
  let delta = 0;
  let bracket = 0;
  JULIA_BLOCK_TOKEN.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = JULIA_BLOCK_TOKEN.exec(src)) !== null) {
    const token = m[0];
    if (token === "[") bracket++;
    else if (token === "]") bracket = Math.max(0, bracket - 1);
    else if (token === "end") { if (bracket === 0) delta--; }
    else delta++;
  }
  return delta;
}

const PY_FIT_HEADER = /^def\s+fit\s*\(/;
const JL_FIT_HEADER = /^[ \t]*(?:function\s+fit\s*\(|fit\s*\([^)\n]*\)\s*(?:::[^\n=]*)?=(?!=))/;

/**
 * Harvest the `fit(train)` function source from a simulation's code — the calibration
 * artifact. Returns the fit block, or null if the simulation
 * defines no fit. Used to record the fitting procedure as a first-class, queryable
 * KB calibration linked to the admitted simulation.
 *
 * BOTH LANGUAGES, because candidates are written in both. Python (`def fit(...)`) delimits the body by
 * INDENTATION, up to the next top-level line. Julia (`function fit(...)`, or the short form
 * `fit(train) = …`) delimits it with `end`, and indentation carries no meaning at all — so reading a
 * Julia body the Python way harvests either nothing or the rest of the file. The `definesFit`
 * detector (see `discovery.ts`) makes the same distinction; both must handle Julia, or Julia runs
 * record no calibrations.
 */
export function extractFit(code: string): string | null {
  const lines = code.split("\n");

  const pyStart = lines.findIndex((l) => PY_FIT_HEADER.test(l));
  if (pyStart >= 0) {
    const body: string[] = [lines[pyStart]!];
    for (let i = pyStart + 1; i < lines.length; i++) {
      const l = lines[i]!;
      if (l.trim() !== "" && !/^[ \t]/.test(l)) break; // a non-indented, non-blank line ends the block
      body.push(l);
    }
    return body.join("\n").trimEnd();
  }

  const jlStart = lines.findIndex((l) => JL_FIT_HEADER.test(l));
  if (jlStart < 0) return null;
  // Walk to the `end` that closes the header's own block. The short form may close on its own line
  // (`fit(train) = 1.0`, delta 0) or open one (`fit(train) = begin`), so the depth test runs after
  // every line INCLUDING the header.
  const body: string[] = [];
  let depth = 0;
  for (let i = jlStart; i < lines.length; i++) {
    body.push(lines[i]!);
    depth += juliaBlockDelta(lines[i]!);
    if (depth <= 0) break;
  }
  return body.join("\n").trimEnd();
}
