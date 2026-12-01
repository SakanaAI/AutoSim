import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

// The `run` action forwards commander opts into RunOptions by hand (index.ts). Commander camelCases
// a `--foo-bar` flag to `opts.fooBar`, so a forward that reads a NAME WITH NO MATCHING FLAG is
// silently `undefined` → the flag is DEAD and the value falls to its schema default. For example,
// reading `--simulation-lang` as `opts.modelLang` (undefined) runs every julia request as python,
// and no params-level unit test sees it because they bypass the CLI. This test asserts
// the whole class can't recur: every `opts.X` the run action forwards must have a declared flag.
const src = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "index.ts"), "utf8");

/** camelCase a `--foo-bar` flag name to its commander opts key (`fooBar`). */
const camel = (flag: string) =>
  flag.replace(/-([a-z])/g, (_m, c: string) => c.toUpperCase());

describe("CLI flag forwarding (index.ts run action)", () => {
  it("every opts.X the run action forwards has a declared --flag (no dead-name drops)", () => {
    // Declared flags: `.option("--foo-bar ...`, `.requiredOption("--kb ...`, and the hidden
    // `new Option("--eval ...`.
    const flags = new Set<string>();
    for (const m of src.matchAll(/(?:\.option|\.requiredOption|new Option)\("--([a-z][a-z-]*)/g)) {
      // Commander maps `--no-foo-bar` to `opts.fooBar`.
      flags.add(camel(m[1]!.replace(/^no-/, "")));
    }
    expect(flags.has("simulationLang")).toBe(true); // sanity: the parser found the flags
    expect(flags.has("windowHorizon")).toBe(true); // a hidden option is found too

    // The forward block shared by `run` and `init`: runOptsFrom(...) { ... opts.X ... }.
    const anchor = src.indexOf("function runOptsFrom(");
    expect(anchor).toBeGreaterThan(0);
    const block = src.slice(anchor, src.indexOf("\n}\n", anchor));
    expect(block).toContain("opts.simulationLang");
    const dead: string[] = [];
    for (const m of block.matchAll(/\bopts\.([a-zA-Z][a-zA-Z0-9]*)/g)) {
      const key = m[1]!;
      if (!flags.has(key)) dead.push(key);
    }
    // A dead read = a flag silently dropped to its default (the --simulation-lang→modelLang bug).
    expect(dead, `opts.X reads with no matching --flag (dead-name drops): ${dead.join(", ")}`).toEqual([]);
  });

  it("--simulation-lang forwards to modelLang, not the dead opts.modelLang", () => {
    // The specific regression: the forward must read opts.simulationLang (commander's camelCase of
    // --simulation-lang), not opts.modelLang (there is no --model-lang flag).
    expect(src).toMatch(/modelLang:\s*opts\.simulationLang\b/);
  });
});
