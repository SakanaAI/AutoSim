// The Node version AutoSim needs (`engines.node` of package.json), the check of a version against
// it, and the upgrade command. This module imports only `node:fs`, so the `autosim` entry
// (`cli/main.ts`) can run the check on any Node before the CLI's modules load `node:sqlite`.

import { readFileSync } from "node:fs";

type Triple = [number, number, number];
const cmpTriple = (a: Triple, b: Triple): number => a[0] - b[0] || a[1] - b[1] || a[2] - b[2];

/** Whether `version` (for example `v22.18.0`) satisfies an `engines.node` range. The grammar is the
 *  part of semver that `engines` fields use: comparators `>=`, `>`, `<=`, `<` and `^` joined by spaces
 *  (and), alternatives joined by `||` (or). `>`, `<=` need a full version; anything else (`~`, `x`,
 *  `*`, hyphen ranges, bare versions) throws, so a range this check cannot read is reported and never
 *  guessed. */
export function nodeSatisfies(version: string, range: string): boolean {
  const have = /^v?(\d+)\.(\d+)\.(\d+)/.exec(version.trim());
  if (!have) throw new Error(`cannot read the Node version '${version.trim()}'`);
  const v: Triple = [Number(have[1]), Number(have[2]), Number(have[3])];
  return range.split("||").some((alternative) => alternative.trim().split(/\s+/).every((token) => {
    const m = /^(>=|>|<=|<|\^)(\d+)(?:\.(\d+))?(?:\.(\d+))?$/.exec(token);
    if (!m) throw new Error(`unsupported engines.node syntax '${token}' in '${range}'`);
    const op = m[1]!;
    const given = m.slice(2, 5).filter((x) => x !== undefined).length;
    if ((op === ">" || op === "<=") && given < 3) throw new Error(`engines.node '${token}' needs a full version`);
    const t: Triple = [Number(m[2]), Number(m[3] ?? 0), Number(m[4] ?? 0)];
    switch (op) {
      case ">=": return cmpTriple(v, t) >= 0;
      case ">": return cmpTriple(v, t) > 0;
      case "<=": return cmpTriple(v, t) <= 0;
      case "<": return cmpTriple(v, t) < 0;
      default: return cmpTriple(v, t) >= 0 && cmpTriple(v, t[0] > 0 ? [t[0] + 1, 0, 0] : [0, t[1] + 1, 0]) < 0;
    }
  }));
}

/** The fix of a missing or too old Node: a version manager command for the lowest major the range
 *  `range` admits (for example `>=22.13` gives 22). */
export function nodeUpgradeFix(range: string): string {
  const major = /(?:>=|\^|>)\s*(\d+)/.exec(range)?.[1] ?? "22";
  return `nvm install ${major} && nvm use ${major}   (or install Node ${major} from https://nodejs.org)`;
}

/** `engines.node` of AutoSim's package.json. */
export function requiredNode(): string {
  const pkg = JSON.parse(readFileSync(new URL("../../package.json", import.meta.url), "utf8")) as { engines?: { node?: string } };
  const range = pkg.engines?.node;
  if (!range) throw new Error("package.json declares no engines.node");
  return range;
}

/** The two lines `autosim` prints and exits with when `version` (for example `v20.18.2`) does not
 *  meet `range`; null when it does, or when the range is one `nodeSatisfies` cannot read (the CLI
 *  then starts, and `autosim doctor` reports the range). */
export function nodeVersionRefusal(version: string, range: string, execPath: string): string | null {
  try {
    if (nodeSatisfies(version, range)) return null;
  } catch {
    return null;
  }
  return `autosim needs Node.js ${range}; this is Node ${version} (${execPath}).\n` +
    `Upgrade Node, for example: ${nodeUpgradeFix(range)}\n`;
}
