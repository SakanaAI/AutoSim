// The Node version check of the `autosim` entry and of `autosim doctor`.
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

import { nodeSatisfies, nodeUpgradeFix, nodeVersionRefusal, requiredNode } from "./nodeVersion.js";

const dirs: string[] = [];
const tmp = (): string => { const d = realpathSync(mkdtempSync(join(tmpdir(), "node-version-"))); dirs.push(d); return d; };
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });

describe("the Node version check", () => {
  it("reads engines.node ranges exactly and refuses syntax it cannot read", () => {
    const cases: [string, string, boolean][] = [
      ["v22.18.0", ">=22", true], ["v21.9.0", ">=22", false], ["v22.12.9", ">=22.13", false], ["v22.13.0", ">=22.13", true],
      ["v22.13.0", ">=22.13.1", false], ["v25.0.0", ">=22.13 <25", false], ["v24.9.9", ">=22.13 <25", true],
      ["v21.0.0", "^20.19 || >=22.12", false], ["v20.19.0", "^20.19 || >=22.12", true], ["v22.12.0", "^20.19 || >=22.12", true],
      ["v23.0.0", "^22.0.0", false], ["v22.5.1", "^22.0.0", true],
    ];
    for (const [version, range, expected] of cases) expect([version, range, nodeSatisfies(version, range)]).toEqual([version, range, expected]);
    expect(() => nodeSatisfies("v22.0.0", "~22")).toThrow(/unsupported engines\.node syntax/);
    expect(() => nodeSatisfies("v22.0.0", "*")).toThrow(/unsupported/);
    expect(() => nodeSatisfies("v22.0.0", "<=24")).toThrow(/needs a full version/);
    expect(() => nodeSatisfies("nonsense", ">=22")).toThrow(/cannot read the Node version/);
  });

  it("reads engines.node of the package and names the upgrade command", () => {
    const pkg = JSON.parse(readFileSync(resolve("package.json"), "utf8")) as { engines: { node: string } };
    expect(requiredNode()).toBe(pkg.engines.node);
    expect(nodeUpgradeFix(">=22.13")).toMatch(/^nvm install 22 && nvm use 22 /);
    expect(nodeUpgradeFix(">=24")).toMatch(/^nvm install 24 && nvm use 24 /);
    expect(nodeVersionRefusal("v22.13.0", ">=22.13", "/bin/node")).toBeNull();
    expect(nodeVersionRefusal("v20.18.2", ">=22.13", "/usr/bin/node")).toBe(
      "autosim needs Node.js >=22.13; this is Node v20.18.2 (/usr/bin/node).\n" +
      "Upgrade Node, for example: nvm install 22 && nvm use 22   (or install Node 22 from https://nodejs.org)\n");
    // A range the check cannot read never blocks the CLI.
    expect(nodeVersionRefusal("v20.18.2", "~22", "/usr/bin/node")).toBeNull();
  });

  it("keeps the entry free of imports that load node:sqlite", () => {
    const imports = (file: string): string[] =>
      [...readFileSync(resolve(file), "utf8").matchAll(/^\s*import\s[^;]*?from\s+"([^"]+)"|^\s*import\s+"([^"]+)"/gm)].map((m) => m[1] ?? m[2]!);
    expect(imports("src/cli/main.ts")).toEqual(["../util/nodeVersion.js"]);
    expect(imports("src/util/nodeVersion.ts")).toEqual(["node:fs"]);
    const pkg = JSON.parse(readFileSync(resolve("package.json"), "utf8")) as { bin: Record<string, string> };
    expect(pkg.bin.autosim).toBe("dist/cli/main.js");
  });

  it.skipIf(!existsSync(resolve("dist/cli/main.js")))("stops an older Node with two lines before the CLI loads, and starts the CLI otherwise", () => {
    // A preload that makes this Node report an old version.
    const preload = join(tmp(), "old-node.mjs");
    writeFileSync(preload, 'Object.defineProperty(process.versions, "node", { value: "20.18.2" });\n' +
      'Object.defineProperty(process, "version", { value: "v20.18.2" });\n');
    const old = spawnSync(process.execPath, ["--import", preload, resolve("dist/cli/main.js"), "--version"], { encoding: "utf8" });
    expect(old.status).toBe(1);
    expect(old.stdout).toBe("");
    const lines = old.stderr.trimEnd().split("\n");
    expect(lines).toHaveLength(2);
    expect(lines[0]).toMatch(/^autosim needs Node\.js >=\S+; this is Node v20\.18\.2 \(/);
    expect(lines[1]).toMatch(/^Upgrade Node, for example: nvm install \d+ && nvm use \d+/);
    const current = spawnSync(process.execPath, [resolve("dist/cli/main.js"), "--version"], { encoding: "utf8" });
    expect(current.status).toBe(0);
    expect(current.stdout.trim()).toBe((JSON.parse(readFileSync(resolve("package.json"), "utf8")) as { version: string }).version);
  });
});
