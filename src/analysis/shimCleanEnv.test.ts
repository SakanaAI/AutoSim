// The injected `autosim` shim selects the agent context itself: run with a cleared environment
// (only PATH, HOME and the KB path), `simulation show` prints one JSON record and nothing else, so
// the agent's tool output does not depend on the variables that reach the shim, and no warning of
// the Node runtime follows the JSON when stderr is merged into it.
import { execFileSync } from "node:child_process";
import { chmodSync, existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

import { KB } from "../kb/store.js";
import { shimScript } from "./shimGuard.js";

const CLI = resolve(process.cwd(), "dist/cli/index.js");
const dir = mkdtempSync(join(tmpdir(), "autosim-shim-env-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

describe.skipIf(process.platform === "win32")("the autosim shim in a cleared environment", () => {
  it("prints the record as JSON only, with stderr merged", () => {
    if (!existsSync(CLI)) throw new Error(`this test needs a built CLI at ${CLI}; run \`npm run build\``);
    const kbPath = join(dir, "kb.sqlite");
    const kb = new KB(kbPath);
    kb.addDataset({ id: "ds", description: "d", fieldNames: ["u"] });
    kb.addSimulation({ id: "ds-s001", datasetId: "ds", mcTier: "error", metrics: { valRmse: 0.5 } });
    kb.close();
    const shim = join(dir, "autosim");
    writeFileSync(shim, shimScript({ mode: "read_only", callKind: "selection", cliEntry: CLI, toolLog: join(dir, "tool_calls.log") }));
    chmodSync(shim, 0o755);
    const out = execFileSync("/bin/sh", ["-c", `"${shim}" simulation show ds-s001 2>&1`], {
      encoding: "utf8",
      env: { PATH: `${dirname(process.execPath)}:/usr/bin:/bin`, HOME: dir, AUTOSIM_INTERNAL_KB: kbPath },
    });
    expect(JSON.parse(out).id).toBe("ds-s001");
  });
});
