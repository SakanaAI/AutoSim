// A search (the subprocess evaluator and the agent) on a dataset that has no data loader (named
// without `--app` or `--seed`) is refused before the first agent call, in one line that names both
// options. The agent of the test is a script that is never called: the refusal comes first.
import { chmodSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

import { MissingDataAccessError, runCommand } from "./run.js";

const dirs: string[] = [];
const tmp = (): string => { const d = realpathSync(mkdtempSync(join(tmpdir(), "data-access-"))); dirs.push(d); return d; };
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });

function agent(): string {
  const path = join(tmp(), "agent.sh");
  writeFileSync(path, "#!/bin/sh\nexit 1\n");
  chmodSync(path, 0o755);
  return path;
}

describe("a dataset without data access", () => {
  it("is refused under the subprocess evaluator with a one-line message naming --app and --seed", async () => {
    const run = runCommand({
      kb: join(tmp(), "kb.sqlite"), datasets: "rotation", agent: agent(), iterations: 1, eval: "subprocess", analysis: "agent", quiet: true,
    } as never);
    await expect(run).rejects.toBeInstanceOf(MissingDataAccessError);
    await expect(runCommand({
      kb: join(tmp(), "kb.sqlite"), datasets: "rotation", agent: agent(), iterations: 1, eval: "subprocess", analysis: "agent", quiet: true,
    } as never)).rejects.toThrow(/^dataset 'rotation' has no data access: load its application with --app <dir>, or give a seed with --seed \(a first application to try: `autosim example copy first-run --stage`\)$/);
  });

  it("is left alone under the test implementations", async () => {
    await expect(runCommand({
      kb: join(tmp(), "kb.sqlite"), datasets: "rotation", agent: "a", iterations: 1, eval: "stub", analysis: "stub", quiet: true,
    } as never)).resolves.toBeUndefined();
  });
});
