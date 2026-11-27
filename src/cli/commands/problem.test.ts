import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { describeProblemReport, problemNew } from "./problem.js";

describe("autosim problem new", () => {
  let dir: string;
  let saved: string | undefined;
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "problem-new-"));
    saved = process.env.AUTOSIM_EVAL_PYTHON;
  });
  afterEach(() => {
    rmSync(dir, { recursive: true, force: true });
    if (saved === undefined) delete process.env.AUTOSIM_EVAL_PYTHON;
    else process.env.AUTOSIM_EVAL_PYTHON = saved;
  });

  it.skipIf(process.platform === "win32")("passes the options to the data plane and reads its report", () => {
    const argsFile = join(dir, "args.txt");
    const fake = join(dir, "python");
    writeFileSync(fake, `#!/bin/sh\necho "$@" > ${argsFile}\necho '{"status":"planned","examples":10,` +
      `"splits":{"train":6,"val":2,"test":2},"shapes":{"fields":[4,24,8,1]},"leakage":{"duplicates":{"train-test":0},` +
      `"warnings":["trajectory split with possible group keys ['site']"]},"files":["a/__init__.py"]}'\n`);
    chmodSync(fake, 0o755);
    process.env.AUTOSIM_EVAL_PYTHON = fake;
    const report = problemNew({ data: "d.npz", draft: "draft.json", out: join(dir, "app"), check: true, dataRoot: true });
    expect(report.status).toBe("planned");
    const args = readFileSync(argsFile, "utf8");
    expect(args).toContain("-m autosim_eval problem-new --data");
    expect(args).toContain("--data-root");
    expect(args).toContain("--check");
    const text = describeProblemReport(report);
    expect(text).toContain("would write:");
    expect(text).toContain("warning: trajectory split");
  });

  it.skipIf(process.platform === "win32")("reports a refusal when the data plane prints no report", () => {
    const fake = join(dir, "python");
    writeFileSync(fake, "#!/bin/sh\necho 'Traceback: boom' >&2\nexit 1\n");
    chmodSync(fake, 0o755);
    process.env.AUTOSIM_EVAL_PYTHON = fake;
    const report = problemNew({ data: "d.npz", draft: "draft.json", out: join(dir, "app") });
    expect(report.status).toBe("refused");
    expect(report.error).toContain("boom");
    expect(describeProblemReport(report)).toMatch(/^refused: /);
    expect(existsSync(join(dir, "app"))).toBe(false);
  });
});

describe("describeProblemReport", () => {
  it("prints the frames that windows of two splits share, for a rollout problem", () => {
    const text = describeProblemReport({
      status: "planned", examples: 16, splits: { train: 8, val: 4, test: 4 }, shapes: {}, files: [],
      leakage: { duplicates: { "train-val": 0 }, sharedFrames: { "train-val": 0, "val-test": 0 }, warnings: [] },
    });
    expect(text).toContain('frames shared across splits {"train-val":0,"val-test":0}');
  });
});
