import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { describeProblemReport, problemNew } from "./problem.js";

/** The interpreter of the data plane in the test environment (tests that need it skip without it). */
const python = process.env.AUTOSIM_EVAL_PYTHON;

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

  it.skipIf(!python)("prints the warning and the fix of the data plane for a generic field name", () => {
    const data = join(dir, "data.npz");
    const made = spawnSync(python!, ["-c", "import numpy as np, sys; r = np.random.default_rng(0); " +
      "np.savez(sys.argv[1], y=r.normal(size=(8, 24, 6)))", data], { encoding: "utf8" });
    expect(made.status, made.stderr).toBe(0);
    const draft = join(dir, "draft.json");
    writeFileSync(draft, JSON.stringify({
      schema: "autosim-problem/1", id: "generic_name", fields: { y: {} }, dt: 0.1,
      windows: { input: 2, horizon: 4 }, split: { rule: "trajectory", seed: 0, fractions: { val: 0.25, test: 0.25 } },
    }));
    const report = problemNew({ data, draft, out: join(dir, "app"), check: true });
    expect(report.status).toBe("planned");
    expect(report.warnings).toHaveLength(1);
    const text = describeProblemReport(report);
    expect(text).toContain("warning: generic field names y (one character, a number, or a placeholder");
    expect(text).toContain("\n  fix: name each field after the quantity it holds (for example sea_surface_temperature)");
    expect(existsSync(join(dir, "app"))).toBe(false);
  }, 60_000);
});

describe("describeProblemReport", () => {
  it("prints the frames that windows of two splits share, for a rollout problem", () => {
    const text = describeProblemReport({
      status: "planned", examples: 16, splits: { train: 8, val: 4, test: 4 }, shapes: {}, files: [],
      leakage: { duplicates: { "train-val": 0 }, sharedFrames: { "train-val": 0, "val-test": 0 }, warnings: [] },
    });
    expect(text).toContain('frames shared across splits {"train-val":0,"val-test":0}');
  });

  it("prints each warning with its fix before the next command, and nothing without warnings", () => {
    const base = { status: "written" as const, examples: 16, splits: { train: 8 }, shapes: {}, files: [], next: "autosim run" };
    const text = describeProblemReport({ ...base, warnings: [{ message: "generic field names y", fix: "name each field" }] });
    expect(text.trimEnd().split("\n").slice(-3)).toEqual(
      ["warning: generic field names y", "  fix: name each field", "next: autosim run"]);
    expect(describeProblemReport({ ...base, warnings: [] })).not.toContain("warning:");
  });

  it("uses examples and prints subsets for a predict draft", () => {
    const text = describeProblemReport({
      status: "planned", examples: 20, splits: { train: 12, val: 4, test: 4 },
      subsets: { early: 6, late: 6 }, shapes: { forcing: [2], response: [1] },
      draft: { id: "oscillator", protocol: "predict" },
      leakage: { duplicates: { "train-val": 0 }, warnings: [] }, files: ["app/__init__.py"],
    });
    expect(text).toContain("planned: 20 examples; splits");
    expect(text).toContain('; subsets {"early":6,"late":6}');
    expect(text).toContain('identical examples across splits {"train-val":0}');
  });
});
