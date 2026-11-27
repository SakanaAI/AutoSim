// `autosim run --app <dir>` without `--seed` generates the seed of the application directory into the
// run directory, so a run of an installed package needs no path into the package's Python sources.
import { existsSync, mkdtempSync, readFileSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, afterEach, describe, expect, it } from "vitest";

import { KB } from "../../kb/store.js";
import { packageRoot } from "../../util/pythonPlane.js";
import { runCommand } from "./run.js";

const python = process.env.AUTOSIM_EVAL_PYTHON;
const template = join(packageRoot(), "examples", "application-template", "autosim");
const dirs: string[] = [];
const tmp = (): string => { const d = realpathSync(mkdtempSync(join(tmpdir(), "app-seed-"))); dirs.push(d); return d; };
const savedApp = process.env.AUTOSIM_APP_DIR;
afterEach(() => { if (savedApp === undefined) delete process.env.AUTOSIM_APP_DIR; else process.env.AUTOSIM_APP_DIR = savedApp; });
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });

describe("run --app without --seed", () => {
  it.skipIf(!python)("writes application-seed.json beside the KB and seeds the application dataset", async () => {
    const run = tmp();
    await runCommand({
      kb: join(run, "kb.sqlite"), app: [template], datasets: "app_template_toy", agent: "a", iterations: 1,
      eval: "stub", analysis: "stub", quiet: true,
    } as never);
    const seedPath = join(run, "application-seed.json");
    expect(existsSync(seedPath)).toBe(true);
    const seed = JSON.parse(readFileSync(seedPath, "utf8")) as { datasets: { id: string }[] };
    expect(seed.datasets.map((d) => d.id)).toContain("app_template_toy");
    const runJson = JSON.parse(readFileSync(join(run, "run.json"), "utf8"));
    expect(runJson.seed.path).toBe(seedPath);
    const kb = new KB(join(run, "kb.sqlite"));
    try {
      expect(kb.listDatasets().map((d) => d.id)).toContain("app_template_toy");
    } finally {
      kb.close();
    }
  }, 120_000);
});
