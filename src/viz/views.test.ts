import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, describe, expect, it, vi } from "vitest";

import { agentBundleMounts } from "../analysis/agentSandbox.js";
import type { KB } from "../kb/store.js";
import type { IterationLog } from "../loop/types.js";
import { readViewsManifest, rerunViews, runViewsFor, versionLabel, viewHooks, viewModuleFor } from "./views.js";

const PY = process.env.AUTOSIM_EVAL_PYTHON;

function appWith(views: Record<string, string>): string {
  const app = mkdtempSync(join(tmpdir(), "autosim-views-app-"));
  mkdirSync(join(app, "views"));
  for (const [name, text] of Object.entries(views)) writeFileSync(join(app, "views", name), text);
  return app;
}

/** A staged rollout as the evaluator writes it (two cases, fields a and b). */
function stageRollout(runDir: string, versionId: string): string {
  const path = join(runDir, "rollouts", `${versionId}@abcd1234.npz`);
  mkdirSync(join(runDir, "rollouts"), { recursive: true });
  execFileSync(PY!, ["-c", [
    "import sys, numpy as np",
    "t = np.ones((5, 3, 4, 2))",
    "np.savez_compressed(sys.argv[1], n_samples=np.int64(2), truth_0=t, pred_0=t * 1.1, truth_1=t, pred_1=t * 0.9,",
    "  dt=np.ones(2), finite_steps=np.array([5, 5]), field_names=np.array(['a', 'b'], dtype=object))",
  ].join("\n"), path]);
  return path;
}

const GOOD = [
  "def view_mean(data, out):",
  "    \"\"\"Mean of the prediction.\"\"\"",
  "    (out / 'mean.txt').write_text(str(round(data.cases[0].pred.mean(), 3)) + ' ' + data.label)",
  "    return 'one number'",
  "",
  "def view_broken(data, out):",
  "    raise KeyError('pressure')",
  "",
].join("\n");

const fakeKb = (sims: Record<string, Record<string, number>> = {}): KB => ({
  getSimulation: (id: string) => (id in sims ? { id, metrics: sims[id] } : null),
}) as unknown as KB;

const log = (over: Partial<IterationLog>): IterationLog => ({
  iteration: 0, datasetId: "toy", agent: "a", simulationId: "toy-v1", admitted: true, ran: true,
  tier: "execution", valRmse: 0.1, superseded: [], analysisId: null, preflightRepairs: 0, message: "admitted",
  ...over,
} as IterationLog);

afterEach(() => vi.restoreAllMocks());

describe("view modules", () => {
  it("are found by dataset id in the first application directory that has one, with the viewer module", () => {
    const a = appWith({ "other.py": "" });
    const b = appWith({ "toy.py": GOOD, "toy.js": "export function render(host, ctx) {}\n" });
    expect(viewModuleFor("toy", [a, b])).toEqual({
      datasetId: "toy", appDir: b, path: join(b, "views", "toy.py"), viewer: join(b, "views", "toy.js"),
    });
    expect(viewModuleFor("toy", [a])).toBeNull();
  });

  it("give no loop hook when no dataset of the run has one", () => {
    const a = appWith({ "other.py": GOOD });
    expect(viewHooks({ kb: fakeKb(), runDir: a, rolloutDir: a, datasetIds: ["toy"], dirs: [a] })).toBeUndefined();
  });

  it("say once per view file that they do not run under an evaluator that stages no rollout", () => {
    const a = appWith({ "toy.py": GOOD });
    const warn = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    const hook = viewHooks({ kb: fakeKb(), runDir: a, rolloutDir: a, datasetIds: ["toy", "other"], evaluator: "stub", dirs: [a] });
    const lines = warn.mock.calls.map(([l]) => String(l));
    warn.mockRestore();
    expect(hook).toBeUndefined();
    expect(lines).toEqual([`[views] toy: ${join(a, "views", "toy.py")} is not checked and will not run: views read the ` +
      "rollouts that the Python evaluator stages, and this run uses --eval stub\n"]);
  });

  it("name a version V<n> for readers", () => {
    expect(versionLabel("plankton_patches-v12")).toBe("V12");
    expect(versionLabel("plankton_patches-s001")).toBe("V1");
  });

  it("stay out of every agent namespace", () => {
    const bundle = mkdtempSync(join(tmpdir(), "autosim-views-bundle-"));
    mkdirSync(join(bundle, "views", "toy-v1"), { recursive: true });
    const { args, hidden } = agentBundleMounts(bundle);
    expect(hidden).toContain(join(bundle, "views"));
    expect(args.join(" ")).toContain(`--tmpfs ${join(bundle, "views")}`);
  });
});

describe.skipIf(!PY)("views of a run", () => {
  it("run after an admitted version, record every view in the manifest and warn about a failed one", async () => {
    const app = appWith({ "toy.py": GOOD, "toy.js": "export function render(host, ctx) {}\n" });
    const runDir = mkdtempSync(join(tmpdir(), "autosim-views-run-"));
    stageRollout(runDir, "toy-v1");
    const lines: string[] = [];
    const warn = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    const hook = viewHooks({
      kb: fakeKb({ "toy-v1": { valRmse: 0.1 } }), runDir, rolloutDir: join(runDir, "rollouts"), datasetIds: ["toy"],
      dirs: [app], write: (l) => lines.push(l),
    })!;
    await hook.afterIteration(log({ admitted: false, simulationId: "toy-v1" }));
    expect(existsSync(join(runDir, "views"))).toBe(false);
    await hook.afterIteration(log({}));
    const warnings = warn.mock.calls.map(([l]) => String(l));
    warn.mockRestore();
    expect(warnings.join("")).toMatch(/\[views\] warning: V1 \(toy-v1\): view broken failed: KeyError: 'pressure'/);
    expect(lines.join("")).toMatch(/^\[views\] V1: 1 of 2 view\(s\), 1 file\(s\); views \d+\.\d s \(views\/toy-v1\/\)\n$/);
    expect(readFileSync(join(runDir, "views", "toy-v1", "mean", "mean.txt"), "utf8")).toBe("1.1 V1");
    const manifest = readViewsManifest(runDir);
    expect(manifest.datasets.toy).toMatchObject({
      source: join(app, "views", "toy.py"), viewer: "toy.js",
      views: [{ name: "mean", title: "Mean of the prediction." }, { name: "broken", title: "broken" }],
    });
    expect(readFileSync(join(runDir, "views", "toy.js"), "utf8")).toContain("render(host, ctx)");
    const v1 = manifest.versions["toy-v1"]!;
    expect(v1).toMatchObject({ datasetId: "toy", label: "V1", rollout: "rollouts/toy-v1@abcd1234.npz", error: null });
    expect(v1.views[0]).toMatchObject({ name: "mean", caption: "one number", error: null,
      files: [{ path: "toy-v1/mean/mean.txt", kind: "data" }] });
    expect(v1.views[1]!.error).toMatch(/^KeyError: 'pressure'/);
  });

  it("record a version without a staged rollout, and a module that fails at run time, without throwing", async () => {
    const app = appWith({ "toy.py": GOOD });
    const runDir = mkdtempSync(join(tmpdir(), "autosim-views-run-"));
    const mod = viewModuleFor("toy", [app])!;
    const [none] = await runViewsFor(runDir, mod, [{ id: "toy-v1", rollout: null, metrics: {} }]);
    expect(none!.error).toMatch(/no staged rollout/);
    stageRollout(runDir, "toy-v2");
    writeFileSync(mod.path, "import not_a_module_xyz\n");
    const [broken] = await runViewsFor(runDir, mod, [{ id: "toy-v2", rollout: join(runDir, "rollouts", "toy-v2@abcd1234.npz"), metrics: {} }]);
    expect(broken!.error).toMatch(/import failed: ModuleNotFoundError/);
    expect(Object.keys(readViewsManifest(runDir).versions)).toEqual(["toy-v1", "toy-v2"]);
  });

  it("run again on a finished run for the stored versions of datasets with a module", async () => {
    const app = appWith({ "toy.py": GOOD });
    const runDir = mkdtempSync(join(tmpdir(), "autosim-views-run-"));
    stageRollout(runDir, "toy-v1");
    vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    const { versions, skipped } = await rerunViews(runDir, [
      { id: "toy-v1", datasetId: "toy", metrics: {} }, { id: "other-v1", datasetId: "other", metrics: {} },
    ], { dirs: [app] });
    expect(skipped).toEqual(["other"]);
    expect(versions.map((v) => [v.id, v.views.map((x) => x.name)])).toEqual([["toy-v1", ["mean", "broken"]]]);
  });
});
