// Application directories on the control-plane side: AUTOSIM_APP_DIR parsing, `--app`, provenance,
// the content digest of a directory, metric display files and sandbox roots.
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, realpathSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import {
  APP_DIR_ENV, applicationContentSha256, applicationDirs, applicationDisplays, applicationHiddenRoots,
  applyAppOption, directoryProvenance, registerSeedApplications, resetApplicationDisplays,
} from "./application.js";
import { SeedFile } from "../protocol/seed.js";

const tmp = (): string => realpathSync(mkdtempSync(join(tmpdir(), "app-dir-")));

function makeApp(root: string, display?: unknown): string {
  const app = join(root, "autosim");
  mkdirSync(join(app, "metrics"), { recursive: true });
  writeFileSync(join(app, "__init__.py"), "NAME = 'x'\n");
  if (display !== undefined) writeFileSync(join(app, "metrics", "fx.json"), JSON.stringify(display));
  return app;
}

let saved: string | undefined;
beforeEach(() => { saved = process.env[APP_DIR_ENV]; resetApplicationDisplays(); registerSeedApplications([]); });
afterEach(() => {
  if (saved === undefined) delete process.env[APP_DIR_ENV]; else process.env[APP_DIR_ENV] = saved;
  resetApplicationDisplays();
  registerSeedApplications([]);
});

describe("application directories", () => {
  it("splits AUTOSIM_APP_DIR on the path delimiter, resolves and de-duplicates", () => {
    const a = tmp(), b = tmp();
    expect(applicationDirs({ [APP_DIR_ENV]: [a, b, a, ""].join(delimiter) })).toEqual([a, b]);
    expect(applicationDirs({})).toEqual([]);
  });

  it("--app exports the directories and refuses a disagreeing AUTOSIM_APP_DIR or a non-application", () => {
    const app = makeApp(tmp());
    const env: NodeJS.ProcessEnv = {};
    expect(applyAppOption([app], env)).toEqual([app]);
    expect(env[APP_DIR_ENV]).toBe(app);
    expect(applyAppOption([app], env)).toEqual([app]);
    expect(() => applyAppOption([makeApp(tmp())], env)).toThrow(/disagrees/);
    expect(() => applyAppOption([tmp()], {})).toThrow(/no __init__.py/);
  });

  it("computes a content digest that is path ordered and skips caches", () => {
    const dir = tmp();
    mkdirSync(join(dir, "b"));
    mkdirSync(join(dir, "__pycache__"));
    writeFileSync(join(dir, "a.txt"), "alpha\n");
    writeFileSync(join(dir, "b.txt"), "beta\n");
    writeFileSync(join(dir, "b", "c.txt"), "gamma\n");
    writeFileSync(join(dir, "__pycache__", "x.pyc"), "skip");
    writeFileSync(join(dir, ".DS_Store"), "skip");
    expect(applicationContentSha256(dir)).toBe("2c315475166857accc33378fdcb65cc19d939470e9cd4f23ee3694d9f188b63e");
  });

  it("records repository, commit and dirty state, ignoring interpreter caches", () => {
    const repo = tmp();
    const app = makeApp(repo);
    const outside = directoryProvenance(app);
    expect([outside.repository, outside.gitCommit, outside.gitDirty]).toEqual([null, null, null]);
    const git = (...args: string[]) => execFileSync("git", ["-C", repo, "-c", "user.email=t@example.com", "-c", "user.name=t", ...args]);
    git("init", "-q");
    git("add", "-A");
    git("commit", "-q", "-m", "init");
    mkdirSync(join(app, "__pycache__"));
    writeFileSync(join(app, "__pycache__", "x.pyc"), "cache");
    const clean = directoryProvenance(app);
    expect(clean.repository).toBe(repo);
    expect(clean.gitCommit).toMatch(/^[0-9a-f]{40}$/);
    expect(clean.gitDirty).toBe(false);
    writeFileSync(join(app, "__init__.py"), "NAME = 'changed'\n");
    expect(directoryProvenance(app).gitDirty).toBe(true);
  });

  it("hides each directory, its repository and the seed's data roots from agents", () => {
    const repo = tmp();
    const app = makeApp(repo);
    const data = tmp();
    execFileSync("git", ["init", "-q", repo]);
    expect(applicationHiddenRoots({})).toEqual([]);
    registerSeedApplications([{ dataRoots: [data, join(data, "missing")] }]);
    try {
      expect(applicationHiddenRoots({ [APP_DIR_ENV]: app })).toEqual([app, repo, data]);
      expect(applicationHiddenRoots({})).toEqual([data]);
    } finally {
      registerSeedApplications([]);
    }
  });
});

describe("metric display files", () => {
  it("reads every display of every directory, with the kind from the file name", () => {
    const app = makeApp(tmp(), { keys: ["valFxError"], prompt: { facet: "fx {valFxError}" } });
    const [d] = applicationDisplays({ [APP_DIR_ENV]: app });
    expect(d).toMatchObject({ kind: "fx", keys: ["valFxError"], format: ".2f" });
    expect(d!.prompt.facet).toBe("fx {valFxError}");
    expect(applicationDisplays({})).toEqual([]);
  });

  it("refuses held-out or malformed metric names", () => {
    const app = makeApp(tmp(), { keys: ["testFxError"] });
    expect(() => applicationDisplays({ [APP_DIR_ENV]: app })).toThrow(/not a metric display file/);
  });

  it("adds the problem-defined metrics to the keys, with a label from their definition", () => {
    const app = makeApp(tmp(), {
      metrics: [
        { name: "valRmse", builtin: true, description: "RMSE", direction: "lower" },
        { name: "valDropletTrackError", description: "Mean distance between droplet centres", unit: "px",
          direction: "lower", function: "droplet_track_error" },
      ],
      penalties: { dynamics: false },
    });
    const [d] = applicationDisplays({ [APP_DIR_ENV]: app });
    expect(d!.keys).toEqual(["valDropletTrackError"]);
    expect(d!.labels.valDropletTrackError).toBe("Mean distance between droplet centres (lower is better, px)");
    expect(d!.penalties).toEqual({ dynamics: false, variance: true });
    expect(d!.prompt.lines).toEqual([
      "Problem metrics on the validation cases (reported measurements):",
      { text: "- Mean distance between droplet centres (lower is better, px): {valDropletTrackError:.4g}", optional: true },
    ]);
    expect(d!.prompt.bests).toEqual([{ key: "valDropletTrackError", direction: "min",
      label: "lowest Mean distance between droplet centres (validation)" }]);
    expect(d!.metrics.map((m) => [m.name, m.aggregate])).toEqual([
      ["valRmse", "mean"], ["valDropletTrackError", "mean"]]);
  });

  it("keeps listed keys and labels first and refuses a file with neither keys nor metrics", () => {
    const app = makeApp(tmp(), {
      keys: ["valFxError"], labels: { valFxTrack: "own label" },
      metrics: [{ name: "valFxTrack", function: "track" }, { name: "valFxError", function: "err" }],
    });
    const [d] = applicationDisplays({ [APP_DIR_ENV]: app });
    expect(d!.keys).toEqual(["valFxError", "valFxTrack"]);
    expect(d!.labels.valFxTrack).toBe("own label");
    expect(d!.prompt.lines[1]).toEqual({ text: "- own label: {valFxTrack:.4g}", optional: true });
    expect(d!.penalties).toEqual({ dynamics: true, variance: true });
    const titled = makeApp(tmp(), {
      schema: "autosim-metrics/1", primary: "valRmse",
      metrics: [{ name: "valFxTrack", title: "Track error", unit: "px", function: "track", definition: "def track(...)" }],
    });
    expect(applicationDisplays({ [APP_DIR_ENV]: titled })[0]!.labels.valFxTrack).toBe("Track error (lower is better, px)");
    resetApplicationDisplays();
    expect(SeedFile.parse({ applications: [{ name: "a", dir: "/a", metricDefinitions: { ds: {
      kind: "fx", penalties: { dynamics: false, variance: true },
      metrics: [{ name: "valFxTrack", unit: "px", direction: "lower" }] } } }] })
      .applications![0]!.metricDefinitions!.ds!.metrics[0]).toMatchObject({ unit: "px", direction: "lower", title: "" });
    // RMSE only: no reported key, the penalties still apply.
    const rmseOnly = makeApp(tmp(), { metrics: [{ name: "valRmse", builtin: true }],
      penalties: { variance: false } });
    resetApplicationDisplays();
    // An entry with a key of the earlier format is refused with the key's name.
    const removed = makeApp(tmp(), { metrics: [{ name: "valFxTrack", function: "track", enabled: true }] });
    expect(() => applicationDisplays({ [APP_DIR_ENV]: removed })).toThrow(/key 'enabled' was removed.*delete it/);
    expect(applicationDisplays({ [APP_DIR_ENV]: rmseOnly })[0]).toMatchObject({ keys: [], penalties: { dynamics: true, variance: false } });
    resetApplicationDisplays();
    const empty = makeApp(tmp(), { labels: {} });
    expect(() => applicationDisplays({ [APP_DIR_ENV]: empty })).toThrow(/lists `keys` or `metrics`/);
    const bad = makeApp(tmp(), { keys: ["valFx"], penalties: { spectral: false } });
    expect(() => applicationDisplays({ [APP_DIR_ENV]: bad })).toThrow(/not a metric display file/);
  });
});

