// `--previous-kb` after the application files changed: the continuation refreshes the dataset's
// definition, re-scores the earlier versions under the current metrics, and refuses changed data.
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { createRequire } from "node:module";
import { join } from "node:path";
import { afterAll, afterEach, describe, expect, it, vi } from "vitest";

import { KB } from "../../kb/store.js";
import type { EvalClient } from "../../eval/client.js";
import type { EvalRequest, EvalResponse } from "../../protocol/evalProtocol.js";
import { RunSpec } from "../../protocol/runspec.js";
import { SeedFile } from "../../protocol/seed.js";
import { packageRoot } from "../../util/pythonPlane.js";
import {
  CONTINUATIONS_META, continuationDataChangedMessage, continuationLine, dataFingerprint, definitionMetaKey, refreshContinuedDatasets,
  rescoreEarlierVersions, rescoredMetrics,
} from "./continuation.js";
import { runCommand } from "./run.js";

const dirs: string[] = [];
const tmp = (): string => { const d = realpathSync(mkdtempSync(join(tmpdir(), "kb-continue-"))); dirs.push(d); return d; };
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });

const spec = (): RunSpec => RunSpec.parse({ id: "t", agent: "a", datasets: [{ id: "d", role: "probe" }], iterations: 1, previousKb: "/x/kb.sqlite" });

function storedKb(): KB {
  const kb = new KB(join(tmp(), "kb.sqlite"));
  kb.addDataset({
    id: "d", accessCode: "load('d')", description: "the selection call's restatement", fieldNames: ["u"],
    rubric: { components: ["old"], cheatSignatures: [], notes: "" },
    references: [{ code: "old()", source: "", notes: "" }], promptContract: null,
  });
  return kb;
}

const seedOf = (over: Record<string, unknown> = {}): SeedFile => SeedFile.parse({
  datasets: [{
    id: "d", accessCode: "load('d')", description: "the user's description", fieldNames: ["u"],
    rubric: { components: ["old"] }, references: [{ runCode: "old()" }], ...over,
  }],
});

describe("refreshContinuedDatasets", () => {
  it("replaces the description, rubric, references and contract that changed in the application files", () => {
    const kb = storedKb();
    const previous = seedOf({ description: "the earlier description" });
    const current = seedOf({
      description: "the edited description", rubric: { components: ["new"] },
      references: [{ runCode: "new()" }], promptContract: "## Contract\nnew",
    });
    const [r] = refreshContinuedDatasets(kb, current, spec(), previous);
    expect(r!.refreshed).toEqual(["description", "rubric", "references", "interface contract"]);
    const d = kb.getDataset("d")!;
    expect(d.description).toBe("the edited description");
    expect(d.rubric?.components).toEqual(["new"]);
    expect(d.references.map((x) => x.code)).toEqual(["new()"]);
    expect(d.promptContract).toBe("## Contract\nnew");
    kb.close();
  });

  it("keeps the selection call's restatement when the description file did not change", () => {
    const kb = storedKb();
    const [r] = refreshContinuedDatasets(kb, seedOf(), spec(), seedOf());
    expect(r!.refreshed).toEqual([]);
    expect(kb.getDataset("d")!.description).toBe("the selection call's restatement");
    kb.close();
  });

  it.each([
    [{ accessCode: "load('other')" }, /access code/],
    [{ fieldNames: ["u", "v"] }, /fields u -> u,v/],
    [{ maxHorizon: 9 }, /horizon ceiling/],
  ])("refuses a continuation whose data changed (%o)", (over, why) => {
    const kb = storedKb();
    expect(() => refreshContinuedDatasets(kb, seedOf(over), spec(), null)).toThrow(why);
    expect(() => refreshContinuedDatasets(kb, seedOf(over), spec(), null)).toThrow(/previous_kb: the data of d changed/);
    expect(kb.getDataset("d")!.description).toBe("the selection call's restatement");
    kb.close();
  });
});

const response = (over: Partial<EvalResponse>): EvalResponse => ({
  ran: true, finite: true, shapeOk: true, valRmse: 0.5, objectiveScore: null, valForecastSkill: null, ...over,
}) as unknown as EvalResponse;

describe("refreshContinuedDatasets and the split manifest", () => {
  it("refuses a continuation whose data file or split changed since the recorded run", () => {
    const kb = storedKb();
    const app = tmp();
    mkdirSync(join(app, "data", "d"), { recursive: true });
    const manifest = (split: string) => writeFileSync(join(app, "data", "d", "split_manifest.json"),
      JSON.stringify({ data: { sha256: "abc" }, splitSha256: split }));
    const seed = SeedFile.parse({ ...seedOf(), applications: [{ name: "app", dir: app, datasets: ["d"] }] });
    manifest("s1");
    kb.setMeta(definitionMetaKey("d"), JSON.stringify({ description: null, metrics: "m", goal: null, data: dataFingerprint(seed, "d") }));
    expect(() => refreshContinuedDatasets(kb, seed, spec(), null)).not.toThrow();
    manifest("s2");
    expect(() => refreshContinuedDatasets(kb, seed, spec(), null)).toThrow(/data file or split/);
    kb.close();
  });
});

describe("rescoredMetrics", () => {
  it("takes the current validation metrics and objective, clears undefined metrics", () => {
    const { patch, clear } = rescoredMetrics(response({
      valRmse: 0.4, objectiveScore: 0.2, valForecastSkill: { valSkill: 0.9, valGone: null },
    }));
    expect(patch).toEqual({ valRmse: 0.4, objectiveScore: 0.2, valSkill: 0.9 });
    expect(clear).toEqual(["valGone"]);
  });

  it("clears an earlier objective when the current definition has none", () => {
    expect(rescoredMetrics(response({ valRmse: 0.4 })).clear).toContain("objectiveScore");
  });

  it("gives a version that no longer runs the sentinel objective", () => {
    expect(rescoredMetrics(response({ ran: false, valRmse: null })).patch.objectiveScore).toBe(1e6);
  });
});

describe("rescoreEarlierVersions", () => {
  it("re-scores every earlier version, so the reported version follows the current objective", async () => {
    const kb = storedKb();
    // Under the earlier objective s1 is best; the current objective prefers s2.
    kb.addSimulation({ id: "d-s1", datasetId: "d", mcTier: "execution", metrics: { valRmse: 0.1, objectiveScore: 0.1, valOld: 3 } });
    kb.addSimulation({ id: "d-s2", datasetId: "d", mcTier: "execution", metrics: { valRmse: 0.3, objectiveScore: 0.3, valOld: 4 } });
    expect(kb.bestSimulation("d")!.id).toBe("d-s1");
    const seen: EvalRequest[] = [];
    const evalClient: EvalClient = {
      evaluate: async (req: EvalRequest) => {
        seen.push(req);
        return response({
          valRmse: req.simulationId === "d-s1" ? 0.1 : 0.3,
          objectiveScore: req.simulationId === "d-s1" ? 0.8 : 0.2,
          valForecastSkill: { valNew: req.simulationId === "d-s1" ? 1 : 2 },
        });
      },
    } as unknown as EvalClient;
    const r = await rescoreEarlierVersions(kb, evalClient, spec(), "d", ["valOld"]);
    expect(r).toEqual({ rescored: 2, failed: 0 });
    expect(seen.every((q) => q.splits.includes("val") && q.objective === "application" && !q.feedback)).toBe(true);
    expect(kb.getSimulation("d-s1")!.metrics).toEqual({ valRmse: 0.1, objectiveScore: 0.8, valNew: 1 });
    expect(kb.bestSimulation("d")!.id).toBe("d-s2");
    kb.close();
  });
});

describe("continuationLine", () => {
  it("says what was refreshed and how many earlier versions were re-scored", () => {
    expect(continuationLine({ datasetId: "flu_us", appDir: "apps/flu_us", refreshed: ["description"] },
      ["goal", "metrics"], { rescored: 7, failed: 0 }))
      .toBe("previous_kb: refreshed definition of flu_us from apps/flu_us (description, goal, metrics); 7 earlier versions re-scored");
    expect(continuationLine({ datasetId: "d", appDir: "", refreshed: [] }, [], null))
      .toBe("previous_kb: definition of d unchanged; earlier versions keep their scores");
  });

  it("names the data change in the refusal", () => {
    expect(continuationDataChangedMessage("d", ["static fields"])).toMatch(/without --previous-kb/);
  });
});

// End to end through `autosim run --app` with the stub agent and evaluator: a first run, edits of
// the application files, and the continuation.
const python = process.env.AUTOSIM_EVAL_PYTHON;
const template = join(packageRoot(), "examples", "damped-wave", "autosim");
const savedApp = process.env.AUTOSIM_APP_DIR;
afterEach(() => { if (savedApp === undefined) delete process.env.AUTOSIM_APP_DIR; else process.env.AUTOSIM_APP_DIR = savedApp; });

async function run(app: string, kb: string, previousKb?: string, init = false): Promise<string> {
  const lines: string[] = [];
  const err = vi.spyOn(process.stderr, "write").mockImplementation((s: string | Uint8Array) => { lines.push(String(s)); return true; });
  try {
    await runCommand({
      kb, app: [app], datasets: "damped_wave", agent: "a", iterations: 1, eval: "stub", analysis: "stub",
      quiet: true, ...(previousKb ? { previousKb } : {}),
    } as never, init ? { kind: "init" } : undefined);
  } finally {
    err.mockRestore();
  }
  return lines.join("");
}

describe("run --app --previous-kb after the application files changed", () => {
  it.skipIf(!python)("refreshes the description and metrics and re-scores the earlier versions", async () => {
    const root = tmp();
    const app = join(root, "app");
    cpSync(template, app, { recursive: true });
    const first = join(root, "first", "kb.sqlite");
    await run(app, first);

    // Unchanged application files: the continuation goes on as before.
    const same = await run(app, join(root, "same", "kb.sqlite"), first);
    expect(same).toContain("previous_kb: definition of damped_wave");
    expect(same).toContain("unchanged; earlier versions keep their scores");
    const runJson = (kb: string) => JSON.parse(readFileSync(join(kb, "..", "run.json"), "utf8")) as Record<string, any>;
    // Without a declared metric or an objective, viewers show valRmse; the first run has no continuation.
    expect(runJson(first).defaultMetrics).toEqual({ damped_wave: { metric: "valRmse", source: "valRmse" } });
    expect(runJson(first).continuation).toBeUndefined();
    expect(runJson(join(root, "same", "kb.sqlite")).continuation.datasets[0]).toMatchObject({
      datasetId: "damped_wave", fromIteration: 1, refreshed: [], rescored: null,
    });

    writeFileSync(join(app, "descriptions", "damped_wave.md"), "An edited statement of the wave problem.\n");
    mkdirSync(join(app, "goals"));
    writeFileSync(join(app, "goals", "damped_wave.json"), JSON.stringify({
      question: "Is the wave field a rotation?", hypothesis: "u rotates at a fixed rate.", criteria: ["the phase advances linearly"],
    }));
    const metricsFile = join(app, "metrics", "damped_wave.json");
    const metrics = JSON.parse(readFileSync(metricsFile, "utf8")) as { metrics: { name: string }[]; defaultMetric?: string };
    metrics.metrics = metrics.metrics.filter((m) => m.name !== "valDampedWaveCorrLast");
    metrics.defaultMetric = "valDampedWaveCorrMean";
    writeFileSync(metricsFile, JSON.stringify(metrics, null, 1));
    const next = join(root, "next", "kb.sqlite");
    // `autosim init`: the continuation's starting KB, before an iteration's selection call restates it.
    const out = await run(app, next, first, true);
    expect(out).toMatch(/previous_kb: refreshed definition of damped_wave from \S+ \(description, goal, metrics\); 1 earlier versions re-scored/);
    const kb = new KB(next);
    try {
      expect(kb.getDataset("damped_wave")!.description?.trim()).toBe("An edited statement of the wave problem.");
      const sims = kb.listSimulations({ datasetId: "damped_wave" });
      expect(sims.length).toBe(1);
      expect(sims.every((s) => !("valDampedWaveCorrLast" in s.metrics))).toBe(true);
      expect(kb.getMeta("autosim.goal.damped_wave")).toContain("Is the wave field a rotation?");
      // The continuation event: where the new definition applies and what it changed, in run.json
      // and in the KB.
      const event = runJson(next).continuation;
      expect(event).toMatchObject({ schema: "autosim-continuation/1", previousKb: first });
      expect(event.datasets).toEqual([{
        datasetId: "damped_wave", fromIteration: 1, earlierVersions: [sims[0]!.id],
        refreshed: ["description", "goal", "metrics"],
        metricKeys: {
          previous: ["valDampedWaveCorrMean", "valDampedWaveCorrLast", "valDampedWaveAmpRatio"],
          current: ["valDampedWaveCorrMean", "valDampedWaveAmpRatio"],
        },
        goalMetricKeys: { previous: [], current: [] },
        defaultMetric: { previous: "valRmse", current: "valDampedWaveCorrMean" },
        rescored: { versions: 1, failed: 0 },
      }]);
      expect(JSON.parse(kb.getMeta(CONTINUATIONS_META)!)).toEqual([event]);
      expect(runJson(next).defaultMetrics).toEqual({ damped_wave: { metric: "valDampedWaveCorrMean", source: "declared" } });
    } finally {
      kb.close();
    }
  }, 180_000);

  it.skipIf(!python)("refuses a continuation whose data changed before writing the bundle", async () => {
    const root = tmp();
    const app = join(root, "app");
    cpSync(template, app, { recursive: true });
    const first = join(root, "first", "kb.sqlite");
    await run(app, first);
    const kb = new KB(first);
    const d = kb.getDataset("damped_wave")!;
    kb.close();
    // The earlier run had another field layout.
    const { DatabaseSync } = createRequire(import.meta.url)("node:sqlite") as typeof import("node:sqlite");
    const db = new DatabaseSync(first);
    db.prepare("UPDATE datasets SET fieldNames = ? WHERE id = ?").run(JSON.stringify([...d.fieldNames, "extra"]), d.id);
    db.close();
    const next = join(root, "next", "kb.sqlite");
    await expect(run(app, next, first)).rejects.toThrow(/previous_kb: the data of damped_wave changed/);
    expect(existsSync(join(root, "next", "run.json"))).toBe(false);
  }, 180_000);
});
