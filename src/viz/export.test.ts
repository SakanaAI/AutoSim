import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { KB } from "../kb/store.js";
import { parseRunViewV1 } from "../protocol/runView.js";
import { exportRunView, uncappedSummary, writeRunViewAtomic } from "./export.js";

const hash = (path: string) => createHash("sha256").update(readFileSync(path)).digest("hex");
const sqliteState = (dir: string) => Object.fromEntries(
  readdirSync(dir)
    .filter((name) => name === "kb.sqlite" || name === "kb.sqlite-wal" || name === "kb.sqlite-shm")
    .sort()
    .map((name) => [name, hash(join(dir, name))]),
);

describe("run-view export", () => {
  it("preserves graph/meta decisions and presentation-safe detail", () => {
    const dir = mkdtempSync(join(tmpdir(), "run-view-export-"));
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "ds", role: "probe", description: "fixture", fieldNames: ["a", "b"] });
    kb.addSimulation({ id: "frozen", datasetId: "ds", metrics: { valRmse: 0.01, objectiveScore: 0.01, valDynamicsPenalty: 1 }, runCode: "frozen" });
    kb.addSimulation({ id: "moving", datasetId: "ds", metrics: { valRmse: 0.02, objectiveScore: 0.02, valDynamicsPenalty: 0.2 }, runCode: "moving", createdByAnalysisId: "a1" });
    kb.addAnalysis({ id: "a1", datasetId: "ds", producedSimulationId: "moving", findings: "moves" });
    kb.addJournalEntry({ datasetId: "ds", iteration: 1, datasetIteration: 1, kind: "selection", parentId: "frozen", text: "build on the frozen root" });
    kb.close();
    writeFileSync(join(dir, "run.json"), JSON.stringify({ runId: "r1", startedAt: "2026-07-16T00:00:00.000Z", git: { sha: "abc" } }));
    mkdirSync(join(dir, "viz"));
    writeFileSync(join(dir, "viz", "moving.mp4"), "media");
    writeFileSync(join(dir, "viz", "unrelated.png"), "not contract media");

    const view = exportRunView(dir, { generatedAt: "2026-07-16T00:00:00.000Z" });
    expect(parseRunViewV1(view)).toEqual(view);
    expect(view.datasets[0]?.bestId).toBe("frozen"); // no gate stored in this KB: the plain argmin
    // The development journal reaches the run view as the dataset's notes text.
    expect(view.datasets[0]?.notes).toBe("- [iteration 1 selection, parent frozen] build on the frozen root");
    expect(view.simulations.find((m) => m.id === "moving")?.findings).toBe("moves");
    expect(view.media.map((m) => m.path)).toEqual(["viz/moving.mp4"]);
    expect(view.media[0]?.simulationId).toBe("moving");
    expect(JSON.stringify(view)).not.toContain("accessCode");
  });

  it("exports evaluation-call text, ordered validation metrics, display names and clip captions", () => {
    const dir = mkdtempSync(join(tmpdir(), "run-view-evaluation-"));
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "shear_ds", fieldNames: ["tracer", "pressure"] });
    kb.addSimulation({ id: "shear_ds-s001", datasetId: "shear_ds", notes: "legacy note", runCode: "a",
      metrics: { trainRmse: 0.3, valRmse: 0.2, "valRmsePerChannel::pressure": 0.1, "valRmsePerChannel::tracer": 0.4, valSpectralPenalty: 0.05 } });
    kb.addSimulation({ id: "shear_ds-s002", datasetId: "shear_ds", notes: "hand-written", runCode: "b", metrics: { valRmse: 0.1 } });
    kb.close();
    writeFileSync(join(dir, "run.json"), JSON.stringify({ runId: "r2" }));
    // The reader's name comes from the application that registered the dataset (`display_name`).
    writeFileSync(join(dir, "seed.json"), JSON.stringify({ applications: [{ displayNames: { shear_ds: "Shear flow" } }] }));
    writeFileSync(join(dir, "trace.jsonl"), [
      JSON.stringify({ iteration: 0, ts: "2026-08-24T04:34:43.202Z", agent: "agent-x", simulationId: "shear_ds-s001", summary: { text: "Spectral solver, $u_t = \\nu u_{xx}$.", target: "simulation" } }),
      JSON.stringify({ iteration: 1, ts: "2026-08-24T05:00:00.000Z", agent: "agent-x", simulationId: null, summary: { text: "tried: explicit Euler", target: "datasetNotes" } }),
      "not json",
    ].join("\n"));
    mkdirSync(join(dir, "viz"));
    for (const i of [0, 1, 2]) writeFileSync(join(dir, "viz", `shear_ds-s001.${i}.mp4`), "media");

    const view = exportRunView(dir, { generatedAt: "2026-08-24T00:00:00.000Z" });
    expect(parseRunViewV1(view)).toEqual(view);
    expect(view.datasets[0]?.displayName).toBe("Shear flow");
    const first = view.simulations.find((m) => m.id === "shear_ds-s001")!;
    expect(first.evaluation).toEqual({ text: "Spectral solver, $u_t = \\nu u_{xx}$.", format: "markdown",
      author: "agent-x", createdAt: "2026-08-24T04:34:43.202Z", source: "evaluation-call" });
    expect(first.notes).toBe("legacy note");
    expect(first.validationMetrics?.map((m) => m.key)).toEqual(
      ["valRmse", "valRmsePerChannel::tracer", "valRmsePerChannel::pressure", "trainRmse", "valSpectralPenalty"]);
    expect(first.validationMetrics?.[1]).toMatchObject({ label: "Validation RMSE, tracer", field: "tracer", value: 0.4, better: "lower" });
    expect(view.producer.contractRevision).toBe(3);
    // A note that the evaluation call did not write is never promoted into `evaluation`.
    expect(view.simulations.find((m) => m.id === "shear_ds-s002")?.evaluation).toBeUndefined();
    expect(view.media.map((m) => m.caption)).toEqual(
      ["Validation trajectory 1 of 3", "Validation trajectory 2 of 3", "Validation trajectory 3 of 3"]);
  });

  it("restores an evaluation text the loop capped, only when the attempt reply extends it", () => {
    expect(uncappedSummary("short and whole.", "short and whole. more")).toBe("short and whole.");
    expect(uncappedSummary("Spectral solver keeps tangenti…", "Spectral solver keeps tangential flux.")).toBe(
      "Spectral solver keeps tangential flux.");
    expect(uncappedSummary("Spectral solver keeps tangenti…", "```markdown\nSpectral solver keeps tangential flux.\n```"))
      .toBe("Spectral solver keeps tangential flux.");
    expect(uncappedSummary("Spectral solver keeps tangenti…", "ds_alias solver keeps tangential flux.")).toBe(
      "Spectral solver keeps tangenti…");
    expect(uncappedSummary("Spectral solver keeps tangenti…", undefined)).toBe("Spectral solver keeps tangenti…");

    const dir = mkdtempSync(join(tmpdir(), "run-view-uncapped-"));
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "ds", fieldNames: ["a"] });
    kb.addSimulation({ id: "ds-s001", datasetId: "ds", runCode: "a", metrics: { valRmse: 0.1 } });
    kb.close();
    writeFileSync(join(dir, "run.json"), JSON.stringify({ runId: "r3" }));
    writeFileSync(join(dir, "trace.jsonl"), JSON.stringify({ simulationId: "ds-s001", summary: { text: "Keeps tangenti…", target: "simulation" } }));
    mkdirSync(join(dir, "attempts", "a1"), { recursive: true });
    writeFileSync(join(dir, "attempts", "a1", "event.json"), JSON.stringify({ simulationId: "ds-s001" }));
    writeFileSync(join(dir, "attempts", "a1", "reply_summary.md"), "Keeps tangential flux.\n");
    const view = exportRunView(dir, { generatedAt: "2026-08-24T00:00:00.000Z" });
    expect(view.simulations[0]?.evaluation?.text).toBe("Keeps tangential flux.");
  });

  it("does not change source hashes or create source WAL/SHM sidecars", () => {
    const dir = mkdtempSync(join(tmpdir(), "run-view-immutable-"));
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "ds" });
    kb.close();
    const before = sqliteState(dir);
    const beforeNames = readdirSync(dir).sort();

    exportRunView(dir, { generatedAt: "2026-07-16T00:00:00.000Z" });

    expect(sqliteState(dir)).toEqual(before);
    expect(readdirSync(dir).sort()).toEqual(beforeNames);
  });

  it("reads committed WAL state from an isolated copy without touching source sidecars", () => {
    const dir = mkdtempSync(join(tmpdir(), "run-view-wal-"));
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "wal-dataset" });
    kb.addSimulation({ id: "wal-sim", datasetId: "wal-dataset", runCode: "x" });
    expect(existsSync(join(dir, "kb.sqlite-wal"))).toBe(true);
    const before = sqliteState(dir);

    const view = exportRunView(dir, { generatedAt: "2026-07-16T00:00:00.000Z" });

    expect(view.simulations.map((m) => m.id)).toContain("wal-sim");
    expect(sqliteState(dir)).toEqual(before);
    kb.close();
  });

  it("migrates supported legacy layouts only inside the isolated copy", () => {
    const dir = mkdtempSync(join(tmpdir(), "run-view-legacy-"));
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "legacy" });
    kb.db.exec("ALTER TABLE datasets DROP COLUMN staticFieldNames");
    kb.db.exec("ALTER TABLE datasets DROP COLUMN fieldNames");
    kb.db.exec("ALTER TABLE datasets DROP COLUMN refs");
    kb.db.exec("ALTER TABLE datasets DROP COLUMN rubric");
    kb.db.exec("ALTER TABLE datasets DROP COLUMN maxHorizon");
    kb.close();
    const before = sqliteState(dir);

    const view = exportRunView(dir, { generatedAt: "2026-07-16T00:00:00.000Z" });

    expect(view.datasets[0]).toMatchObject({ id: "legacy", fieldNames: [], staticFieldNames: [] });
    expect(sqliteState(dir)).toEqual(before);
  });

  it("writes validated snapshots atomically", () => {
    const fixture = parseRunViewV1(JSON.parse(readFileSync(join(process.cwd(), "fixtures", "run-view-v1-current.json"), "utf8")));
    const dir = mkdtempSync(join(tmpdir(), "run-view-write-"));
    const out = join(dir, "run-view.json");
    writeRunViewAtomic(fixture, out);
    expect(parseRunViewV1(JSON.parse(readFileSync(out, "utf8"))).producer.experimentId).toBe("fixture-run");
    expect(readdirSync(dir)).toEqual(["run-view.json"]);
  });
});

describe("run-view export with application display names", () => {
  it("names an application dataset from the bundle's seed", () => {
    const dir = mkdtempSync(join(tmpdir(), "run-view-appname-"));
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "app_ds", role: "probe", description: "fixture", fieldNames: ["a"] });
    kb.close();
    writeFileSync(join(dir, "run.json"), JSON.stringify({ runId: "r1", startedAt: "2026-10-01T00:00:00.000Z" }));
    writeFileSync(join(dir, "seed.json"), JSON.stringify({ datasets: [], applications: [
      { name: "x", dir: "/apps/x/autosim", displayNames: { app_ds: "Application dataset" } }] }));
    const view = exportRunView(dir, { generatedAt: "2026-10-01T00:00:00.000Z" });
    expect(view.datasets.find((d) => d.id === "app_ds")?.displayName).toBe("Application dataset");
  });
});
