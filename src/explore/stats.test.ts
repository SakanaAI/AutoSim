import { mkdtempSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync, existsSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { loadRunInputs } from "./readers.js";
import { computeExploreStats, type RunInput, type VersionInput } from "./stats.js";

const { DatabaseSync } = createRequire(import.meta.url)("node:sqlite") as typeof import("node:sqlite");

const SRC_A = "import numpy as np\n\ndef rollout(w, s, dt, n):\n    return np.stack([w[-1] * 0.5] * n)\n";
const SRC_B = SRC_A.replace("0.5", "0.6");
const SRC_C = "import numpy as np\n\ndef fit(train):\n    return 'ok'\n\ndef rollout(w, s, dt, n):\n    x = w[-1]\n    return np.stack([x * np.exp(-0.1 * k) for k in range(n)])\n";

function v(id: string, order: number, parentId: string | null, valRmse: number, extra: Partial<VersionInput> = {}): VersionInput {
  return {
    id, order, admitted: true, parentId, language: "python", source: SRC_A,
    metrics: { valRmse, valOther: valRmse * 2 },
    fit: { defined: null, executed: null, mutated: null }, recordedChangeKind: null, ...extra,
  };
}

function run(versions: VersionInput[], has: Partial<RunInput["has"]> = {}): RunInput {
  return { datasetId: "d", sources: ["test"], versions, has: { rejectedAttempts: true, fitExecution: false, ...has } };
}

describe("computeExploreStats", () => {
  // s1 -> s2 (parameter-only, within 1%), s1 -> s3 (structural, improves), s3 -> s4 (repeat of s3),
  // rejected attempt r5 from s3.
  const versions = [
    v("s1", 0, null, 1.0),
    v("s2", 1, "s1", 0.995, { source: SRC_B }),
    v("s3", 2, "s1", 0.5, { source: SRC_C }),
    v("s4", 3, "s3", 0.5, { source: SRC_C.replace("'ok'", "'fine'") }),
    { ...v("r5", 4, "s3", 0.7, { source: SRC_A }), admitted: false, metrics: {} },
  ];

  it("measures lineage shape and parent choice", () => {
    const s = computeExploreStats(run(versions));
    expect(s.attempts).toBe(5);
    expect(s.admitted).toBe(4);
    expect(s.lineage.roots).toBe(1);
    expect(s.lineage.maxDepth).toBe(2);
    expect(s.lineage.branchPoints).toBe(1);
    expect(s.lineage.maxChildren).toBe(2);
    expect(s.lineage.leaves).toBe(2);
    expect(s.lineage.attemptsWithParent).toBe(4);
    expect(s.lineage.distinctParents).toBe(2);
    // newest at the time: s2 has s1 (newest), s3 has s1 (newest is s2), s4 has s3 (newest), r5 s3 (newest is s4)
    expect(s.lineage.parentIsNewest).toBeCloseTo(2 / 4);
    // leader at the time: s1, s2 (0.995 < 1) -> s3 chose s1 (not leader); s4 and r5 chose s3 (leader)
    expect(s.lineage.parentIsLeader).toBeCloseTo(3 / 4);
    expect(s.objectiveKey).toBe("valRmse");
  });

  it("classifies change kinds of admitted children and of all attempts", () => {
    const s = computeExploreStats(run(versions));
    expect(s.changeKinds.admitted).toMatchObject({ n: 3, identical: 0, parameterOnly: 2, structural: 1, missingSource: 0 });
    expect(s.changeKinds.all).toMatchObject({ n: 4, structural: 2 });
    expect(s.changeKinds.admitted.structuralMedianTokens).toBeGreaterThan(10);
  });

  it("computes the kind with the gate's function and lists a recorded kind that differs", () => {
    const rec = versions.map((x) => (x.id === "s2" ? { ...x, recordedChangeKind: "structural" as const } : x));
    const s = computeExploreStats(run(rec));
    expect(s.changeKinds.admitted).toMatchObject({ parameterOnly: 2, structural: 1, recorded: 0, computed: 3 });
    expect(s.changeKinds.admitted.recordedDisagreements).toEqual([{ id: "s2", recorded: "structural", computed: "parameter_only" }]);
    expect(s.changeKinds.admitted.byVersion.s2).toBe("parameter_only");
  });

  it("uses the recorded kind when a source is missing", () => {
    const rec = versions.map((x) => (x.id === "s2" ? { ...x, source: null, recordedChangeKind: "structural" as const, recordedFitOnly: true } : x));
    const s = computeExploreStats(run(rec));
    expect(s.changeKinds.admitted).toMatchObject({ recorded: 1, fitOnly: 1 });
    expect(s.changeKinds.admitted.byVersion.s2).toBe("fit_only");
    expect(s.changeKinds.admitted.recordedDisagreements).toEqual([]);
  });

  it("measures metric movement along parent edges", () => {
    const s = computeExploreStats(run(versions));
    const rmse = s.metricMovement.primary.find((m) => m.key === "valRmse")!;
    expect(rmse.n).toBe(3);
    expect(rmse.withinBand).toBeCloseTo(2 / 3);
    expect(rmse.improves).toBeCloseTo(1 / 3);
    expect(s.metricMovement.other.map((m) => m.key)).toEqual(["valOther"]);
  });

  it("counts repeated outcomes by validation metric vector", () => {
    const s = computeExploreStats(run(versions));
    expect(s.repeats.byMetricVector).toMatchObject({ n: 4, repeats: 1, distinct: 3 });
  });

  it("reports fit definition from the source and leaves execution null without a trace", () => {
    const s = computeExploreStats(run(versions));
    expect(s.fit.defines).toBe(2);
    expect(s.fit.executed).toBeNull();
    expect(s.nullReasons["fit.executed"]).toMatch(/fit execution/);
    const traced = versions.map((x) => ({ ...x, fit: { defined: x.source!.includes("def fit"), executed: x.source!.includes("def fit"), mutated: x.id === "s3" ? true : x.id === "s4" ? false : null } }));
    const t = computeExploreStats(run(traced, { fitExecution: true }));
    expect(t.fit).toMatchObject({ defines: 2, executed: 2, effective: 1, inert: 1, unknown: 0 });
  });

  it("returns null with a reason when the inputs lack rejected attempts", () => {
    const s = computeExploreStats(run(versions.filter((x) => x.admitted), { rejectedAttempts: false }));
    expect(s.changeKinds.all).toBeNull();
    expect(s.nullReasons["changeKinds.all"]).toBeDefined();
  });

  it("reads a changed digest as a changed state", () => {
    const withFit = versions.map((x, k) => ({
      ...x, fit: { defined: true, executed: true, mutated: k === 2 ? null : true, ...(k === 3 ? { fromDigest: true } : {}) },
    }));
    const s = computeExploreStats(run(withFit, { fitExecution: true }));
    expect(s.fit).toMatchObject({ executed: 5, effective: 4, unknown: 1, fromDigest: 1 });
  });

  it("adds the goal metrics to the primary movement with their direction", () => {
    const withGoal = versions.map((x, k) => ({ ...x, metrics: { ...x.metrics, valGoalSkill: [0.5, 0.6, 0.4, 0.4, 0][k]! } }));
    const s = computeExploreStats({ ...run(withGoal), goalMetrics: [{ name: "valGoalSkill", direction: "higher" }] });
    const g = s.metricMovement.primary.find((m) => m.key === "valGoalSkill")!;
    expect(g).toMatchObject({ n: 3, goalDirection: "higher" });
    // s2 0.6 vs 0.5 (up), s3 0.4 vs 0.5 (down), s4 0.4 vs 0.4 (within)
    expect(g.improves).toBeCloseTo(1 / 3);
    expect(s.metricMovement.other.map((m) => m.key)).not.toContain("valGoalSkill");
    const none = computeExploreStats({ ...run(withGoal), goalMetrics: [{ name: "valGoalSkill", direction: "none" }] });
    const n = none.metricMovement.primary.find((m) => m.key === "valGoalSkill")!;
    expect(n).toMatchObject({ goalDirection: "none", withinBand: 1 / 3 });
    expect(n.improves).toBeUndefined();
  });
});

describe("loadRunInputs", () => {
  const dirs: string[] = [];
  afterEach(() => {
    for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
  });
  const tmp = (): string => {
    const d = mkdtempSync(join(tmpdir(), "explore-"));
    dirs.push(d);
    return d;
  };

  it("reads a KB read-only, with the trace and attempts directory", () => {
    const dir = tmp();
    const kb = join(dir, "kb.sqlite");
    const db = new DatabaseSync(kb);
    // The columns the reader selects, written without the KB class so the file has no -wal.
    db.exec("CREATE TABLE simulations (id TEXT PRIMARY KEY, datasetId TEXT, runCode TEXT, language TEXT NOT NULL DEFAULT 'python', metrics TEXT, status TEXT, createdAt TEXT)");
    db.exec("CREATE TABLE lineage (childId TEXT, parentId TEXT, PRIMARY KEY (childId, parentId))");
    const ins = db.prepare("INSERT INTO simulations (id, datasetId, runCode, metrics, status, createdAt) VALUES (?, ?, ?, ?, 'active', ?)");
    ins.run("d-s001", "d", SRC_A, JSON.stringify({ valRmse: 1.0 }), "2026-07-01T00:00:00Z");
    ins.run("d-s002", "d", SRC_B, JSON.stringify({ valRmse: 0.9 }), "2026-07-01T00:01:00Z");
    db.prepare("INSERT INTO lineage VALUES ('d-s002', 'd-s001')").run();
    db.close();
    const events = [
      { attemptId: "a1", iteration: 0, datasetId: "d", simulationId: "d-s001", decision: { admitted: true }, eval: { fitDefined: false, fitExecuted: false, fitMutatedState: null, valRmse: 1.0 } },
      { attemptId: "a2", iteration: 1, datasetId: "d", simulationId: "d-s002", selection: { parentId: "d-s001" }, decision: { admitted: true }, eval: { fitDefined: false, fitExecuted: false, valRmse: 0.9 } },
      { attemptId: "a3", iteration: 2, datasetId: "d", simulationId: "d-s003", proposal: { parentSimulationIds: ["d-s002"] }, decision: { admitted: false }, eval: { valRmse: 3 } },
    ];
    writeFileSync(join(dir, "trace.jsonl"), events.map((e) => JSON.stringify(e)).join("\n") + "\n");
    mkdirSync(join(dir, "attempts", "a3"), { recursive: true });
    writeFileSync(join(dir, "attempts", "a3", "candidate.py"), SRC_C);
    const before = readFileSync(kb);
    const mtime = statSync(kb).mtimeMs;

    const [r] = loadRunInputs({ kb });
    expect(r!.sources).toEqual(["kb", "trace", "attempts"]);
    expect(r!.versions.map((x) => [x.id, x.admitted, x.parentId])).toEqual([
      ["d-s001", true, null], ["d-s002", true, "d-s001"], ["a3", false, "d-s002"],
    ]);
    expect(r!.versions[0]!.language).toBe("python");
    expect(r!.versions[2]!.source).toBe(SRC_C);
    expect(r!.has).toMatchObject({ rejectedAttempts: true, fitExecution: true });
    const s = computeExploreStats(r!);
    expect(s.changeKinds.admitted).toMatchObject({ n: 1, parameterOnly: 1 });
    expect(s.changeKinds.all).toMatchObject({ n: 2, structural: 1 });
    expect(readFileSync(kb).equals(before)).toBe(true);
    expect(statSync(kb).mtimeMs).toBe(mtime);
    expect(existsSync(kb + "-wal")).toBe(false);
  });

  it("reads a KB without a trace as admitted versions only", () => {
    const dir = tmp();
    const kb = join(dir, "kb.sqlite");
    const db = new DatabaseSync(kb);
    db.exec("CREATE TABLE simulations (id TEXT PRIMARY KEY, datasetId TEXT, runCode TEXT, language TEXT, metrics TEXT, createdAt TEXT)");
    db.prepare("INSERT INTO simulations VALUES ('d-s001', 'd', ?, 'julia', '{}', '2026-11-15')").run("x = 1\n");
    db.close();
    const [r] = loadRunInputs({ kb });
    expect(r!.has).toMatchObject({ rejectedAttempts: false, fitExecution: false });
    expect(r!.versions[0]).toMatchObject({ language: "julia" });
  });

  it("reads the loop's own exploration records from the trace and exploration_marks", () => {
    const dir = tmp();
    const kb = join(dir, "kb.sqlite");
    const db = new DatabaseSync(kb);
    db.exec("CREATE TABLE simulations (id TEXT PRIMARY KEY, datasetId TEXT, runCode TEXT, language TEXT, metrics TEXT, createdAt TEXT)");
    db.exec("CREATE TABLE lineage (childId TEXT, parentId TEXT, PRIMARY KEY (childId, parentId))");
    db.exec("CREATE TABLE exploration_marks (attemptId TEXT PRIMARY KEY, datasetId TEXT, simulationId TEXT, parentId TEXT, iteration INTEGER, changeKind TEXT, fitEffect TEXT, createdAt TEXT)");
    db.prepare("INSERT INTO simulations VALUES ('d-s001', 'd', ?, 'python', '{\"valRmse\": 1}', '1')").run(SRC_A);
    db.prepare("INSERT INTO simulations VALUES ('d-s002', 'd', ?, 'python', '{\"valRmse\": 1}', '2')").run(SRC_C);
    db.prepare("INSERT INTO lineage VALUES ('d-s002', 'd-s001')").run();
    const mark = db.prepare("INSERT INTO exploration_marks VALUES (?, 'd', ?, ?, ?, ?, ?, 'now')");
    db.exec("CREATE TABLE kb_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)");
    db.prepare("INSERT INTO kb_meta VALUES ('autosim.goal.d', ?)").run(JSON.stringify({ metrics: [{ name: "valGoalA", direction: "higher" }] }));
    mark.run("a1", "d-s001", null, 0, "root", "none");
    mark.run("a2", "d-s002", "d-s001", 1, "structural", "inert");
    db.close();
    const events = [
      { attemptId: "a1", datasetId: "d", simulationId: "d-s001", decision: { admitted: true }, eval: {}, exploration: { changeKind: "root", fitEffect: "none" } },
      { attemptId: "a2", datasetId: "d", simulationId: "d-s002", selection: { parentId: "d-s001" }, decision: { admitted: true }, eval: { fitDefined: true, fitExecuted: true, fitMutatedState: false }, exploration: { changeKind: "fit_only", fitEffect: "inert" } },
    ];
    writeFileSync(join(dir, "trace.jsonl"), events.map((e) => JSON.stringify(e)).join("\n") + "\n");
    const input = loadRunInputs({ kb })[0]!;
    expect(input.goalMetrics).toEqual([{ name: "valGoalA", direction: "higher" }]);
    const s = computeExploreStats(input);
    // Both sources are present, so the kind is computed with the gate's function; the trace's
    // fit_only (a structural change with the flag) is read and differs.
    expect(s.changeKinds.admitted).toMatchObject({ n: 1, recorded: 0, computed: 1 });
    expect(s.changeKinds.admitted.recordedDisagreements).toEqual([{ id: "d-s002", recorded: "fit_only", computed: s.changeKinds.admitted.byVersion["d-s002"] }]);
    expect(s.fit.effects).toEqual({ none: 1, inert: 1 });
  });

  it("reads a changed digest in the trace as a changed state", () => {
    const dir = tmp();
    const ev = (id: string, it: number, parent: string | null, extra: Record<string, unknown>) => ({
      attemptId: id, iteration: it, datasetId: "d", simulationId: `d-${id}`, decision: { admitted: true },
      ...(parent ? { selection: { parentId: parent } } : {}), ...extra,
    });
    const events = [
      ev("a1", 0, null, { eval: { fitDefined: true, fitExecuted: true, fitMutatedState: null, fitStateDigestBefore: "aa", fitStateDigestAfter: "bb" } }),
      ev("a2", 1, "d-a1", { eval: { fitDefined: true, fitExecuted: true, fitMutatedState: null, fitStateDigestBefore: "aa", fitStateDigestAfter: "aa" } }),
    ];
    writeFileSync(join(dir, "trace.jsonl"), events.map((e) => JSON.stringify(e)).join("\n") + "\n");
    const s = computeExploreStats(loadRunInputs({ bundle: dir })[0]!);
    expect(s.fit).toMatchObject({ executed: 2, effective: 1, unknown: 1, fromDigest: 1 });
  });

});
