// `--previous-kb`: the copy includes records still in the source's `-wal` file (a run that
// was cancelled keeps its whole KB there), refuses a copy without simulations of the run's datasets,
// and a continued run builds on the copied versions from its first iteration.
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { KB } from "../../kb/store.js";
import { copyKbFile } from "../../kb/readOnly.js";
import { RunSpec } from "../../protocol/runspec.js";
import { StubEvalClient } from "../../eval/stub.js";
import { runDiscovery } from "../../loop/discovery.js";
import type { AnalysisContext, AnalysisMethod } from "../../analysis/method.js";
import type { SelectionMethod, SelectionOutput } from "../../analysis/iterationCalls.js";
import { copyPreviousKb, previousKbEmptyMessage, previousKbSimulationCount } from "./run.js";

const codes = [
  "def rollout(w, s, dt, n):\n    return w\n",
  "import math\ndef rollout(w, s, dt, n):\n    return w * math.exp(-1.0)\n",
  "def rollout(w, s, dt, n):\n    return -w\n",
  "def rollout(w, s, dt, n):\n    return w + w\n",
  "def rollout(w, s, dt, n):\n    return w * 3.0\n",
];

function scripted() {
  const generation: AnalysisContext[] = [];
  const method: AnalysisMethod = {
    name: "scripted",
    async run(ctx) {
      generation.push(ctx);
      return {
        candidate: { runCode: codes[generation.length - 1] ?? codes[0]!, language: "python", tags: ["v"], notes: "" },
        comparedSimulationIds: [], findings: "", parents: [], 
      };
    },
  };
  const selector: SelectionMethod = {
    name: "scripted-selection",
    async select(input): Promise<SelectionOutput> {
      return {
        parentId: input.tree.at(-1)?.id ?? null, description: null, selection: "entry",
        call: { prompt: "P", provenance: {}, tokens: null, durationMs: 1, failure: null },
      };
    },
  };
  return { generation, method, selector };
}

const spec = (iterations: number, previousKb?: string) => RunSpec.parse({
  id: "x", datasets: [{ id: "d" }], agent: "a", iterations,
  ...(previousKb ? { previousKb } : {}),
});

const sha = (path: string): string => createHash("sha256").update(readFileSync(path)).digest("hex");

describe("a previous KB whose records are only in its -wal file", () => {
  it("continues with its versions and exploration marks", async () => {
    const live = mkdtempSync(join(tmpdir(), "prevkb-live-"));
    const cancelled = mkdtempSync(join(tmpdir(), "prevkb-cancelled-"));
    const next = mkdtempSync(join(tmpdir(), "prevkb-next-"));
    const kb = new KB(join(live, "kb.sqlite"));
    kb.addDataset({ id: "d", description: "seeded" });
    const first = scripted();
    await runDiscovery({ kb, evalClient: new StubEvalClient(), method: first.method, selector: first.selector }, spec(3));
    // A cancelled run: the three files as they are while the writer still holds the KB open.
    for (const f of ["kb.sqlite", "kb.sqlite-wal", "kb.sqlite-shm"]) {
      if (existsSync(join(live, f))) copyFileSync(join(live, f), join(cancelled, f));
    }
    kb.close();
    const source = join(cancelled, "kb.sqlite");
    expect(existsSync(`${source}-wal`)).toBe(true);
    // The defect: the main file alone holds none of the run's simulations.
    const mainOnly = mkdtempSync(join(tmpdir(), "prevkb-mainonly-"));
    copyFileSync(source, join(mainOnly, "kb.sqlite"));
    expect(previousKbSimulationCount(join(mainOnly, "kb.sqlite"), ["d"])).toBe(0);

    const before = sha(source);
    const dest = join(next, "kb.sqlite");
    copyPreviousKb(spec(2, source), dest);
    expect(sha(source)).toBe(before); // the source file is not written
    expect(existsSync(`${source}-wal`)).toBe(true);

    const cont = new KB(dest);
    expect(cont.listSimulations({ datasetId: "d" })).toHaveLength(3);
    expect(cont.listExplorationMarks({ datasetId: "d" })).toHaveLength(3);

    const second = scripted();
    await runDiscovery({ kb: cont, evalClient: new StubEvalClient(), method: second.method, selector: second.selector }, spec(2, source));
    expect(second.generation.every((c) => c.bestSimulation !== null)).toBe(true);
    const marks = cont.listExplorationMarks({ datasetId: "d" });
    expect(marks).toHaveLength(5);
    expect(marks.slice(3).every((m) => m.parentId !== null)).toBe(true);
    expect(marks.filter((m) => m.changeKind === "root")).toHaveLength(1);
    cont.close();
  });

  it("refuses a previous KB without simulations of the run's datasets", () => {
    const dir = mkdtempSync(join(tmpdir(), "prevkb-empty-"));
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.addDataset({ id: "d", description: "seeded" });
    kb.close();
    const dest = join(mkdtempSync(join(tmpdir(), "prevkb-dest-")), "kb.sqlite");
    expect(() => copyPreviousKb(spec(2, join(dir, "kb.sqlite")), dest))
      .toThrow(previousKbEmptyMessage(join(dir, "kb.sqlite"), ["d"]));
  });

  it("refuses to copy a KB onto itself", () => {
    const dir = mkdtempSync(join(tmpdir(), "prevkb-self-"));
    const kb = new KB(join(dir, "kb.sqlite"));
    kb.close();
    expect(() => copyKbFile(join(dir, "kb.sqlite"), join(dir, "kb.sqlite"))).toThrow(/onto itself/);
  });
});

describe("the selection call at a dataset's first iteration", () => {
  const counting = () => {
    const calls: number[] = [];
    const s = scripted();
    const selector: SelectionMethod = { ...s.selector, async select(input) { calls.push(input.iteration); return s.selector.select(input); } };
    return { ...s, selector, calls };
  };
  const incremental = (datasets: string[], continuation?: "previous_kb") => RunSpec.parse({
    id: "x", datasets: datasets.map((id) => ({ id })), agent: "a", iterations: 2,
    ...(continuation ? { previousKb: "/unused/kb.sqlite" } : {}),
  });

  it("is skipped in a fresh referenced run: the seeded reference is not a simulation", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d", description: "seeded", references: [{ code: "def rollout(w, s, dt, n):\n    return w\n", source: "ref" }] });
    expect(kb.listSimulations({ datasetId: "d" })).toHaveLength(0);
    const run = counting();
    await runDiscovery({ kb, evalClient: new StubEvalClient(), method: run.method, selector: run.selector }, incremental(["d"]));
    expect(run.calls).toEqual([1]);
    expect(run.generation[0]!.bestSimulation).toBeNull();
  });

  it("is skipped at the second listing of a dataset unless the run continues a previous KB", async () => {
    const plain = new KB(":memory:");
    plain.addDataset({ id: "d", description: "seeded" });
    const a = counting();
    await runDiscovery({ kb: plain, evalClient: new StubEvalClient(), method: a.method, selector: a.selector }, incremental(["d", "d"]));
    expect(a.calls).toHaveLength(2); // iteration 1 of each listing
    expect(a.generation[2]!.bestSimulation).toBeNull(); // the second listing starts a root, as before

    const cont = new KB(":memory:");
    cont.addDataset({ id: "d", description: "seeded" });
    const b = counting();
    await runDiscovery({ kb: cont, evalClient: new StubEvalClient(), method: b.method, selector: b.selector }, incremental(["d", "d"], "previous_kb"));
    expect(b.calls).toHaveLength(3); // the second listing's first iteration selects too
    expect(b.generation[2]!.bestSimulation).not.toBeNull();
  });
});
