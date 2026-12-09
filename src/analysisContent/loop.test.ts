// Analysis-content generation in a stub run: written by default via the write-up call (in `run`
// and in `init` + `iter`), skipped with `--no-analysis-content`, and backfilled by `autosim analyze`.
import { afterEach, describe, expect, it, vi } from "vitest";
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { initCommand, iterCommand, runCommand, type RunCmdOpts } from "../cli/commands/run.js";
import { analyzeCommand } from "../cli/commands/analyze.js";
import { KB } from "../kb/store.js";
import { checkStoredMapping } from "./format.js";
import { agentBundleMounts } from "../analysis/agentSandbox.js";

const OPTS = (kb: string, extra: Partial<RunCmdOpts> = {}): RunCmdOpts => ({
  kb, datasets: "d1", agent: "a", iterations: 3,
  eval: "stub", analysis: "stub", quiet: true, ...extra,
});
const VOLATILE = new Set(["attemptId", "ts", "timingMs", "callUsage"]);
const traceOf = (dir: string) => readFileSync(join(dir, "trace.jsonl"), "utf8").trim().split("\n")
  .map((line) => Object.fromEntries(Object.entries(JSON.parse(line) as Record<string, unknown>).filter(([k]) => !VOLATILE.has(k))));
/** The trace without the sizes of the write-up call's prompt and reply, which grow by the content
 *  sections when analysis content is enabled. */
const searchTraceOf = (dir: string) => traceOf(dir).map((e) => {
  const aux = e.auxCalls as { summary?: Record<string, unknown> } | undefined;
  if (!aux?.summary) return e;
  const { promptBytes: _p, replyBytes: _r, ...summary } = aux.summary;
  return { ...e, auxCalls: { ...aux, summary } };
});
const simsOf = (kbPath: string) => {
  const kb = new KB(kbPath);
  try {
    return kb.listSimulations({}).map((s) => ({ id: s.id, runCode: s.runCode, metrics: s.metrics, notes: s.notes }));
  } finally { kb.close(); }
};
const metricsOf = (dir: string) => JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8")) as Record<string, unknown>;

describe("analysis-content in a run", () => {
  const savedExitCode = process.exitCode;
  const roots: string[] = [];
  const tmp = () => { const r = mkdtempSync(join(tmpdir(), "autosim-content-run-")); roots.push(r); return r; };
  afterEach(() => {
    process.exitCode = savedExitCode;
    vi.restoreAllMocks();
    for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true });
  });
  const quiet = () => {
    vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    vi.spyOn(process.stderr, "write").mockImplementation(() => true);
  };

  it("writes valid content via the write-up call by default, skips it with analysisContent=false, and keeps search outputs", async () => {
    const on = tmp();
    const off = tmp();
    quiet();
    await runCommand(OPTS(join(on, "kb.sqlite")));
    await runCommand(OPTS(join(off, "kb.sqlite"), { analysisContent: false }));
    expect(searchTraceOf(on)).toEqual(searchTraceOf(off));
    expect(simsOf(join(on, "kb.sqlite"))).toEqual(simsOf(join(off, "kb.sqlite")));
    const [mOn, mOff] = [metricsOf(on), metricsOf(off)];
    for (const key of ["iterations", "admitted", "rejected", "status", "perDataset"]) expect(mOn[key]).toEqual(mOff[key]);
    expect(existsSync(join(off, "analysis-content"))).toBe(false);
    expect(mOff).not.toHaveProperty("analysisContentUsage");

    const content = join(on, "analysis-content");
    const sims = simsOf(join(on, "kb.sqlite"));
    expect(sims.length).toBeGreaterThan(0);
    expect(readdirSync(join(content, "mappings")).sort()).toEqual(sims.map((s) => `${s.id}.json`).sort());
    for (const s of sims) {
      const mapping = JSON.parse(readFileSync(join(content, "mappings", `${s.id}.json`), "utf8"));
      expect(checkStoredMapping(mapping, s.runCode)).toEqual([]);
    }
    expect(JSON.parse(readFileSync(join(content, "parameters.json"), "utf8")).versions).toHaveLength(sims.length);
    // The run summary has no heading: one sentence on the best version, then one line per version.
    expect(readFileSync(join(content, "discoveries.md"), "utf8")).toMatch(/^The best version so far is V\d+;[^\n]*\n\n- V1: \*\*/);
    expect(JSON.parse(readFileSync(join(content, "provenance.json"), "utf8"))).toMatchObject({ generatedBy: "stub", run: on.split("/").pop() });
    // Three calls per iteration: every mapping and discoveries text came from the write-up call.
    const usage = mOn.analysisContentUsage as { calls: number; fromWriteup: Record<string, number> };
    expect(usage).toMatchObject({ calls: 0, failedCalls: 0, fromWriteup: { mapped: sims.length, failed: 0, discoveriesFailed: 0 } });
    expect(usage.fromWriteup.discoveriesWritten).toBeGreaterThan(0);
    expect(JSON.parse(readFileSync(join(content, "provenance.json"), "utf8")).discoveries).toMatchObject({ origin: "writeup" });
    expect(readFileSync(join(on, "summary.md"), "utf8")).toContain("analysis-content:");
    // The search's agent calls cannot read the directory.
    expect(agentBundleMounts(on).hidden).toContain(content);
  });

  it("names each iteration's content line as the progress lines do, counted from 1 within the dataset", async () => {
    const dir = tmp();
    const lines: string[] = [];
    vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    vi.spyOn(process.stderr, "write").mockImplementation((chunk: string | Uint8Array) => { lines.push(String(chunk)); return true; });
    await runCommand(OPTS(join(dir, "kb.sqlite"), { quiet: false }));
    const content = lines.join("").split("\n").filter((l) => l.startsWith("[content]"));
    expect(content.map((l) => l.split(":")[0])).toEqual(["[content] [1/3] d1", "[content] [2/3] d1", "[content] [3/3] d1"]);
    // The discoveries file names the iteration after which it was written, counted from 1.
    expect(readFileSync(join(dir, "analysis-content", "discoveries.md"), "utf8")).not.toContain("after iteration 0 ");
  });

  it("runs in init + iter, and `analyze` on the finished KB makes no call", async () => {
    const root = tmp();
    quiet();
    await initCommand(OPTS(join(root, "kb.sqlite")));
    expect(existsSync(join(root, "analysis-content"))).toBe(false);
    for (let k = 0; k < 3; k++) await iterCommand({ kb: join(root, "kb.sqlite"), quiet: true });
    const sims = simsOf(join(root, "kb.sqlite"));
    expect(readdirSync(join(root, "analysis-content", "mappings"))).toHaveLength(sims.length);
    const writes: string[] = [];
    vi.mocked(process.stdout.write).mockImplementation((chunk) => { writes.push(String(chunk)); return true; });
    await analyzeCommand({ kb: join(root, "kb.sqlite"), analysis: "stub", quiet: true });
    const report = JSON.parse(writes.join(""));
    expect(report).toMatchObject({ mapped: [], calls: 0, discoveries: "unchanged" });
  });

  it("backfills a run made with --no-analysis-content", async () => {
    const root = tmp();
    quiet();
    await runCommand(OPTS(join(root, "kb.sqlite"), { analysisContent: false }));
    expect(existsSync(join(root, "analysis-content"))).toBe(false);
    await analyzeCommand({ kb: root, analysis: "stub", quiet: true });
    expect(process.exitCode ?? 0).toBe(0);
    expect(readdirSync(join(root, "analysis-content", "mappings"))).toHaveLength(simsOf(join(root, "kb.sqlite")).length);
    expect(readFileSync(join(root, "analysis-content", "discoveries.md"), "utf8")).toMatch(/^The best version so far is V\d+;/);
  });
});
