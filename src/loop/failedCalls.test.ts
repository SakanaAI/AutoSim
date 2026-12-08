// The failed-call stop (2 iterations): a run stops when that many iterations in a row ended with a
// failed agent call. Hermetic: stub evaluator, a fake agent whose calls fail on demand.

import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

import { initCommand, iterCommand, runCommand, type RunCmdOpts } from "../cli/commands/run.js";
import { KB } from "../kb/store.js";
import { FAILED_AGENT_CALLS_EXIT_CODE } from "./discovery.js";
import { WRITE_PROPOSAL_SH, rotationSeed } from "../fixtures/workbenchRun.js";

const roots: string[] = [];
const saved = { path: process.env.PATH, sandbox: process.env.AUTOSIM_AGENT_SANDBOX, exit: process.exitCode,
  mode: process.env.AUTOSIM_TEST_FAIL, dir: process.env.AUTOSIM_TEST_DIR };
afterEach(() => {
  vi.restoreAllMocks();
  process.env.PATH = saved.path;
  process.exitCode = saved.exit;
  for (const [k, v] of [["AUTOSIM_AGENT_SANDBOX", saved.sandbox], ["AUTOSIM_TEST_FAIL", saved.mode], ["AUTOSIM_TEST_DIR", saved.dir]] as const) {
    if (v === undefined) delete process.env[k]; else process.env[k] = v;
  }
  for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true });
});

/** `AUTOSIM_TEST_FAIL=<kind>:<from>[:<to>]`: calls of that kind number <from> to <to> (default: all later
 *  ones) fail; a failing generation call prints nothing and exits 1, a failing write-up prints nothing. */
function setup(): string {
  const root = mkdtempSync(join(tmpdir(), "autosim-failed-calls-"));
  roots.push(root);
  const bin = join(root, "bin");
  mkdirSync(bin);
  writeFileSync(join(bin, "flakyagent"), [
    "#!/bin/sh",
    'kind="${AUTOSIM_INTERNAL_AGENT_CALL:-generation}"',
    'n=$(cat "$AUTOSIM_TEST_DIR/$kind" 2>/dev/null || echo 0); n=$((n+1)); echo $n > "$AUTOSIM_TEST_DIR/$kind"',
    'fk=$(echo "$AUTOSIM_TEST_FAIL" | cut -d: -f1); from=$(echo "$AUTOSIM_TEST_FAIL" | cut -d: -f2); to=$(echo "$AUTOSIM_TEST_FAIL" | cut -d: -f3)',
    'if [ -n "$AUTOSIM_TEST_FAIL" ] && [ "$fk" = "$kind" ] && [ "$n" -ge "$from" ] && { [ -z "$to" ] || [ "$n" -le "$to" ]; }; then',
    '  echo "flakyagent: failing the $kind call" >&2; [ "$kind" = generation ] && exit 1; exit 0',
    "fi",
    'if [ "$kind" = generation ]; then',
    ...WRITE_PROPOSAL_SH,
    "fi",
    'case "$kind" in',
    "  selection) printf '### DESCRIPTION\\nA rotating field.\\n\\n### SELECTION\\nbuild on the newest version\\n\\n### PARENT\\nnone\\n' > reply.md; cat reply.md ;;",
    "  summary) printf 'A short write-up of the candidate.\\n' > reply.md; cat reply.md ;;",
    "  *) printf '```python\\ndef rollout(w, s, dt, n):\\n    import numpy as np\\n    return np.repeat(np.asarray(w)[-1:], n, axis=0)\\n```\\n' ;;",
    "esac",
  ].join("\n") + "\n");
  chmodSync(join(bin, "flakyagent"), 0o755);
  process.env.PATH = `${bin}:${saved.path ?? ""}`;
  process.env.AUTOSIM_AGENT_SANDBOX = "none";
  process.env.AUTOSIM_TEST_DIR = root;
  vi.spyOn(process.stdout, "write").mockImplementation(() => true);
  seed = rotationSeed(root);
  return root;
}
let seed = "";

const opts = (kb: string, extra: Partial<RunCmdOpts> = {}): RunCmdOpts => ({
  kb: (mkdirSync(join(kb, ".."), { recursive: true }), kb), datasets: "rotation", seed, agent: "flakyagent", iterations: 5,
  eval: "stub", analysis: "agent", quiet: true,
  modelLang: "python", ...extra,
});
type Ev = { iteration: number; failedCalls?: { kind: string; cause: string }[] };
const trace = (dir: string): Ev[] => existsSync(join(dir, "trace.jsonl"))
  ? readFileSync(join(dir, "trace.jsonl"), "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l) as Ev) : [];
const metrics = (dir: string) => JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8")) as {
  status: string; stopped?: { reason: string; datasetIteration: number; iterations: { datasetIteration: number; calls: { kind: string }[] }[] };
};

describe("the failed-call stop", () => {
  it("two failed modification calls in a row stop the run; iter continues it", async () => {
    const root = setup();
    process.env.AUTOSIM_TEST_FAIL = "generation:2";
    const kbPath = join(root, "run", "kb.sqlite");
    await initCommand(opts(kbPath));
    for (let k = 0; k < 3; k++) { process.exitCode = 0; await iterCommand({ kb: kbPath, quiet: true }); }
    expect(process.exitCode).toBe(FAILED_AGENT_CALLS_EXIT_CODE);
    const dir = join(root, "run");
    const ev = trace(dir);
    expect(ev.map((e) => e.iteration)).toEqual([0, 1, 2]);   // the failed iterations are recorded
    expect(ev[0]!.failedCalls).toEqual([]);
    expect(ev[1]!.failedCalls?.map((c) => c.kind)).toEqual(["generation"]);
    const m = metrics(dir);
    expect(m.status).toBe("failedAgentCalls");
    expect(m.stopped).toMatchObject({ reason: "failed agent calls", datasetIteration: 3 });
    expect(m.stopped!.iterations.map((f) => f.datasetIteration)).toEqual([1, 2]);
    const kb = new KB(kbPath);
    try {
      expect(JSON.parse(kb.getMeta("autosim.run.cursor")!)).toMatchObject({ datasetIteration: 3, done: false, status: "failedAgentCalls" });
    } finally { kb.close(); }
    // The cause is fixed: the run goes on with the next iteration.
    delete process.env.AUTOSIM_TEST_FAIL;
    process.exitCode = 0;
    await iterCommand({ kb: kbPath, quiet: true });
    expect(process.exitCode).toBe(0);
    expect(trace(dir).map((e) => e.iteration)).toEqual([0, 1, 2, 3]);
  }, 120_000);

  it("a failed call followed by a good iteration does not stop the run", async () => {
    const root = setup();
    // The 2nd generation call and its workbench repair round (the 3rd call): one failed iteration.
    process.env.AUTOSIM_TEST_FAIL = "generation:2:3";
    process.exitCode = 0;
    await runCommand(opts(join(root, "run", "kb.sqlite"), { iterations: 4 }));
    expect(process.exitCode).toBe(0);
    const ev = trace(join(root, "run"));
    expect(ev.map((e) => e.iteration)).toEqual([0, 1, 2, 3]);
    expect(ev.filter((e) => e.failedCalls?.length).length).toBe(1);
    expect(metrics(join(root, "run")).status).toBe("ok");
  }, 120_000);

  it("consecutive failed write-up calls do not stop the run when candidates are admitted", async () => {
    const root = setup();
    process.env.AUTOSIM_TEST_FAIL = "summary:1";
    const kbPath = join(root, "run", "kb.sqlite");
    const stderrLines: string[] = [];
    const spy = vi.spyOn(process.stderr, "write").mockImplementation((chunk) => {
      stderrLines.push(String(chunk));
      return true;
    });
    process.exitCode = 0;
    try {
      await runCommand(opts(kbPath, { iterations: 3 }));
    } finally {
      spy.mockRestore();
    }
    // Candidates V1, V2, V3 were produced and admitted: summary-only failures do not trip exit 25.
    expect(process.exitCode).toBe(0);
    const ev = trace(join(root, "run"));
    expect(ev.map((e) => e.iteration)).toEqual([0, 1, 2]);
    // All write-up failures stay recorded in trace.jsonl for observability.
    expect(ev.every((e) => e.failedCalls?.some((c) => c.kind === "summary"))).toBe(true);
    const m = metrics(join(root, "run"));
    expect(m.status).toBe("ok");
    expect(m.stopped).toBeUndefined();
    const stderrText = stderrLines.join("");
    expect(stderrText).toContain("[calls] iteration 1 of rotation: write-up failed (non-fatal, candidate kept)");
    expect(stderrText).toContain("[calls] iteration 2 of rotation: write-up failed (non-fatal, candidate kept)");
    const kb = new KB(kbPath);
    try {
      expect(kb.listSimulations({ datasetId: "rotation" }).length).toBe(3);
    } finally { kb.close(); }
    // Each failed write-up left its exit status and the wrapper's stderr in its attempt directory.
    const attemptsDir = join(root, "run", "attempts");
    const records = readdirSync(attemptsDir).map((a) => join(attemptsDir, a, "agent_call_summary.json"));
    expect(records.filter((f) => existsSync(f))).toHaveLength(3);
    const rec = JSON.parse(readFileSync(records.find((f) => existsSync(f))!, "utf8")) as {
      call: string; failure: string; rounds: { exitCode: number; stderrTail: string; providerAttempts: number }[] };
    expect(rec.call).toBe("summary");
    expect(rec.failure).toMatch(/summary call produced no output/);
    expect(rec.rounds[0]).toMatchObject({ exitCode: 0, providerAttempts: 0 });
    expect(rec.rounds[0]!.stderrTail).toContain("flakyagent: failing the summary call");
    // Every failed call of any kind also has a line in the bundle's agent_call_failures.jsonl.
    const lines = readFileSync(join(root, "run", "agent_call_failures.jsonl"), "utf8").trim().split("\n")
      .map((l) => JSON.parse(l) as { callKind: string; rounds: unknown[] });
    expect(lines.map((l) => l.callKind)).toEqual(["summary", "summary", "summary"]);
    // The tails stay out of the trace.
    expect(readFileSync(join(root, "run", "trace.jsonl"), "utf8")).not.toContain("flakyagent: failing");
  }, 120_000);

  it("prints a failed modification call as no candidate, with no simulation id and no tier", async () => {
    const root = setup();
    // The first modification call and its repair round fail.
    process.env.AUTOSIM_TEST_FAIL = "generation:1:2";
    const out: string[] = [];
    const spy = vi.spyOn(process.stderr, "write").mockImplementation((chunk) => { out.push(String(chunk)); return true; });
    try {
      await runCommand(opts(join(root, "run", "kb.sqlite"), { iterations: 2, quiet: false }));
    } finally { spy.mockRestore(); }
    const lines = out.join("").split("\n");
    // One line when each step starts and ends, with the cause of a failed call, then one line per
    // iteration with its outcome.
    expect(lines).toContain("[1/2] rotation: writing the candidate model (generation call, flakyagent)");
    expect(lines.some((l) => /^\[1\/2\] rotation: writing the candidate model: failed after \d+s: flakyagent produced no candidate/.test(l))).toBe(true);
    const progress = lines.filter((l) => /^\[\d+\/\d+\] rotation /.test(l) && !/ call$/.test(l));
    expect(progress[0]).toMatch(/^\[1\/2\] rotation <flakyagent> - no candidate; /);
    expect(progress[0]).not.toMatch(/admitted|\(none\)/);
    expect(progress[1]).toMatch(/<flakyagent> V1 admitted /);
  }, 120_000);
});
