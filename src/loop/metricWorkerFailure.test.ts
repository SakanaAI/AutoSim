// A failure of the sandboxed metric worker itself (`EvalResponse.metricWorkerFailure`): at start-up
// (on a framework control) it stops the run before the first agent call; during a run a candidate
// whose objective depends on a metric the worker left empty is not admitted, and the failure counts
// toward the failed-call stop. A metric that is undefined for a program is not a failure.
// Hermetic: stub evaluator whose responses carry the failure on demand, a command agent that counts
// its calls.

import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

import { runCommand, type RunCmdOpts } from "../cli/commands/run.js";
import { StubEvalClient } from "../eval/stub.js";
import { metricWorkerPreflight } from "../goal/metricSandbox.js";
import { FAILED_AGENT_CALLS_EXIT_CODE } from "./discovery.js";
import { INFRASTRUCTURE_FAILURE_EXIT_CODE } from "./infraFailure.js";
import { WRITE_PROPOSAL_SH, rotationSeed } from "../fixtures/workbenchRun.js";

const roots: string[] = [];
const saved = { path: process.env.PATH, sandbox: process.env.AUTOSIM_AGENT_SANDBOX, exit: process.exitCode, dir: process.env.AUTOSIM_TEST_DIR };
afterEach(() => {
  vi.restoreAllMocks();
  process.env.PATH = saved.path;
  process.exitCode = saved.exit;
  for (const [k, v] of [["AUTOSIM_AGENT_SANDBOX", saved.sandbox], ["AUTOSIM_TEST_DIR", saved.dir]] as const) {
    if (v === undefined) delete process.env[k]; else process.env[k] = v;
  }
  for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true });
});

const CHDIR = "metric worker exited 1 without a result: bwrap: Can't chdir to /scratch/eval-x/autosim-metric-1: No such file or directory";

function setup(): string {
  const root = mkdtempSync(join(tmpdir(), "autosim-metric-worker-"));
  roots.push(root);
  const bin = join(root, "bin");
  mkdirSync(bin);
  writeFileSync(join(bin, "countagent"), [
    "#!/bin/sh",
    'kind="${AUTOSIM_INTERNAL_AGENT_CALL:-generation}"',
    'echo x >> "$AUTOSIM_TEST_DIR/calls-$kind"',
    'if [ "${AUTOSIM_INTERNAL_AGENT_CALL:-generation}" = generation ]; then',
    ...WRITE_PROPOSAL_SH,
    "fi",
    'case "$kind" in',
    "  selection) printf '### DESCRIPTION\\nA rotating field.\\n\\n### SELECTION\\nbuild on the newest version\\n\\n### PARENT\\nnone\\n' > reply.md; cat reply.md ;;",
    "  summary) printf 'A short write-up of the candidate.\\n' > reply.md; cat reply.md ;;",
    "  *) printf '```python\\ndef rollout(w, s, dt, n):\\n    import numpy as np\\n    return np.repeat(np.asarray(w)[-1:], n, axis=0)\\n```\\n' ;;",
    "esac",
  ].join("\n") + "\n");
  chmodSync(join(bin, "countagent"), 0o755);
  process.env.PATH = `${bin}:${saved.path ?? ""}`;
  process.env.AUTOSIM_AGENT_SANDBOX = "none";
  process.env.AUTOSIM_TEST_DIR = root;
  vi.spyOn(process.stdout, "write").mockImplementation(() => true);
  vi.spyOn(process.stderr, "write").mockImplementation(() => true);
  seed = rotationSeed(root);
  return root;
}
let seed = "";

/** The stub evaluator, with `change` applied to the response of each request it selects. */
function stubWith(select: (simulationId: string) => boolean, change: Record<string, unknown>): void {
  const original = StubEvalClient.prototype.evaluate;
  vi.spyOn(StubEvalClient.prototype, "evaluate").mockImplementation(async function (this: StubEvalClient, req) {
    const res = await original.call(this, req);
    return select(req.simulationId) ? { ...res, ...change } : res;
  });
}

const opts = (kb: string, extra: Partial<RunCmdOpts> = {}): RunCmdOpts => ({
  kb: (mkdirSync(join(kb, ".."), { recursive: true }), kb), datasets: "rotation", seed, agent: "countagent", iterations: 3,
  eval: "stub", analysis: "agent", quiet: true,
  modelLang: "python", ...extra,
});
type Ev = { iteration: number; decision?: { admitted?: boolean }; failedCalls?: { kind: string; cause: string }[] };
const trace = (dir: string): Ev[] => existsSync(join(dir, "trace.jsonl"))
  ? readFileSync(join(dir, "trace.jsonl"), "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l) as Ev) : [];
const metrics = (dir: string) => JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8")) as { status: string; statusDetail?: string };
const agentCalls = (root: string) => readdirSync(root).filter((f) => f.startsWith("calls-")).length;

describe("metric worker failure", () => {
  it("on a framework control at start-up: the run stops before the first agent call, with the worker's error", async () => {
    const root = setup();
    stubWith((id) => id.startsWith("__control_"), { metricWorkerFailure: { error: CHDIR, metrics: ["valNseLoss"], primaryAffected: true } });
    const dir = join(root, "run");
    await runCommand(opts(join(dir, "kb.sqlite")));
    expect(process.exitCode).toBe(INFRASTRUCTURE_FAILURE_EXIT_CODE);
    expect(trace(dir)).toEqual([]);
    expect(agentCalls(root)).toBe(0);
    const m = metrics(dir);
    expect(m.status).toBe("infrastructureFailure");
    expect(m.statusDetail).toContain("Can't chdir to /scratch/eval-x/autosim-metric-1");
  });

  it("on candidates: not admitted when the objective depends on it, and two in a row stop the run", async () => {
    const root = setup();
    stubWith((id) => !id.startsWith("__control_"), { metricWorkerFailure: { error: "metric worker timed out after 63 s", metrics: ["valNseLoss"], primaryAffected: true } });
    const dir = join(root, "run");
    await runCommand(opts(join(dir, "kb.sqlite"), { iterations: 5 }));
    expect(process.exitCode).toBe(FAILED_AGENT_CALLS_EXIT_CODE);
    const ev = trace(dir);
    expect(ev.map((e) => e.iteration)).toEqual([0, 1]);
    for (const e of ev) {
      expect(e.decision?.admitted).toBe(false);
      expect(e.failedCalls).toEqual([{ kind: "metric worker", cause: "metric worker timed out after 63 s" }]);
    }
  });

  it("on a metric the objective does not use: the candidate is admitted, the failure is still counted", async () => {
    const root = setup();
    stubWith((id) => !id.startsWith("__control_"), { metricWorkerFailure: { error: "metric worker timed out after 63 s", metrics: ["valGoalShape"], primaryAffected: false } });
    const dir = join(root, "run");
    await runCommand(opts(join(dir, "kb.sqlite"), { iterations: 5 }));
    const ev = trace(dir);
    expect(ev.length).toBe(2);
    expect(ev[0]!.decision?.admitted).toBe(true);
    expect(ev[0]!.failedCalls?.map((c) => c.kind)).toEqual(["metric worker"]);
    expect(process.exitCode).toBe(FAILED_AGENT_CALLS_EXIT_CODE);
  });

  it("a metric that is undefined for a program is not a failure: the run goes on", async () => {
    const root = setup();
    stubWith((id) => !id.startsWith("__control_"), { valForecastSkill: { valNseLoss: null } });
    const dir = join(root, "run");
    await runCommand(opts(join(dir, "kb.sqlite")));
    expect(process.exitCode ?? 0).toBe(0);
    const ev = trace(dir);
    expect(ev.map((e) => e.iteration)).toEqual([0, 1, 2]);
    expect(ev.every((e) => (e.failedCalls ?? []).length === 0)).toBe(true);
  });

  it("the start-up check reports the worker's error text", () => {
    const root = setup();
    const py = join(root, "bin", "fakepython");
    writeFileSync(py, `#!/bin/sh\ncat <<'EOF'\n${JSON.stringify({ ok: false, isolation: "bwrap", error: CHDIR })}\nEOF\nexit 1\n`);
    chmodSync(py, 0o755);
    expect(metricWorkerPreflight(py)).toEqual({ ok: false, error: CHDIR });
    const ok = join(root, "bin", "okpython");
    writeFileSync(ok, `#!/bin/sh\necho '{"ok": true, "isolation": "bwrap"}'\n`);
    chmodSync(ok, 0o755);
    expect(metricWorkerPreflight(ok)).toEqual({ ok: true });
  });
});
