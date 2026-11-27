// A provider usage-limit refusal stops the run cleanly (`usageLimit.ts`): at a modification call in
// the middle of a run, and at an auxiliary call. Hermetic: stub evaluator, a fake
// agent that answers until a chosen call and then refuses the way the wrappers do (marker, exit 75).

import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

import { initCommand, iterCommand, runCommand, type RunCmdOpts } from "../cli/commands/run.js";
import { KB } from "../kb/store.js";
import { WRITE_PROPOSAL_SH, rotationSeed } from "../fixtures/workbenchRun.js";
import { CALL_USAGE_FILE, readCallUsage } from "./callUsage.js";
import {
  IterationUndo, USAGE_LIMIT_EXIT_CODE, continuationLine, usageLimitMarker, usageLimitOf,
} from "./usageLimit.js";

const roots: string[] = [];
const saved = { path: process.env.PATH, sandbox: process.env.AUTOSIM_AGENT_SANDBOX, exit: process.exitCode,
  refuse: process.env.AUTOSIM_TEST_REFUSE, dir: process.env.AUTOSIM_TEST_DIR };
afterEach(() => {
  vi.restoreAllMocks();
  process.env.PATH = saved.path;
  process.exitCode = saved.exit;
  for (const [k, v] of [["AUTOSIM_AGENT_SANDBOX", saved.sandbox], ["AUTOSIM_TEST_REFUSE", saved.refuse], ["AUTOSIM_TEST_DIR", saved.dir]] as const) {
    if (v === undefined) delete process.env[k]; else process.env[k] = v;
  }
  for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true });
});

describe("usage-limit detection", () => {
  it("reads the wrapper's marker, a harvested refusal and exit status 75", () => {
    expect(usageLimitMarker("some output\nAUTOSIM_INTERNAL_AGENT_USAGE_LIMIT 2026-11-15T10:00:00Z You've hit your usage limit.\n"))
      .toEqual({ at: "2026-11-15T10:00:00Z", text: "You've hit your usage limit." });
    expect(usageLimitMarker("no marker")).toBeNull();
    const log = JSON.stringify({ type: "turn.failed", error: { message: "You've hit your usage limit. Try again later." } });
    expect(usageLimitOf({ rounds: [{ attempts: [{ log } as never] }] })?.text).toBe("You've hit your usage limit. Try again later.");
    expect(usageLimitOf({ exitCode: USAGE_LIMIT_EXIT_CODE })?.text).toMatch(/exited 75/);
    expect(usageLimitOf({ exitCode: 1, stdout: "ok" })).toBeNull();
    const order: number[] = [];
    const undo = new IterationUndo();
    undo.push(() => order.push(1)); undo.push(() => order.push(2));
    expect(undo.run()).toBe(2);
    expect(order).toEqual([2, 1]);
    expect(continuationLine("/x/kb.sqlite", true)).toContain("autosim iter --kb /x/kb.sqlite");
    expect(continuationLine("/x/kb.sqlite", false)).toContain("--previous-kb /x/kb.sqlite");
  });
});

/** A fake agent: answers every call, except that from the Nth call of kind K on it refuses
 *  (`AUTOSIM_TEST_REFUSE=K:N`), as the wrappers do: the marker line, exit 75. */
function setup(): { root: string } {
  const root = mkdtempSync(join(tmpdir(), "autosim-usage-limit-"));
  roots.push(root);
  const bin = join(root, "bin");
  mkdirSync(bin);
  writeFileSync(join(bin, "limitagent"), [
    "#!/bin/sh",
    'kind="${AUTOSIM_INTERNAL_AGENT_CALL:-generation}"',
    'n=$(cat "$AUTOSIM_TEST_DIR/$kind" 2>/dev/null || echo 0); n=$((n+1)); echo $n > "$AUTOSIM_TEST_DIR/$kind"',
    'rk="${AUTOSIM_TEST_REFUSE%%:*}"; rn="${AUTOSIM_TEST_REFUSE##*:}"',
    'if [ -n "$AUTOSIM_TEST_REFUSE" ] && [ "$rk" = "$kind" ] && [ "$n" -ge "$rn" ]; then',
    "  echo \"AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT 2026-11-15T10:00:00Z You've hit your usage limit. Try again at Nov 16th.\"; exit 75",
    "fi",
    'if [ "${AUTOSIM_INTERNAL_AGENT_CALL:-generation}" = generation ]; then',
    ...WRITE_PROPOSAL_SH,
    "fi",
    'case "$kind" in',
    "  selection) printf '### DESCRIPTION\\nA rotating field.\\n\\n### SELECTION\\nbuild on the newest version\\n\\n### PARENT\\nnone\\n' > reply.md; cat reply.md ;;",
    "  summary) printf 'A short write-up of the candidate.\\n' > reply.md; cat reply.md ;;",
    "  setup) printf '### GOAL\\nnone\\n' > reply.md; cat reply.md ;;",
    "  *) printf '```python\\ndef rollout(w, s, dt, n):\\n    import numpy as np\\n    return np.repeat(np.asarray(w)[-1:], n, axis=0)\\n```\\n' ;;",
    "esac",
  ].join("\n") + "\n");
  chmodSync(join(bin, "limitagent"), 0o755);
  process.env.PATH = `${bin}:${saved.path ?? ""}`;
  process.env.AUTOSIM_AGENT_SANDBOX = "none";
  process.env.AUTOSIM_TEST_DIR = root;
  vi.spyOn(process.stdout, "write").mockImplementation(() => true);
  seed = rotationSeed(root);
  return { root };
}
let seed = "";

const opts = (kb: string, extra: Partial<RunCmdOpts> = {}): RunCmdOpts => ({
  kb: (mkdirSync(join(kb, ".."), { recursive: true }), kb), datasets: "rotation", seed, agent: "limitagent", iterations: 3,
  eval: "stub", analysis: "agent", quiet: true,
  modelLang: "python", ...extra,
});

const trace = (dir: string) => existsSync(join(dir, "trace.jsonl"))
  ? readFileSync(join(dir, "trace.jsonl"), "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l) as { iteration: number })
  : [];
const metrics = (dir: string) => JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8")) as {
  status: string; stopped?: { callKind: string; text: string; at: string; datasetIteration: number };
};

describe("a usage-limit refusal stops the run", () => {
  it("at a modification call in the middle of a run: nothing of the iteration is recorded, iter resumes it", async () => {
    const { root } = setup();
    const kbPath = join(root, "run", "kb.sqlite");
    process.env.AUTOSIM_TEST_REFUSE = "generation:2";
    await initCommand(opts(kbPath));
    await iterCommand({ kb: kbPath, quiet: true });   // iteration 0
    process.exitCode = 0;
    await iterCommand({ kb: kbPath, quiet: true });   // iteration 1: selection answers, generation refused
    expect(process.exitCode).toBe(USAGE_LIMIT_EXIT_CODE);
    const dir = join(root, "run");
    expect(trace(dir).map((e) => e.iteration)).toEqual([0]);
    const m = metrics(dir);
    expect(m.status).toBe("providerUsageLimit");
    expect(m.stopped).toMatchObject({ callKind: "generation", at: "2026-11-15T10:00:00Z", datasetIteration: 1 });
    const kb = new KB(kbPath);
    try {
      expect(kb.listJournal({ datasetId: "rotation" })).toHaveLength(0);  // the selection entry of iteration 1 was undone
      expect(kb.listSimulations({ datasetId: "rotation" })).toHaveLength(1);
      expect(JSON.parse(kb.getMeta("autosim.run.cursor")!)).toMatchObject({ datasetIteration: 1, done: false, status: "providerUsageLimit" });
    } finally { kb.close(); }
    const refused = readCallUsage(readFileSync(join(dir, CALL_USAGE_FILE), "utf8")).filter((u) => u.limitRefusal);
    expect(refused.map((u) => u.callKind)).toContain("generation");
    // The limit is lifted: the stopped iteration runs again, once.
    delete process.env.AUTOSIM_TEST_REFUSE;
    process.exitCode = 0;
    await iterCommand({ kb: kbPath, quiet: true });
    expect(process.exitCode).toBe(0);
    expect(trace(dir).map((e) => e.iteration)).toEqual([0, 1]);
    const kb2 = new KB(kbPath);
    try { expect(kb2.listJournal({ datasetId: "rotation" })).toHaveLength(1); } finally { kb2.close(); }
  }, 120_000);

  it("at an auxiliary call (the write-up): the iteration is not recorded and a continuation from the KB goes on", async () => {
    const { root } = setup();
    process.env.AUTOSIM_TEST_REFUSE = "summary:2";
    const kbPath = join(root, "run", "kb.sqlite");
    process.exitCode = 0;
    await runCommand(opts(kbPath));
    expect(process.exitCode).toBe(USAGE_LIMIT_EXIT_CODE);
    const dir = join(root, "run");
    expect(trace(dir).map((e) => e.iteration)).toEqual([0]);
    expect(metrics(dir).stopped).toMatchObject({ callKind: "summary", datasetIteration: 1 });
    const kb = new KB(kbPath);
    try { expect(kb.listSimulations({ datasetId: "rotation" })).toHaveLength(1); } finally { kb.close(); }
    // The continuation of a whole run: a new run from the stopped run's KB carries the archive over.
    delete process.env.AUTOSIM_TEST_REFUSE;
    process.exitCode = 0;
    const next = join(root, "next", "kb.sqlite");
    await runCommand(opts(next, { previousKb: kbPath, iterations: 1 }));
    expect(process.exitCode).toBe(0);
    const kb2 = new KB(next);
    try { expect(kb2.listSimulations({ datasetId: "rotation" }).length).toBe(2); } finally { kb2.close(); }
    // Its first iteration builds on the carried-over archive (a selection call, as on a continuation).
    const attempts = readdirSync(join(root, "next", "attempts"));
    expect(attempts.some((a) => existsSync(join(root, "next", "attempts", a, "prompt_selection.md")))).toBe(true);
  }, 120_000);
});
