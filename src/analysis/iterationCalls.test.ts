/**
 * THE AUXILIARY CALLS END TO END — prompt in, spawned wrapper, parsed output.
 *
 * `auxCall.test.ts` covers the plumbing (redaction, the reply channel, the repair round).
 * This file covers the two calls as the loop actually uses them, against fake wrappers that
 * reproduce the shapes the REAL adapters produce. That distinction is the whole point: a test
 * that drives `AgentSelection`/`AgentSummary` only against a fake that prints its reply on stdout
 * passes while the real calls fail, because an adapter (`adapters/headless.sh`) redirects the harness's
 * output to its working log and prints a fenced rollout program on stdout.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { AgentSelection, AgentSummary } from "./iterationCalls.js";
import type { TreeNode } from "./method.js";

let binDir: string;

/** What every adapter in `adapters/` prints on stdout: the solution file, fenced, and a
 *  token-usage line. The provider's real reply never appears there. */
const WRAPPER_STDOUT = [
  "printf '```julia\\nfunction rollout(w, s, dt, n_steps, static_fields)\\n  w\\nend\\n```\\n'",
  `printf '{"input_tokens": 989248, "output_tokens": 10836}\\n'`,
];

const script = (name: string, body: string[]): string => {
  const p = join(binDir, name);
  writeFileSync(p, ["#!/bin/sh", "cat >/dev/null", ...body, ""].join("\n"));
  chmodSync(p, 0o755);
  return name;
};

const TREE: TreeNode[] = [
  { id: "d-s001", parents: [], tags: [], valRmse: 0.4, isCheat: false } as unknown as TreeNode,
  { id: "d-s002", parents: ["d-s001"], tags: [], valRmse: 0.3, isCheat: false } as unknown as TreeNode,
];

const selectionInput = (agent: string) => ({
  agent, attemptId: "a1", datasetId: "d", description: null, journal: null, 
  tree: TREE, deadEnds: [], discovered: [], metricBests: [], analyses: [],
  language: "julia", iteration: 1,
});

const summaryInput = (agent: string) => ({
  agent, attemptId: "a1", datasetId: "d", simulationId: "d-s003", admitted: true, tier: "admit",
  runCode: "function rollout(w, s, dt, n)\n  w\nend\n", language: "julia", metrics: [],
});

describe.skipIf(process.platform === "win32")("the auxiliary calls against wrapper-shaped agents", () => {
  beforeAll(() => { binDir = mkdtempSync(join(tmpdir(), "autosim-itcalls-")); });
  afterAll(() => { rmSync(binDir, { recursive: true, force: true }); });

  const opts = () => ({ sandbox: false, env: { PATH: `${binDir}:${process.env.PATH ?? ""}` } });

  it("SELECTION: parses the reply the agent wrote to the file, ignoring wrapper stdout", async () => {
    // The regression, stated positively: without the reply file this returns {null, null, null}.
    script("sel-ok", [
      "printf '### DESCRIPTION\\na linear wave problem\\n\\n" +
      "### SELECTION\\nthree attempts, all frozen\\n\\n### PARENT\\nd-s001 — its ancestor is honest\\n' > reply.md",
      ...WRAPPER_STDOUT,
    ]);
    const out = await new AgentSelection(opts()).select(selectionInput("sel-ok"));
    expect(out.description).toBe("a linear wave problem");
    expect(out.selection).toBe("three attempts, all frozen");
    expect(out.parentId).toBe("d-s001");
    expect(out.call.failure).toBeNull();
    expect(out.call.replySource).toBe("file");
    expect(out.call.attempts).toBe(1);
    // the reply is PERSISTED, which is what makes any of this auditable after the fact
    expect(out.call.reply).toContain("### PARENT");
    // …and the stdout program is nowhere in it
    expect(out.call.reply).not.toContain("function rollout");
  });

  it("SELECTION: the stdout-only wrapper shape alone produces nothing — the failure, reproduced", async () => {
    // Guard the guard. Without the reply file, a wrapper that only prints a fenced program yields
    // a non-empty reply with no sections in it. This must still be
    // recorded as a failure rather than parsed into nulls silently.
    script("sel-stdout-only", WRAPPER_STDOUT);
    const out = await new AgentSelection(opts()).select(selectionInput("sel-stdout-only"));
    expect(out.parentId).toBeNull();
    expect(out.description).toBeNull();
    expect(out.selection).toBeNull();
    expect(out.call.replySource).toBe("stdout");
    // it tried twice before giving up — the repair round is what makes this cost one turn, not zero
    expect(out.call.attempts).toBe(2);
  });

  it("SELECTION: a second ask recovers a turn that produced no sections", async () => {
    script("sel-repair", [
      "if [ -f PROMPT_REPAIR.md ]; then",
      "  printf '### SELECTION\\nrecovered on the second ask\\n\\n### PARENT\\nd-s002\\n' > reply.md",
      "else",
      "  printf 'I read three candidates and I think d-s002 looks best.\\n' > reply.md",
      "fi",
      ...WRAPPER_STDOUT,
    ]);
    const out = await new AgentSelection(opts()).select(selectionInput("sel-repair"));
    expect(out.call.attempts).toBe(2);
    expect(out.selection).toBe("recovered on the second ask");
    expect(out.parentId).toBe("d-s002");
    expect(out.call.repairPrompt).toContain("### PARENT");   // the task travels with the repair
  });

  it("SUMMARY: stores prose, and REFUSES the candidate's own source as its write-up", async () => {
    // The failure this guards: `cleanSummary` strips the fence and
    // stores the program as its own explanation. A populated field that is wrong is worse than an
    // empty one, because nothing downstream can tell.
    script("sum-program", WRAPPER_STDOUT);
    const bad = await new AgentSummary(opts()).summarize(summaryInput("sum-program"));
    expect(bad.summary).toBeNull();
    expect(bad.call.failure).toMatch(/program, not a write-up/);
    expect(bad.call.attempts).toBe(2);

    script("sum-ok", [
      "printf 'Implements $\\\\partial_t u = c^2 \\\\nabla^2 u$ with an explicit leapfrog step.\\n' > reply.md",
      ...WRAPPER_STDOUT,
    ]);
    const good = await new AgentSummary(opts()).summarize(summaryInput("sum-ok"));
    expect(good.summary).toContain("leapfrog");
    expect(good.summary).not.toContain("function rollout");
    expect(good.call.attempts).toBe(1);
  });
});
