// A run stops at the first agent failure, through `autosim run` with the shipped adapter and a fake
// headless CLI: an expired login (HTTP 401), an agent CLI that cannot be executed, one that crashes on
// every attempt. Each stops within seconds with exit code 26, the provider's message and the fix on
// stderr, and `metrics.json` `error`; no repair round, no write-up call, no next iteration. A usage
// limit carries its own error the same way. Stub evaluator, no agent is called.

import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

import { runCommand, type RunCmdOpts, type RunStep } from "../cli/commands/run.js";
import { AGENT_FAILURE_EXIT_CODE } from "../agents/failure.js";
import { USAGE_LIMIT_EXIT_CODE } from "../analysis/usageLimit.js";
import { WRITE_PROPOSAL_SH, rotationSeed } from "../fixtures/workbenchRun.js";
import type { RunError } from "./runError.js";

const AUTH = "Failed to authenticate. API Error: 401 OAuth access token has expired. Re-authenticate to continue";
const AGENT = "claude:claude-opus-5-5@medium";

const roots: string[] = [];
const saved = { path: process.env.PATH, exit: process.exitCode, env: { ...process.env } };
afterEach(() => {
  vi.restoreAllMocks();
  process.env.PATH = saved.path;
  process.exitCode = saved.exit;
  for (const k of Object.keys(process.env)) if (k.startsWith("AUTOSIM_TEST_") && !(k in saved.env)) delete process.env[k];
  for (const k of ["AUTOSIM_AGENT_SANDBOX", "AUTOSIM_HEADLESS_BIN", "AUTOSIM_AGENT_BUDGET_SECONDS"]) {
    if (saved.env[k] === undefined) delete process.env[k]; else process.env[k] = saved.env[k];
  }
  for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true });
});

/** A fake headless CLI. Each call appends its kind to `$AUTOSIM_TEST_DIR/calls`. `AUTOSIM_TEST_MODE`:
 *  `auth` answers every call of the kind `AUTOSIM_TEST_ON` (default: every call) as Claude Code does
 *  on an expired login; `exec` fails as headless does when the agent binary is missing; `crash`
 *  exits 1 with an overload error; `limit` refuses for a usage limit. Every other call writes a
 *  program and its proposal (generation) or a reply (selection, write-up). */
const FAKE_HEADLESS = [
  "#!/bin/sh",
  '[ "${1:-}" = --version ] && { echo 9.9.9; exit 0; }',
  'kind="${AUTOSIM_INTERNAL_AGENT_CALL:-generation}"',
  'echo "$kind" >> "$AUTOSIM_TEST_DIR/calls"',
  'mode="${AUTOSIM_TEST_MODE:-}"',
  'if [ -n "$mode" ] && { [ -z "${AUTOSIM_TEST_ON:-}" ] || [ "$AUTOSIM_TEST_ON" = "$kind" ]; }; then',
  '  case "$mode" in',
  `    auth) printf '{"type":"system","subtype":"init"}\\n'; ` +
    `printf '{"type":"assistant","message":{"content":[{"type":"text","text":"${AUTH}"}]},"error":"authentication_failed"}\\n'; ` +
    `printf '{"type":"result","is_error":true,"api_error_status":401,"result":"${AUTH}"}\\n'; ` +
    `printf -- "--- final message ---\\n${AUTH}\\n"; exit 1 ;;`,
  "    exec) echo 'spawn claude ENOENT' >&2; exit 127 ;;",
  `    crash) printf '{"type":"result","is_error":true,"result":"API Error: 529 Overloaded"}\\n'; exit 1 ;;`,
  `    limit) printf '{"type":"result","is_error":true,"result":"Claude AI usage limit reached|1794733231"}\\n'; exit 1 ;;`,
  "  esac",
  "fi",
  'case "$kind" in',
  "  generation)",
  ...WRITE_PROPOSAL_SH.map((l) => `    ${l}`),
  "    printf 'import numpy as np\\ndef rollout(w, s, dt, n):\\n    return np.repeat(np.asarray(w)[-1:], n, axis=0)\\n' > simulation.py ;;",
  "  selection) printf '### DESCRIPTION\\nA rotating field.\\n\\n### SELECTION\\nbuild on the newest version\\n\\n### PARENT\\nnone\\n' > \"$AUTOSIM_INTERNAL_AGENT_REPLY_FILE\" ;;",
  "  *) printf 'A short write-up of the candidate.\\n' > \"$AUTOSIM_INTERNAL_AGENT_REPLY_FILE\" ;;",
  "esac",
  "printf -- '--- final message ---\\ndone\\n'",
  `printf '{"usage":{"agent":"claude","inputTokens":10,"outputTokens":5,"totalTokens":15}}\\n'`,
].join("\n") + "\n";

let seed = "";
function setup(env: Record<string, string> = {}): string {
  const root = mkdtempSync(join(tmpdir(), "autosim-agent-stop-"));
  roots.push(root);
  const bin = join(root, "bin");
  mkdirSync(bin);
  writeFileSync(join(bin, "headless"), FAKE_HEADLESS);
  // AutoSim checks that the harness's binary is installed before the run; the fake headless never runs it.
  writeFileSync(join(bin, "claude"), "#!/bin/sh\necho 9.9.9\n");
  for (const f of ["headless", "claude"]) chmodSync(join(bin, f), 0o755);
  process.env.PATH = `${bin}:${saved.path ?? ""}`;
  process.env.AUTOSIM_AGENT_SANDBOX = "none";
  process.env.AUTOSIM_HEADLESS_BIN = join(bin, "headless");
  process.env.AUTOSIM_TEST_DIR = root;
  for (const [k, v] of Object.entries(env)) process.env[k] = v;
  vi.spyOn(process.stdout, "write").mockImplementation(() => true);
  seed = rotationSeed(root);
  return root;
}

/** Runs `autosim run` and returns what it wrote on stderr and how long it took. */
async function run(root: string, extra: Partial<RunCmdOpts> = {}, step?: RunStep): Promise<{ stderr: string; seconds: number }> {
  const lines: string[] = [];
  vi.spyOn(process.stderr, "write").mockImplementation((chunk: string | Uint8Array) => { lines.push(String(chunk)); return true; });
  const t0 = Date.now();
  await runCommand({
    kb: (mkdirSync(join(root, "run"), { recursive: true }), join(root, "run", "kb.sqlite")),
    datasets: "rotation", seed, agent: AGENT, iterations: 3, eval: "stub", analysis: "agent", quiet: false,
    modelLang: "python", ...extra,
  }, step);
  return { stderr: lines.join(""), seconds: (Date.now() - t0) / 1000 };
}

const calls = (root: string): string[] => existsSync(join(root, "calls"))
  ? readFileSync(join(root, "calls"), "utf8").trim().split("\n").filter(Boolean) : [];
const metrics = (root: string) => JSON.parse(readFileSync(join(root, "run", "metrics.json"), "utf8")) as {
  status: string; error?: RunError; iterations: number;
};
const traceLines = (root: string): number => existsSync(join(root, "run", "trace.jsonl"))
  ? readFileSync(join(root, "run", "trace.jsonl"), "utf8").trim().split("\n").filter(Boolean).length : 0;

describe("a run stops at the first agent failure", () => {
  it("an expired login: one call, exit 26, the provider's message and the login command, no write-up, no iteration 2", async () => {
    const root = setup({ AUTOSIM_TEST_MODE: "auth" });
    const { stderr, seconds } = await run(root);
    expect(process.exitCode).toBe(AGENT_FAILURE_EXIT_CODE);
    expect(seconds).toBeLessThan(60);
    // One generation call with one attempt: no adapter retry, no repair round, no write-up call.
    expect(calls(root)).toEqual(["generation"]);
    expect(stderr).not.toMatch(/write-up call/);
    expect(stderr).not.toMatch(/\[2\/3\]/);
    expect(stderr).not.toMatch(/workbench preflight failed/);
    expect(stderr).toContain("[error] the agent could not authenticate with its provider (generation call, dataset rotation, iteration 1)");
    expect(stderr).toContain(`[error] message: ${AUTH}`);
    expect(stderr).toContain("[error] fix: log in again with `claude auth login`");
    expect(stderr).toContain("[agent] run stopped at iteration 1 of rotation; 0 knowledge-base write(s) undone\n");
    // No version was recorded: a continuation would be refused, so the command runs again.
    expect(stderr).toContain("[agent] run the same command again with a new --kb (no version was recorded, so there is nothing to continue from)\n");
    expect(traceLines(root)).toBe(0);
    const m = metrics(root);
    expect(m.status).toBe("agentFailure");
    expect(m.error).toMatchObject({
      kind: "agentAuthentication", message: AUTH, resumable: true, exitCode: AGENT_FAILURE_EXIT_CODE,
      where: { step: "generation", datasetId: "rotation", iteration: 1, agent: AGENT },
    });
    // The fix names the next command once, and the [error] block shows the same fix.
    expect(m.error?.fix).toMatch(/claude auth login.*, then run the same command again with a new --kb \(no version was recorded, so there is nothing to continue from\)$/);
    expect(m.error?.fix).not.toContain("continue the run");
    expect(m.error?.fix).not.toContain("--previous-kb");
    expect(stderr).toContain(`[error] fix: ${m.error?.fix}\n`);
    // status.json carries the same value; summary.md reports it.
    const status = JSON.parse(readFileSync(join(root, "run", "status.json"), "utf8")) as { status: string; lastError?: RunError };
    expect(status.lastError).toEqual(m.error);
    expect(status.status).toBe("error");
    const summary = readFileSync(join(root, "run", "summary.md"), "utf8");
    expect(summary).toContain("## Why the run stopped");
    expect(summary).toContain("The agent could not authenticate with its provider (generation call, dataset rotation, iteration 1).");
    expect(summary).toContain(`> ${AUTH}`);
    expect(summary).toContain(`Fix: ${m.error?.fix}`);
    expect(summary).toContain("The run stopped with exit code 26; the unfinished iteration is not recorded, and the command of the fix runs it again.");
    expect(summary).toContain("Result: stopped (agentFailure, exit code 26); the cause and the fix are in the section \"Why the run stopped\".\n");
  }, 120_000);

  it("prints the whole command to type next: the same arguments with a new --kb", async () => {
    const root = setup({ AUTOSIM_TEST_MODE: "auth" });
    const kb = join(root, "run", "kb.sqlite");
    const args = ["run", "--datasets", "rotation", "--seed", seed, "--agent", AGENT, "--iterations", "3", "--kb", kb];
    const { stderr } = await run(root, {}, { kind: "run", args });
    const next = `autosim run --datasets rotation --seed ${seed} --agent ${AGENT} --iterations 3 --kb ${join(root, "run-2", "kb.sqlite")}`;
    expect(stderr).toContain(`[agent] run the same command again in a new directory (no version was recorded, so there is nothing to continue from): ${next}\n`);
    expect(metrics(root).error?.fix).toMatch(new RegExp(`, then run the same command again in a new directory .*: ${next.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}$`));
  }, 120_000);

  it("an expired login at the selection call of iteration 2: iteration 1 stays recorded", async () => {
    const root = setup({ AUTOSIM_TEST_MODE: "auth", AUTOSIM_TEST_ON: "selection" });
    const { stderr } = await run(root);
    expect(process.exitCode).toBe(AGENT_FAILURE_EXIT_CODE);
    expect(calls(root)).toEqual(["generation", "summary", "selection"]);
    expect(traceLines(root)).toBe(1);
    expect(stderr).toContain("(selection call, dataset rotation, iteration 2)");
    expect(metrics(root).error).toMatchObject({ kind: "agentAuthentication", where: { step: "selection", iteration: 2 } });
    // The KB holds the version of iteration 1: the run continues from it.
    expect(metrics(root).error?.fix).toMatch(/, then continue with the same options plus --previous-kb \S+kb\.sqlite and a new --kb$/);
    expect(stderr).toMatch(/\[agent\] continue with the same options plus --previous-kb \S+kb\.sqlite and a new --kb\n/);
  }, 120_000);

  it("an agent CLI that cannot be executed: exit 26 and the install command", async () => {
    const root = setup({ AUTOSIM_TEST_MODE: "exec" });
    const { stderr } = await run(root);
    expect(process.exitCode).toBe(AGENT_FAILURE_EXIT_CODE);
    expect(calls(root)).toEqual(["generation"]);
    expect(stderr).toContain("[error] the agent CLI could not run (generation call, dataset rotation, iteration 1)");
    expect(stderr).toContain("[error] message: spawn claude ENOENT");
    expect(metrics(root).error).toMatchObject({ kind: "agentCli", message: "spawn claude ENOENT" });
    expect(metrics(root).error?.fix).toContain("npm install -g @anthropic-ai/claude-code");
  }, 120_000);

  it("an agent CLI that crashes on every attempt: the call's last error, no repair round", async () => {
    const root = setup({ AUTOSIM_TEST_MODE: "crash", AUTOSIM_AGENT_BUDGET_SECONDS: "15" });
    const { stderr } = await run(root);
    expect(process.exitCode).toBe(AGENT_FAILURE_EXIT_CODE);
    expect(new Set(calls(root))).toEqual(new Set(["generation"]));
    expect(stderr).toContain("[error] message: API Error: 529 Overloaded");
    expect(metrics(root).error).toMatchObject({ kind: "agentCli", where: { step: "generation", iteration: 1 } });
  }, 120_000);

  it("a usage limit: exit 75 with the provider's text in the same report", async () => {
    const root = setup({ AUTOSIM_TEST_MODE: "limit" });
    const { stderr } = await run(root);
    expect(process.exitCode).toBe(USAGE_LIMIT_EXIT_CODE);
    expect(stderr).toContain("[error] the agent's provider refused the call for a usage limit (generation call, dataset rotation, iteration 1)");
    expect(metrics(root).error).toMatchObject({ kind: "usageLimit", resumable: true, exitCode: USAGE_LIMIT_EXIT_CODE });
  }, 120_000);
});
