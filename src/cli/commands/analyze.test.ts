// `autosim analyze` stops at the first content call that meets an agent failure or a usage limit, with
// the exit code of the run commands (26, 75) and an `[error]` report whose fix repeats the command.
import { afterEach, describe, expect, it, vi } from "vitest";
import { chmodSync, existsSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { runCommand } from "./run.js";
import { analyzeCommand, analyzeStop } from "./analyze.js";

describe("autosim analyze stops on agent failures", () => {
  const savedExitCode = process.exitCode;
  const roots: string[] = [];
  const tmp = () => { const r = mkdtempSync(join(tmpdir(), "autosim-analyze-")); roots.push(r); return r; };
  afterEach(() => {
    process.exitCode = savedExitCode;
    vi.restoreAllMocks();
    for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true });
  });
  /** Capture stderr; drop stdout. */
  const capture = (): (() => string) => {
    let err = "";
    vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    vi.spyOn(process.stderr, "write").mockImplementation((chunk: string | Uint8Array) => { err += String(chunk); return true; });
    return () => err;
  };
  /** A finished stub run without analysis content, and an adapter of the user's own that prints `line`
   *  and exits `code` on every call. */
  const setup = async (line: string, code: number) => {
    const root = tmp();
    const kb = join(root, "run", "kb.sqlite");
    await runCommand({
      kb, datasets: "d1", agent: "a", iterations: 2, eval: "stub", analysis: "stub", quiet: true, analysisContent: false,
    });
    const adapter = join(root, "agent.sh");
    writeFileSync(adapter, `#!/bin/sh\ncat >/dev/null\necho '${line}'\nexit ${code}\n`);
    chmodSync(adapter, 0o755);
    return { kb, adapter };
  };

  it("exits 26 on an authentication refusal and names the command to run again", async () => {
    const stderr = capture();
    const { kb, adapter } = await setup(
      "AUTOSIM_INTERNAL_AGENT_AUTH_FAILED 2026-12-06T09:00:00Z Failed to authenticate. API Error: 401 Invalid API key", 77);
    process.exitCode = 0;
    await analyzeCommand({ kb, agent: adapter, quiet: true });
    expect(process.exitCode).toBe(26);
    const lines = stderr().trimEnd().split("\n").filter((l) => l.startsWith("[error]"));
    expect(lines).toEqual([
      "[error] the agent could not authenticate with its provider (content call)",
      "[error] message: Failed to authenticate. API Error: 401 Invalid API key",
      `[error] fix: authenticate the agent that the command '${adapter}' starts, then run again: autosim analyze --kb ${kb} --agent ${adapter}`,
      "[error] autosim analyze stopped with exit code 26; the mappings written before the stop are kept, and the command of the fix writes the rest",
    ]);
    // Nothing was mapped: the call failed before any mapping file was written.
    const mappings = join(kb, "..", "analysis-content", "mappings");
    expect(existsSync(mappings) ? readdirSync(mappings) : []).toEqual([]);
  });

  it("exits 75 on a usage-limit refusal", async () => {
    const stderr = capture();
    const { kb, adapter } = await setup("AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT 2026-12-06T09:00:00Z Claude AI usage limit reached", 75);
    process.exitCode = 0;
    await analyzeCommand({ kb, agent: adapter, quiet: true, retryFailed: true, discoveries: false });
    expect(process.exitCode).toBe(75);
    expect(stderr()).toContain("[error] message: Claude AI usage limit reached\n");
    expect(stderr()).toContain(
      `[error] fix: wait until the provider's limit resets (refused at 2026-12-06T09:00:00Z), then run again: autosim analyze --kb ${kb} --agent ${adapter} --retry-failed --no-discoveries\n`);
    expect(stderr()).toContain("[error] autosim analyze stopped with exit code 75;");
  });

  it("leaves every other error to the caller", () => {
    expect(analyzeStop(new Error("no knowledge base at x"), "autosim analyze --kb x")).toBeNull();
  });
});
