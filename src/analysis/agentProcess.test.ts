// A time-out ends the whole agent call: the wrapper and the children that hold its output open.

import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import { spawnProvenancedCommand } from "./agent.js";
import { AGENT_KILL_GRACE_MS, endLiveAgentGroups } from "./agentProcess.js";

const roots: string[] = [];
const savedPath = process.env.PATH;
afterEach(() => {
  process.env.PATH = savedPath;
  for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true });
});

const alive = (pid: number): boolean => { try { process.kill(pid, 0); return true; } catch { return false; } };

function agent(name: string, body: string): { dir: string; work: string } {
  const dir = mkdtempSync(join(tmpdir(), "autosim-proc-"));
  roots.push(dir);
  const bin = join(dir, "bin");
  const work = join(dir, "work");
  mkdirSync(bin); mkdirSync(work);
  writeFileSync(join(bin, name), `#!/bin/sh\n${body}\n`);
  chmodSync(join(bin, name), 0o755);
  process.env.PATH = `${bin}:${savedPath ?? ""}`;
  return { dir, work };
}

describe.skipIf(process.platform === "win32")("agent process groups", () => {
  it("a time-out ends children that hold the output open, even one that ignores SIGTERM", async () => {
    const pidDir = mkdtempSync(join(tmpdir(), "autosim-pid-"));
    roots.push(pidDir);
    const pidFile = join(pidDir, "bg.pid");
    const { work } = agent("holds-pipe",
      `cat > /dev/null\n(trap '' TERM; sleep 30) &\necho $! > ${pidFile}\nsleep 30`);
    const t0 = Date.now();
    const r = await spawnProvenancedCommand({ agent: "holds-pipe", cwd: work, prompt: "x", env: { PATH: process.env.PATH }, explicitSecretNames: new Set(), timeoutMs: 1500, sandbox: false });
    const took = Date.now() - t0;
    expect(r.provenance.timedOut).toBe(true);
    expect(took).toBeGreaterThanOrEqual(1500 + AGENT_KILL_GRACE_MS - 500);  // the trapped child held the pipe until the SIGKILL
    expect(took).toBeLessThan(1500 + AGENT_KILL_GRACE_MS + 3000);
    const bg = Number(readFileSync(pidFile, "utf8").trim());
    await new Promise((res) => setTimeout(res, 100));
    expect(alive(bg)).toBe(false);
  }, 20_000);

  it("a normal end returns its exit code and leaves nothing tracked", async () => {
    const { work } = agent("quick", "cat > /dev/null\nprintf 'done\\n'");
    const r = await spawnProvenancedCommand({ agent: "quick", cwd: work, prompt: "x", env: { PATH: process.env.PATH }, explicitSecretNames: new Set(), timeoutMs: 10_000, sandbox: false });
    expect(r.provenance.exitCode).toBe(0);
    expect(r.stdout).toContain("done");
    expect(endLiveAgentGroups()).toBe(0);
    expect(existsSync(work)).toBe(true);
  }, 20_000);
});
