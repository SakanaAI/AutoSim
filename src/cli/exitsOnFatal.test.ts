/**
 * A run that dies must exit. `process.exitCode = 1` is only a request for when the event loop
 * drains; a handle that stays referenced (a detached child, an open socket) would keep a dead run
 * alive with nothing to do. The CLI's top-level catch therefore calls `process.exit(1)`.
 *
 * The failure is induced with a TMPDIR that is a regular file, so the agent call's `mkdtemp` fails
 * with ENOTDIR, the way a full disk makes it fail with ENOSPC.
 *
 * Requires a current `dist/` (`npm run build`), like the other suites that drive the built CLI.
 */
import { spawn } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

const CLI_ENTRY = resolve(process.cwd(), "dist/cli/index.js");
const root = mkdtempSync(join(tmpdir(), "autosim-fatal-exit-"));
const bin = join(root, "bin");

beforeAll(() => {
  if (!existsSync(CLI_ENTRY)) {
    throw new Error(`this suite needs a built CLI at ${CLI_ENTRY} — run \`npm run build\``);
  }
  mkdirSync(bin, { recursive: true });
  const agent = join(bin, "fatal-exit-agent");
  writeFileSync(agent, "#!/bin/sh\ncat >/dev/null\nprintf 'def rollout(d, s, dt):\\n    return d[-1:]\\n' > simulation.py\n");
  chmodSync(agent, 0o755);
  // A FILE where a temp directory is expected: `mkdtemp` under it fails, exactly like a full disk.
  writeFileSync(join(root, "tmp-is-a-file"), "not a directory\n");
});

afterAll(() => rmSync(root, { recursive: true, force: true }));

describe("a fatal run error terminates the process", () => {
  it("exits nonzero", async () => {
    const kbDir = join(root, "run");
    mkdirSync(kbDir, { recursive: true });
    const child = spawn(process.execPath, [CLI_ENTRY, "run",
      "--datasets=d", "--agent=fatal-exit-agent", "--iterations=1",
      "--kb", join(kbDir, "kb.sqlite"), "--eval", "stub", "--analysis", "agent", "--quiet"], {
      env: {
        ...process.env,
        PATH: `${bin}:${process.env.PATH ?? ""}`,
        TMPDIR: join(root, "tmp-is-a-file"),
      },
      stdio: ["ignore", "ignore", "pipe"],
    });
    let stderr = "";
    child.stderr.on("data", (d) => (stderr += String(d)));

    const status = await new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((res, rej) => {
      const timer = setTimeout(() => {
        child.kill("SIGKILL");
        rej(new Error(`the CLI did not exit within 45s — it parked instead of dying:\n${stderr.slice(-800)}`));
      }, 45_000);
      child.on("exit", (code, signal) => { clearTimeout(timer); res({ code, signal }); });
    });

    expect(status.signal).toBeNull();       // it exited on its own, not because the test killed it
    expect(status.code).toBe(1);
    expect(stderr).toMatch(/mkdtemp/);      // and it died at the failing call
  }, 60_000);

  it("refuses a directory that already holds a run with the next commands, without a stack trace", async () => {
    const kbDir = join(root, "used");
    mkdirSync(kbDir, { recursive: true });
    writeFileSync(join(kbDir, "run.json"), "{}\n");
    const child = spawn(process.execPath, [CLI_ENTRY, "run",
      "--datasets=d", "--agent=fatal-exit-agent", "--iterations=1",
      "--kb", join(kbDir, "kb.sqlite"), "--eval", "stub", "--quiet"], {
      env: { ...process.env, PATH: `${bin}:${process.env.PATH ?? ""}` },
      stdio: ["ignore", "ignore", "pipe"],
    });
    let stderr = "";
    child.stderr.on("data", (d) => (stderr += String(d)));
    const code = await new Promise<number | null>((res) => child.on("exit", (c) => res(c)));
    expect(code).toBe(1);
    const errors = stderr.split("\n").filter((l) => l.startsWith("error:"));
    expect(errors).toEqual([`error: ${kbDir} already holds a run (run.json); AutoSim never overwrites a run. Next, one of:`]);
    // The user's arguments again, with a new --kb. That run has no KB with a version of d, so no
    // continuation is offered.
    const same = "run --datasets=d --agent=fatal-exit-agent --iterations=1";
    expect(stderr).not.toContain("continue from that run");
    expect(stderr).toContain(`  run again in a new directory:  autosim ${same} --kb ${kbDir}-2/kb.sqlite --eval stub --quiet\n`);
    expect(stderr).toContain(`  remove that run first:         rm -r ${kbDir}\n`);
    expect(stderr).toContain("that run holds no version of d, so it cannot be continued\n");
    expect(stderr).not.toMatch(/^\s+at /m);
  }, 60_000);

  const runCli = async (args: string[]): Promise<{ code: number | null; stderr: string }> => {
    const child = spawn(process.execPath, [CLI_ENTRY, ...args], { stdio: ["ignore", "ignore", "pipe"] });
    let stderr = "";
    child.stderr.on("data", (d) => (stderr += String(d)));
    const code = await new Promise<number | null>((res) => child.on("exit", (c) => res(c)));
    return { code, stderr };
  };

  it("prints a refusal as its message, and the stack only under --verbose", async () => {
    const missing = join(root, "nowhere", "kb.sqlite");
    const plain = await runCli(["kb", "status", "--kb", missing]);
    expect(plain.code).toBe(1);
    expect(plain.stderr).toBe(`error: no knowledge base at ${missing}\n`);

    const kbDir = join(root, "unknown-dataset");
    const seed = join(root, "seed-one.json");
    writeFileSync(seed, JSON.stringify({ datasets: [{ id: "known_ds", accessCode: "", description: "d" }] }));
    const args = ["run", "--datasets=typo", "--agent=fatal-exit-agent", "--iterations=1", "--seed", seed,
      "--kb", join(kbDir, "kb.sqlite"), "--eval", "stub", "--analysis", "stub", "--quiet"];
    const refused = await runCli(args);
    expect(refused.code).toBe(1);
    expect(refused.stderr).toMatch(/^error: unknown dataset: 'typo' — not in the seed\. Known dataset ids: known_ds\.$/m);
    expect(refused.stderr).not.toMatch(/^\s+at /m);
    const verbose = await runCli([...args, "--verbose"]);
    expect(verbose.stderr).toMatch(/^\s+at /m);
  }, 60_000);
});
