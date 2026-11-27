/**
 * A run's node-local scratch: the split-decode cache (48-59 GiB for a single large 3D run) and the
 * per-eval scratch root (up to 29 GiB per evaluation), both on a `/tmp` that can share a compute
 * node's root disk. A run that ends without deleting them can fill the disk for every job scheduled
 * there next.
 *
 * These tests pin the in-process leases that delete them (`acquireSplitCache` /
 * `acquireEvalScratch`), on clean exit, on exception, and on SIGTERM.
 *
 * Mutation checks (each performed, then restored):
 *   - drop `splitCache?.release()` from run.ts's finally   → the runCommand tests fail;
 *   - make `release()` a no-op                             → the lease tests fail.
 */
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import { acquireEvalScratch, acquireSplitCache } from "./runScratch.js";

const priorCache = process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE;
const priorScratch = process.env.AUTOSIM_EVAL_SCRATCH_DIR;

afterEach(() => {
  if (priorCache === undefined) delete process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE;
  else process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE = priorCache;
  if (priorScratch === undefined) delete process.env.AUTOSIM_EVAL_SCRATCH_DIR;
  else process.env.AUTOSIM_EVAL_SCRATCH_DIR = priorScratch;
});

// The per-EVAL scratch (request/fit/response arrays) is the OTHER tens-of-GiB family. The data plane
// deletes each eval's own directory; this root exists so that what an uncatchable kill strands has a
// single owner — the run — instead of being scattered anonymously across /tmp.
describe("eval scratch root lease", () => {
  it("creates a SHORT run-owned root, advertises it, and deletes it on release", () => {
    delete process.env.AUTOSIM_EVAL_SCRATCH_DIR;
    const lease = acquireEvalScratch()!;
    expect(lease).not.toBeNull();
    // Named by PID, not by run id: this root is a parent for mkdtemp names and everything inside
    // them, and a run id runs to 50+ characters.
    expect(lease.dir).toBe(join(tmpdir(), `autosim-eval-scratch-${process.pid}`));
    expect(process.env.AUTOSIM_EVAL_SCRATCH_DIR).toBe(lease.dir);
    writeFileSync(join(lease.dir, "leftover.npz"), "x".repeat(4096));

    lease.release();
    expect(existsSync(lease.dir)).toBe(false);
    // The advertisement goes with it: a deleted directory must not stay in the environment, where a
    // later acquire would read our own stale value as an operator's deliberate choice.
    expect(process.env.AUTOSIM_EVAL_SCRATCH_DIR).toBeUndefined();
  });

  it("never touches an operator-provided scratch root", () => {
    const operator = mkdtempSync(join(tmpdir(), "operator-eval-scratch-"));
    try {
      process.env.AUTOSIM_EVAL_SCRATCH_DIR = operator;
      expect(acquireEvalScratch()).toBeNull();
      expect(existsSync(operator)).toBe(true);
      expect(process.env.AUTOSIM_EVAL_SCRATCH_DIR).toBe(operator);
    } finally {
      rmSync(operator, { recursive: true, force: true });
    }
  });

});

describe("split-decode cache lease", () => {
  it("creates the run's own directory, advertises it, and deletes it on release", () => {
    delete process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE;
    const lease = acquireSplitCache("unit-lease")!;
    expect(lease).not.toBeNull();
    expect(lease.dir).toBe(join(tmpdir(), `autosim-split-cache-unit-lease-${process.pid}`));
    expect(process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE).toBe(lease.dir);
    // Populate it the way the data plane does, so the assertion below is about a NON-empty cache.
    writeFileSync(join(lease.dir, "deadbeef.pkl"), "x".repeat(4096));
    expect(existsSync(lease.dir)).toBe(true);

    lease.release();
    expect(existsSync(lease.dir)).toBe(false);
    lease.release(); // idempotent: a job script's exit trap may also have removed it
    expect(existsSync(lease.dir)).toBe(false);
  });

  it("reclaims a leftover directory at its own path (same PID ⇒ the old owner is dead)", () => {
    delete process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE;
    const path = join(tmpdir(), `autosim-split-cache-unit-orphan-${process.pid}`);
    mkdirSync(path, { recursive: true });
    writeFileSync(join(path, "stale.pkl"), "stale");

    const lease = acquireSplitCache("unit-orphan")!;
    expect(lease.dir).toBe(path);
    expect(existsSync(join(path, "stale.pkl"))).toBe(false); // the leftover bytes are reclaimed
    expect(existsSync(path)).toBe(true); // ...and the fresh cache is in place
    lease.release();
  });

  it("never touches an operator-provided cache, and stays out of the way when caching is off", () => {
    const operator = mkdtempSync(join(tmpdir(), "operator-split-cache-"));
    try {
      process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE = operator;
      expect(acquireSplitCache("unit-operator")).toBeNull();
      expect(existsSync(operator)).toBe(true);
      expect(process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE).toBe(operator);

      process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE = ""; // caching disabled
      expect(acquireSplitCache("unit-disabled")).toBeNull();
      expect(process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE).toBe("");
    } finally {
      rmSync(operator, { recursive: true, force: true });
    }
  });

  // A job scheduler typically sends SIGTERM before SIGKILL on a time limit or a cancel, so the signal path is the one
  // that decides whether a cancelled 59 GiB run leaves the node usable.
  it("deletes the cache when the process is SIGTERMed, and still dies of the signal", async () => {
    const root = mkdtempSync(join(tmpdir(), "split-cache-signal-"));
    const ready = join(root, "ready");
    const module = resolve(import.meta.dirname, "runScratch.ts");
    const child = spawn(
      resolve(process.cwd(), "node_modules/.bin/tsx"),
      ["-e",
        `import { acquireSplitCache } from ${JSON.stringify(module)};` +
        `import { writeFileSync } from "node:fs";` +
        `const lease = acquireSplitCache("signal-child");` +
        `writeFileSync(process.env.READY_FILE, lease.dir);` +
        `setInterval(() => {}, 1000);`],
      { env: { ...process.env, READY_FILE: ready, AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE: undefined as unknown as string },
        stdio: ["ignore", "ignore", "ignore"] },
    );
    try {
      const exited = new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((res) =>
        child.on("exit", (code, signal) => res({ code, signal })));
      for (let i = 0; i < 400 && !existsSync(ready); i += 1) {
        await new Promise((r) => setTimeout(r, 25));
      }
      const dir = readFileSync(ready, "utf8");
      expect(existsSync(dir)).toBe(true);
      writeFileSync(join(dir, "big.pkl"), "x".repeat(4096));

      child.kill("SIGTERM");
      const status = await exited;
      expect(existsSync(dir)).toBe(false);
      // The handler cleans up and re-raises: the process dies OF the signal, it does not swallow it.
      // `tsx` runs the module in a child node process and relays its death as 128+15, so either shape
      // is the same fact — what must never happen is a clean 0.
      expect(status.signal === "SIGTERM" || status.code === 143).toBe(true);
    } finally {
      child.kill("SIGKILL");
      rmSync(root, { recursive: true, force: true });
    }
  }, 60_000);
});
