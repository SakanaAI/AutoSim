import { tmpdir } from "node:os";
import { join } from "node:path";

import { defineConfig } from "vitest/config";
import type { Reporter } from "vitest/reporters";

// One probe cache per test session (`src/analysis/libraries.ts`): the library probes run once for
// the suite, and the workers inherit the directory. Removed by vitest.globalSetup.ts.
if (!process.env.AUTOSIM_TEST_PROBE_CACHE_DIR) {
  process.env.AUTOSIM_TEST_PROBE_CACHE_DIR = join(tmpdir(), `autosim-probe-cache-${process.pid}`);
  process.env.AUTOSIM_TEST_PROBE_CACHE_SESSION = "1";
}

// Test files that start the CLI or the evaluator spawn Python (and, for Julia runs, juliacall and
// julia) processes of 100 to 300 MB each, and vitest forks every worker up front. Four workers keep
// a full suite near 2 GB on a laptop; AUTOSIM_TEST_WORKERS raises (or lowers) the limit. Both bounds
// are set: a maximum below vitest's default minimum is refused.
const workers = Math.max(1, Number.parseInt(process.env.AUTOSIM_TEST_WORKERS ?? "", 10) || 4);

// A run in which no test ran (a worker-pool error, a filter that matched nothing) fails.
class ZeroTestGuard implements Reporter {
  onFinished(files: { tasks?: unknown[] }[] = []): void {
    const count = (tasks: unknown[] = []): number => tasks.reduce<number>((n, t) => {
      const task = t as { type?: string; tasks?: unknown[]; result?: { state?: string } };
      const ran = task.result?.state === "pass" || task.result?.state === "fail";
      return n + (task.type === "test" ? (ran ? 1 : 0) : count(task.tasks));
    }, 0);
    if (files.reduce((n, f) => n + count(f.tasks), 0) === 0) {
      process.stderr.write("vitest: no test ran\n");
      process.exitCode = 1;
    }
  }
}

export default defineConfig({
  test: {
    include: ["src/**/*.test.ts"],
    environment: "node",
    maxWorkers: workers,
    minWorkers: 1,
    reporters: ["default", new ZeroTestGuard()],
    globalSetup: ["./vitest.globalSetup.ts"],
    // node:sqlite is a recent builtin vite doesn't yet recognise; keep it
    // external so it is loaded by Node rather than transformed by vite.
    server: { deps: { external: ["node:sqlite", "sqlite"] } },
  },
});
