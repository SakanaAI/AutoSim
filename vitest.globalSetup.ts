import { rmSync } from "node:fs";

// The probe cache directory of this test session (set in vitest.config.ts) is removed at the end.
export default function setup(): () => void {
  return () => {
    const dir = process.env.AUTOSIM_TEST_PROBE_CACHE_DIR;
    if (dir && process.env.AUTOSIM_TEST_PROBE_CACHE_SESSION === "1") rmSync(dir, { recursive: true, force: true });
  };
}
