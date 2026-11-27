// Diagnostic log lines for people who debug a run: the provider command line of every agent call,
// horizon clamps of the held-out pass. `autosim run --verbose` (and `init`, `iter`) prints them on
// stderr; without it they are left out, and the run log carries the progress and result lines only.

let enabled = false;

export function setVerbose(on: boolean): void {
  enabled = on;
}

/** True under `--verbose`. */
export function isVerbose(): boolean {
  return enabled;
}

/** Write a diagnostic line to stderr under `--verbose`. Never throws (a full disk, a closed pipe). */
export function verboseLog(line: string): void {
  if (!enabled) return;
  try { process.stderr.write(line); } catch { /* logging is non-essential */ }
}
