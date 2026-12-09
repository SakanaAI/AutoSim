// Agent calls run in their own process group, so a time-out ends the whole call.
//
// A wrapper is a shell script whose children (the provider CLI, `sleep`, a pipeline) may hold the
// call's stdout open. Killing the direct child alone leaves them running, and the call then waits
// until they exit (under dash on Linux the shell's child keeps the pipe open), so a time-out did not end
// the call while a wrapper's children lived. The agent is therefore started as the leader of a new
// process group (`detached`), and the time-out signals the group: SIGTERM first, so a wrapper can stop
// the provider session it started in a session of its own, then SIGKILL after `AGENT_KILL_GRACE_MS`.
// The groups of the calls still running are also ended when this process exits or is sent SIGINT,
// SIGTERM or SIGHUP (a detached group no longer receives the terminal's signals), and by
// `endLiveAgentGroups` when a run stops early, so nothing of a stopped run keeps calling a provider.
// A job scheduler's cancellation still reaches every process of the job through its cgroup.

import type { ChildProcess } from "node:child_process";

export const AGENT_KILL_GRACE_MS = 3000;

const live = new Map<number, ChildProcess>();
let hooked = false;

function signalGroup(pid: number, signal: NodeJS.Signals, child?: ChildProcess): void {
  try {
    process.kill(-pid, signal);
  } catch {
    // No group (the child did not become a leader) or already gone: the direct child only.
    try { child?.kill(signal); } catch { /* already gone */ }
  }
}

/** End every agent group still running (SIGKILL). Returns how many there were. */
export function endLiveAgentGroups(): number {
  const n = live.size;
  for (const [pid, child] of live) signalGroup(pid, "SIGKILL", child);
  live.clear();
  return n;
}

function hook(): void {
  if (hooked) return;
  hooked = true;
  process.on("exit", () => { endLiveAgentGroups(); });
  for (const signal of ["SIGINT", "SIGTERM", "SIGHUP"] as const) {
    const handler = (): void => {
      endLiveAgentGroups();
      process.off(signal, handler);
      // Re-raise so the process still dies of the signal it was sent (a handler suppresses Node's
      // default terminate).
      process.kill(process.pid, signal);
    };
    process.on(signal, handler);
  }
}

/** Track a spawned agent (started with `detached: true`); untracked when it closes. */
export function trackAgent(child: ChildProcess): void {
  if (child.pid === undefined) return;
  hook();
  const pid = child.pid;
  live.set(pid, child);
  child.once("close", () => { live.delete(pid); });
}

/** The time-out of one call: SIGTERM to its group, then SIGKILL after the grace period unless the
 *  group closed first. */
export function timeOutAgent(child: ChildProcess, graceMs = AGENT_KILL_GRACE_MS): void {
  if (child.pid === undefined) { child.kill("SIGKILL"); return; }
  const pid = child.pid;
  signalGroup(pid, "SIGTERM", child);
  const kill = setTimeout(() => signalGroup(pid, "SIGKILL", child), graceMs);
  kill.unref();
  child.once("close", () => {
    clearTimeout(kill);
    // Members that outlived the leader without holding the call's pipes.
    signalGroup(pid, "SIGKILL");
  });
}
