// Least-privilege wrapping for the GENERATION step. The eval sandbox
// stops a *simulation* from reading the data at eval time, but the agent that
// WRITES the simulation runs with broad host access and could read the dataset
// files during generation and bake ground truth into the code as literals — which
// the eval gate cannot detect. We close that path by running the agent inside a
// bubblewrap namespace where the dataset directories are replaced with empty
// tmpfs mounts. Network and normal host read/write are kept (the agent needs the
// LLM API, its config, and to write its workdir); the dataset roots disappear, and the run's
// KB files are blanked (`AGENT_KB_FILES`): a call with the `autosim` shim reads a per-call copy.

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, realpathSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, delimiter, dirname, isAbsolute, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { CONTENT_DIR } from "../analysisContent/format.js";
import { PROBLEM_DIR } from "../goal/goal.js";
import { applicationHiddenRoots } from "../config/application.js";

// ── EVERY RUN: the agent's view of the host is limited to its own run ──────────────────────────
//
// The dataset roots are hidden from every agent. Without this block, everything else on the host
// stays readable to every agent: the live working directories of every other agent call on the
// node (if they share one scratch root), other runs' bundles in the same results tree, every
// provider session transcript ever written, training trees of other methods' programs, and every
// other clone of this repository. Agents do read other runs' code from those places, mostly in the
// selection and summary calls.
//
// So every spawn gets the same namespace shape:
//   1. its working directories live under a per-run scratch directory (`agentScratchDir`), and the
//      shared scratch roots are blanked with that directory restored over the blank (the run's own
//      decode cache and eval scratch stay blank);
//   2. the host paths in `HOST_HIDDEN_PATHS` (relative to $HOME) and in `AUTOSIM_SANDBOX_HIDE` are blanked;
//   3. the run's own results tree is blanked with the run's own bundle restored over it, so a run
//      that starts later on the same tree is covered as well, and inside the restored bundle the
//      per-attempt and per-window artifacts and the KB files are blanked again
//      (`agentBundleMounts`);
//   4. whatever the run itself needs from a blanked tree (the checkout the `autosim` shim runs from,
//      the wrapper and the rest of PATH, the node binary) is restored over the blank.
// Nothing on disk changes: every blank is an empty tmpfs in the agent's own mount namespace.

/** Host paths blanked for every run, relative to $HOME. Missing paths are skipped. Further
 *  directories (other runs, other clones, training data of other methods) are named with
 *  `AUTOSIM_SANDBOX_HIDE`. */
export const HOST_HIDDEN_PATHS = [
  // Provider session transcripts of every earlier call on this host. The adapter copies the
  // current call's own session into its working directory from inside the namespace, where the
  // blanked directory holds only that call's session.
  ".codex/sessions", ".claude/projects",
] as const;

let agentScratchCache: string | null = null;

/**
 * The per-run directory every agent working directory is created in.
 *
 * One per process (a run is one process), created on first use under the process scratch root and
 * removed at exit. `AUTOSIM_TEST_AGENT_SCRATCH` names an existing directory instead, which is then left in
 * place. The name is short on purpose: agent processes create AF_UNIX sockets below it, and a
 * socket path has a hard limit of about 107 bytes.
 */
export function agentScratchDir(env: NodeJS.ProcessEnv = process.env): string {
  const named = env.AUTOSIM_TEST_AGENT_SCRATCH;
  if (named) {
    mkdirSync(named, { recursive: true });
    return resolve(named);
  }
  if (agentScratchCache && existsSync(agentScratchCache)) return agentScratchCache;
  const dir = mkdtempSync(join(tmpdir(), "sa-"));
  agentScratchCache = dir;
  process.once("exit", () => {
    try { rmSync(dir, { recursive: true, force: true }); } catch { /* best effort at exit */ }
  });
  return dir;
}

export interface IsolationInputs {
  home: string | null;
  /** The checkout this framework runs from. */
  self: string;
  /** The run's own bundle, restored over the blanked results tree. */
  bundleDir?: string;
  /** The per-run agent scratch directory. */
  agentScratch: string;
  /** Shared scratch roots to blank (the process TMPDIR, the eval scratch root). */
  scratchRoots: string[];
  /** Directories the agent process must still reach (PATH entries, the node binary's directory). */
  needed: string[];
  /** Extra directories to blank (`AUTOSIM_SANDBOX_HIDE`, colon-separated). */
  extra: string[];
  /** Whether bwrap can re-bind a directory over a blanked parent on this host. */
  shadow: boolean;
}

interface IsolationPlan {
  /** The mount operations, in order. */
  args: string[];
  /** Directories and files blanked, for the log and the provenance record. */
  hidden: string[];
  /** Directories restored over a blank. */
  restored: string[];
  /** `shadow`: blank a tree and restore what is needed; `enumerated`: the host cannot re-bind, so
   *  only the entries beside the needed paths are blanked (entries created later are not covered). */
  mode: "shadow" | "enumerated";
}

function isDir(p: string): boolean {
  try { return statSync(p).isDirectory(); } catch { return false; }
}

/**
 * Resolve the mounts that limit one spawn to its own run. Pure over its inputs apart from `stat`
 * and, in `enumerated` mode, `readdir`, so both modes are testable against a fixture tree.
 */
export function planIsolationMounts(inp: IsolationInputs): IsolationPlan {
  const home = inp.home ? resolve(inp.home) : null;
  const self = resolve(inp.self);
  const bundle = inp.bundleDir ? resolve(inp.bundleDir) : null;
  const scratch = resolve(inp.agentScratch);
  const candidates = new Set<string>();
  for (const r of inp.scratchRoots) if (r) candidates.add(resolve(r));
  if (home) for (const rel of HOST_HIDDEN_PATHS) candidates.add(join(home, rel));
  if (bundle) candidates.add(dirname(bundle));
  for (const r of inp.extra) if (r) candidates.add(resolve(r));
  // What must survive: the run's own checkout, bundle and scratch, and every directory the agent
  // process has to reach.
  const keeps = [self, scratch, ...(bundle ? [bundle] : []), ...inp.needed.map((p) => resolve(p))];
  // Never blank a directory that holds the home directory itself or the filesystem root.
  const refused = (d: string): boolean => d === sep || (home !== null && contains(d, home));
  const hiddenRoots = [...candidates].filter((d) => isDir(d) && !refused(d))
    // A candidate that IS a kept path (the bundle's own directory, say) is not blanked.
    .filter((d) => !keeps.some((k) => k === d))
    // A candidate below another candidate is covered by it, unless a kept path lies between the two
    // (the results tree inside the restored checkout): then it needs its own blank.
    .filter((d, _, all) => !all.some((o) => o !== d && contains(o, d)
      && !keeps.some((k) => k !== o && contains(o, k) && contains(k, d))));
  const args: string[] = [];
  const hidden: string[] = [];
  const restored: string[] = [];
  if (inp.shadow) {
    // Every blank, then every restore below it; then blanks INSIDE a restored path (the run's own
    // results tree lives inside the restored checkout), then restores below those. Sorting by depth
    // gives exactly that order, because each operation only affects its own subtree.
    const ops: Array<{ path: string; op: "hide" | "keep" }> = [];
    const allHidden = [...candidates].filter((d) => isDir(d) && !refused(d) && !keeps.includes(d));
    for (const d of allHidden) ops.push({ path: d, op: "hide" });
    for (const k of new Set(keeps)) {
      if (allHidden.some((d) => contains(d, k) && d !== k) && isDir(k)) ops.push({ path: k, op: "keep" });
    }
    // Drop a blank that sits below another blank with no restore in between: it is already empty.
    const depth = (p: string): number => p.split(sep).length;
    ops.sort((a, b) => depth(a.path) - depth(b.path) || (a.op === "hide" ? -1 : 1));
    const emitted: Array<{ path: string; op: "hide" | "keep" }> = [];
    for (const o of ops) {
      // The innermost earlier operation that contains this path decides whether it is visible.
      const governing = [...emitted].reverse().find((e) => contains(e.path, o.path));
      if (o.op === "hide" && governing?.op === "hide") continue; // already blank
      if (o.op === "keep" && governing?.op !== "hide") continue; // already visible
      emitted.push(o);
      if (o.op === "hide") { args.push("--tmpfs", o.path); hidden.push(o.path); }
      else { args.push("--bind", o.path, o.path); restored.push(o.path); }
    }
    return { args, hidden, restored, mode: "shadow" };
  }
  // Degraded: blank the entries of each root that hold none of the kept paths, descending into the
  // ones that do.
  const blankExcept = (dir: string): void => {
    let entries: import("node:fs").Dirent[];
    try { entries = readdirSync(dir, { withFileTypes: true }); } catch { return; }
    for (const e of entries) {
      const p = join(dir, e.name);
      if (keeps.some((k) => k === p)) continue;
      if (keeps.some((k) => contains(p, k))) { if (e.isDirectory()) blankExcept(p); continue; }
      if (e.isDirectory()) { args.push("--tmpfs", p); hidden.push(p); }
      else if (e.isFile()) { args.push("--ro-bind", "/dev/null", p); hidden.push(p); }
    }
  };
  for (const d of hiddenRoots) {
    if (keeps.some((k) => contains(d, k))) blankExcept(d);
    else { args.push("--tmpfs", d); hidden.push(d); }
  }
  return { args, hidden, restored, mode: "enumerated" };
}

/** The directories a headless CLI install at `bin` needs inside the sandbox: the nearest
 *  `node_modules` directory above the file `bin` resolves to (the file's own directory when there is
 *  none), and the directory of `bin` itself when `bin` is a link. The resolved directory is spelled
 *  through `bin`'s own ancestors where it lies below one of them (a symlinked home or `/var` on macOS),
 *  because a restore counts only below a blank spelled the same way. */
export function headlessInstallRoots(bin: string): string[] {
  const given = resolve(bin);
  let real = given;
  try { real = realpathSync(given); } catch { /* a missing file restores its own directory */ }
  let root = dirname(real);
  for (let d = dirname(real); d !== dirname(d); d = dirname(d)) {
    if (basename(d) === "node_modules") { root = d; break; }
  }
  for (let a = dirname(given); ; a = dirname(a)) {
    let ra = a;
    try { ra = realpathSync(a); } catch { /* keep the spelling as given */ }
    if (root === ra) { root = a; break; }
    if (root.startsWith(ra + sep)) { root = a + root.slice(ra.length); break; }
    if (a === dirname(a)) break;
  }
  return real === given ? [root] : [root, dirname(given)];
}

/** The isolation plan for a spawn on this host. */
export function hostIsolationPlan(
  bundleDir: string | undefined, env: NodeJS.ProcessEnv, agentCommandDir?: string,
): IsolationPlan {
  const pathEntries = (env.PATH ?? "").split(delimiter).filter((p) => p.startsWith(sep));
  const needed = [...pathEntries, dirname(process.execPath)];
  if (agentCommandDir) needed.push(agentCommandDir);
  const py = env.AUTOSIM_EVAL_PYTHON;
  // The interpreter's whole environment (`<venv>/bin/python` → `<venv>`), not only its bin/.
  if (py) needed.push(dirname(dirname(resolve(py))));
  // The headless adapter (`adapters/headless.sh`) runs the binary AutoSim names in `AUTOSIM_HEADLESS_BIN`.
  // An npm install links `<prefix>/node_modules/.bin/headless` (or `<prefix>/bin/headless`) to a file
  // inside a `node_modules` tree, next to the package's dependencies: the nearest `node_modules`
  // directory above the resolved file is restored, and the link's own directory. A relative value (a
  // name looked up on PATH) restores nothing here.
  const headlessBin = env.AUTOSIM_HEADLESS_BIN;
  if (headlessBin && isAbsolute(headlessBin)) needed.push(...headlessInstallRoots(headlessBin));
  // The run's OWN evaluation scratch stays blank: the split-decode cache (`AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE`)
  // holds the decoded train and val windows WITH their targets, and the per-eval scratch root
  // (`AUTOSIM_EVAL_SCRATCH_DIR`) holds the request and response arrays of every evaluation. Only the
  // evaluator reads either, and it runs in the control plane outside this namespace. An agent that
  // can read them can rescore any program on every val window, so neither is restored over the
  // blanked scratch root, and the cache directory is blanked by name as well in case an operator put
  // it outside the scratch root. Read from this process's environment: these are the paths this run
  // acquired, and the agent environment no longer carries them (`buildAgentEnv`).
  return planIsolationMounts({
    home: env.HOME ?? null,
    self: selfCheckout(),
    bundleDir,
    agentScratch: agentScratchDir(env),
    scratchRoots: [tmpdir(), process.env.AUTOSIM_EVAL_SCRATCH_DIR ?? "", process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE ?? ""],
    needed,
    // Application directories, their repositories and their recorded data roots
    // (docs/applications.md), from this process's environment: the agent environment does not
    // carry `AUTOSIM_APP_DIR`.
    extra: [...(env.AUTOSIM_SANDBOX_HIDE ?? "").split(":").filter(Boolean), ...applicationHiddenRoots(process.env)],
    shadow: shadowRebindWorks(),
  });
}

/** The checkout this framework is RUNNING from (src/analysis/… or dist/analysis/… → root). */
function selfCheckout(): string {
  return resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
}

/** `a` contains `b` (or is `b`) — the test that keeps a blank from swallowing the run's own bundle. */
function contains(a: string, b: string): boolean {
  return b === a || b.startsWith(a.endsWith(sep) ? a : a + sep);
}

/** Memoised per process: one probe answers every spawn of a run. */
let shadowRebindCache: boolean | null = null;

/**
 * Can this host blank a directory and re-bind one of its own children over the blank?
 *
 * That ordering is what lets the isolation blank a whole tree (a results tree, a scratch root) and
 * restore the run's own directory over it, which also covers a sibling that does not exist yet. It
 * works because bubblewrap resolves a bind SOURCE in the original mount namespace (under its private
 * `/oldroot`) rather than through the tmpfs it has just mounted in the new one.
 *
 * Probed rather than assumed: if the re-bind did not work the spawn would fail outright. A host that
 * fails the probe falls back to blanking the enumerable siblings. Tests set
 * `AUTOSIM_TEST_SANDBOX_SHADOW=on` to assert the mechanism without probing (how the argv is tested on
 * a host without bubblewrap).
 *
 * The probe's verdict must not depend on how a coreutil formats its output (BSD `wc` pads its count
 * and GNU `wc` does not), so the child prints two fixed tokens of its own and the verdict is a
 * byte comparison.
 */
const SHADOW_PROBE_OK = "KEPT|GONE";

/** The probe's shell program. `KEPT` proves the re-bind restored the child; `GONE` proves the tmpfs
 *  over its parent really applied. */
function shadowProbeScript(dir: string, own: string): string {
  return `cat ${own}/marker 2>/dev/null; printf '|';`
    + ` if [ -e ${dir}/sibling/answer ]; then printf 'LEAK'; else printf 'GONE'; fi`;
}

/** The probe's verdict, byte-exact. Exported so it is testable without a namespace. */
function shadowProbeVerdict(out: string): boolean {
  return out.trim() === SHADOW_PROBE_OK;
}

function shadowRebindWorks(): boolean {
  if (process.env.AUTOSIM_TEST_SANDBOX_SHADOW === "on") return true;
  if (shadowRebindCache !== null) return shadowRebindCache;
  let ok = false;
  const dir = mkdtempSync(join(tmpdir(), "autosim-shadowprobe-"));
  try {
    const own = join(dir, "own");
    mkdirSync(own);
    writeFileSync(join(own, "marker"), "KEPT");
    mkdirSync(join(dir, "sibling"));
    writeFileSync(join(dir, "sibling", "answer"), "leaked");
    const out = execFileSync("bwrap", [
      "--bind", "/", "/",
      "--tmpfs", dir,          // blank the tree ...
      "--bind", own, own,      // ... and restore one child of it
      "--dev-bind", "/dev", "/dev", "--proc", "/proc", "--die-with-parent",
      "--", "sh", "-c", shadowProbeScript(dir, own),
    ], { encoding: "utf8", timeout: 10_000, stdio: ["ignore", "pipe", "ignore"] });
    ok = shadowProbeVerdict(out);
  } catch {
    ok = false; // no bwrap, or the pattern is not supported here
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
  shadowRebindCache = ok;
  return ok;
}

// ── EVERY RUN: the RUN'S OWN BUNDLE holds per-window truth and every other call's record ───────
//
// The agent can find the bundle directory (the shim's audit line names `tool_calls.log` in it).
// Inside it:
//   rollouts/<dataset>-v<n>@….npz  →  `truth_0..2`, the val targets of the first retained windows
//   views/<version>/…              →  the application's plots and data series of truth and prediction
//   attempts/<id>/                 →  other calls' prompts, replies, event records, agent logs and
//                                     residual PNGs
//   trace.jsonl / run.json / metrics.json  →  per-attempt scores
//   seed.json / application-seed.json  →  the full seed: every dataset's access code, rubric and
//                                         references (`--seed` file copied into the run directory,
//                                         or the seed `autosim run --app` writes there)
// The framework passes each call what it is designed to see through its prompt and the read-only
// `autosim` shim; the generation call's images are rendered parent-side into its working directory
// before the spawn. So nothing an agent is meant to have comes from these paths. Without the
// masking, selection calls load `rollouts/*.npz`, read other attempts' replies and event records,
// and rescore programs on val, so the masking applies to every run.
//
// These are PARENT artifacts, so they are hidden from the agent's namespace rather than renamed.
// Hiding leaves trace.jsonl, the KB and every filename REAL for the parent, the exporter and
// post-hoc analysis.
export const AGENT_HIDDEN_BUNDLE_DIRS = ["attempts", "rollouts", "views"] as const;
// Files cannot be tmpfs'd; bind /dev/null over them so a read returns empty. `tool_calls.log` is
// deliberately NOT here: the agent's `autosim` shim appends its audit line to it from inside the
// namespace. The KB files are blanked too, in their own list below.
export const AGENT_HIDDEN_BUNDLE_FILES = [
  "trace.jsonl", "run.json", "seed.json", "application-seed.json", "metrics.json", "summary.md",
  "result.json",
] as const;
/** The run's KB files, blanked in every agent namespace. The bundle is otherwise writable there,
 *  so a visible `kb.sqlite` could be opened for writing (`sqlite3 "$KB" "UPDATE ..."`), scores
 *  included, and read without the shim's held-out filter. A call with the `autosim` shim reads a
 *  per-call copy outside the bundle (`agentKbView.ts`), so nothing in the namespace needs these
 *  files. The `-wal` and `-shm` files are blanked with the main file: the WAL holds the latest
 *  committed pages, and a writable `-wal` would let a process append frames that SQLite applies
 *  when it next recovers the database. They exist for the whole run, because the run holds the KB
 *  open in WAL mode; a side file that is absent at spawn time cannot be bound and stays absent. */
const AGENT_KB_FILES = ["kb.sqlite", "kb.sqlite-wal", "kb.sqlite-shm"] as const;

/** bwrap mount arguments that blank the per-attempt and per-window artifacts of a run bundle and
 *  its KB files. Applied on every spawn, after the bundle is restored over its blanked results
 *  tree. */
export function agentBundleMounts(bundleDir: string): { args: string[]; hidden: string[] } {
  const args: string[] = [];
  const hidden: string[] = [];
  // `analysis-content/` holds generated mappings and discoveries and is hidden so search calls never
  // read generated summaries. `problem/` holds the goal metric code and its check on training cases;
  // the search agents see the metrics' names, units and directions in their prompts only.
  for (const name of [...AGENT_HIDDEN_BUNDLE_DIRS, CONTENT_DIR, PROBLEM_DIR]) {
    const p = join(bundleDir, name);
    if (!existsSync(p)) continue;
    args.push("--tmpfs", p);
    hidden.push(p);
  }
  for (const name of [...AGENT_HIDDEN_BUNDLE_FILES, ...AGENT_KB_FILES]) {
    const p = join(bundleDir, name);
    if (!existsSync(p)) continue;
    args.push("--ro-bind", "/dev/null", p);
    hidden.push(p);
  }
  return { args, hidden };
}

/** bwrap present AND unprivileged user namespaces usable. */
export function bwrapAvailable(): boolean {
  try {
    execFileSync("bwrap", ["--ro-bind", "/", "/", "--unshare-net", "true"], {
      stdio: "ignore",
      timeout: 10_000,
    });
    return true;
  } catch {
    return false;
  }
}

export interface ReadOnlyMount {
  source: string;
  target: string;
}

interface WrappedCommand {
  command: string;
  args: string[];
  sandboxed: boolean;
  reason: string;
  /** The isolation mounts (see `planIsolationMounts`). `hidden` also lists the own-bundle
   *  artifacts masked by `agentBundleMounts`. Null when not sandboxed. */
  isolation: IsolationPlan | null;
}

/** The resolved mounts for one sandboxed spawn: everything `wrapAgentCommand` returns once bwrap is
 *  known to be available. */
interface AgentSpawnPlan {
  args: string[];
  isolation: IsolationPlan;
}

/**
 * Resolve the bwrap argv for one spawn without checking that bwrap exists, so the mount list is
 * testable on a host without bubblewrap.
 *
 * Mount order: the whole host, the dataset roots blanked, the run isolation (blanks, then the
 * restores of the checkout, the agent scratch directory and the run's bundle), and last the
 * own-bundle masking (`agentBundleMounts`), which must follow every restore of the bundle or the
 * restore would undo it.
 */
export function planAgentSpawn(
  agent: string, workdir: string, bundleDir?: string,
  env: NodeJS.ProcessEnv = process.env, agentCommandDir?: string,
  readOnlyMounts: readonly ReadOnlyMount[] = [],
): AgentSpawnPlan {
  const isolation = hostIsolationPlan(bundleDir, env, agentCommandDir);
  const bundle = bundleDir ? agentBundleMounts(resolve(bundleDir)) : { args: [], hidden: [] };
  const args = bwrapArgs(agent, workdir, isolation.args, bundle.args, readOnlyMounts);
  return { args, isolation: { ...isolation, hidden: [...isolation.hidden, ...bundle.hidden] } };
}

/**
 * Whether an agent's own `autosim observe` call can read the dataset. Inside the agent's bubblewrap
 * namespace the dataset roots (and an application's data roots) are empty, so the observation tools,
 * which execute the dataset's access code, fail there; the prompts then leave the commands out and
 * the framework's own measurements are the evidence. True without the sandbox (disabled, or no
 * bubblewrap on this host).
 */
export function agentObserveReadsData(sandbox?: boolean, env: NodeJS.ProcessEnv = process.env): boolean {
  const enabled = sandbox ?? env.AUTOSIM_AGENT_SANDBOX !== "none";
  return !(enabled && bwrapAvailable());
}

/**
 * Wrap a bare agent command so the dataset directories are hidden. Returns the
 * bare command unchanged when sandboxing is disabled or bwrap is unavailable.
 *
 * Every agent is limited to its own run (`hostIsolationPlan`) and loses its bundle's per-attempt and
 * per-window artifacts (`agentBundleMounts`).
 */
export function wrapAgentCommand(
  agent: string, workdir: string, enabled: boolean, bundleDir?: string,
  env: NodeJS.ProcessEnv = process.env, agentCommandDir?: string,
  readOnlyMounts: readonly ReadOnlyMount[] = [],
): WrappedCommand {
  const bare = { command: agent, args: [], sandboxed: false, isolation: null };
  if (!enabled) return { ...bare, reason: "disabled" };
  if (!bwrapAvailable()) return { ...bare, reason: "bwrap-unavailable" };
  const { args, isolation } = planAgentSpawn(agent, workdir, bundleDir, env, agentCommandDir, readOnlyMounts);
  return { command: "bwrap", args, sandboxed: true, reason: "bwrap", isolation };
}

/** The bwrap argv, built from resolved mount lists. Separated from `wrapAgentCommand` so the mount
 *  list is testable on a host without bwrap. */
export function bwrapArgs(
  agent: string, workdir: string, isolation: string[] = [], bundle: string[] = [],
  readOnlyMounts: readonly ReadOnlyMount[] = [],
): string[] {
  return [
    "--bind", "/", "/", // full host read/write ...
    // ... except everything outside this run and the data roots (blanks and restores, in order).
    ...isolation,
    // ... then the own-bundle masking, which MUST follow every mount above that could restore the
    // bundle.
    ...bundle,
    // ... then read-only workspaces (e.g. staged train_data), placed AFTER isolation/bundle so
    // scratch/tmpfs blanks cannot mask them.
    ...readOnlyMounts.flatMap((m) => ["--ro-bind", m.source, m.target]),
    "--dev-bind", "/dev", "/dev",
    "--proc", "/proc",
    "--chdir", workdir,
    "--die-with-parent",
    "--", agent,
  ];
}
