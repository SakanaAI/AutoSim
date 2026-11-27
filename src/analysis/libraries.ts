// Detect which curated scientific libraries actually import in the data-plane env,
// so the agent prompt advertises only what is present (this closes the env gap
// that makes agents try-and-fail on absent libraries). Best-effort: any failure
// returns [] and the prompt falls back to its static, caveated list.

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { closeSync, mkdirSync, openSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

import { evalPython, pyDir } from "../util/pythonPlane.js";

/** Directory for cached probe output of one test session. The test suite sets it (every
 *  `autosim run` a test starts would otherwise repeat the probes: the Julia one starts one Python
 *  and juliacall per package); entries are keyed by the interpreter path and the Julia variables. */
export const PROBE_CACHE_ENV = "AUTOSIM_TEST_PROBE_CACHE_DIR";
/** A JSON file `{<probe command>: <stdout>}` that answers those probes without running them. For
 *  tests whose expected prompts were recorded on one machine: the answer of that machine is fixed,
 *  so the prompt does not depend on the Python of the machine that tests. */
export const PROBE_ANSWERS_ENV = "AUTOSIM_TEST_PROBE_ANSWERS";

/** Where each probe answer of this process came from (run.json `env.libraryProbes`). */
interface ProbeProvenance {
  command: string;
  /** `hit`: read from the test session's cache; `miss`: probed and cached; `uncached`: probed and
   *  not cacheable (failed probe, timeouts); `off`: probed, no cache (outside a test session);
   *  `pinned`: answered by `AUTOSIM_TEST_PROBE_ANSWERS`. */
  cache: "hit" | "miss" | "uncached" | "off" | "pinned";
  /** When the answer was probed (for a hit: when the cached answer was). */
  probedAt: string;
  /** How long the probe took (for a hit: the original probe). */
  probeSeconds: number;
  key?: string;
  file?: string;
}
const provenance: ProbeProvenance[] = [];
export function probeProvenance(): ProbeProvenance[] { return provenance.map((p) => ({ ...p })); }
/** The entries recorded since the last call, removed (one run's probes). */
export function takeProbeProvenance(): ProbeProvenance[] { return provenance.splice(0); }

interface CacheEntry { schema: "autosim-probe-cache/1"; command: string; key: string; probedAt: string; probeSeconds: number; stdout: string }

/** The cache file for one probe in a test session, or undefined outside one: the key is the
 *  interpreter path and the Julia variables. */
function cacheLocation(py: string, command: string): { file: string; key: string } | undefined {
  const session = process.env[PROBE_CACHE_ENV];
  if (!session) return undefined;
  const material = JSON.stringify([py, command, process.env.JULIA_DEPOT_PATH ?? "",
    process.env.AUTOSIM_JULIA_DEPOT ?? "", process.env.PYTHON_JULIAPKG_PROJECT ?? ""]);
  const key = createHash("sha256").update(material).digest("hex").slice(0, 32);
  return { file: join(session, `${command}-${key}.json`), key };
}

function readEntry(file: string, command: string): CacheEntry | undefined {
  try {
    const e = JSON.parse(readFileSync(file, "utf8")) as CacheEntry;
    return e.schema === "autosim-probe-cache/1" && e.command === command && typeof e.stdout === "string" ? e : undefined;
  } catch {
    return undefined;
  }
}

/** stdout of `python -m autosim_eval <command>`, from the cache when it holds an answer for the same
 *  environment. A failed probe, or one `cacheable` rejects, is not cached. One probe at a time per
 *  key: runs (or test files) started together wait for the first answer. */
function probeStdout(py: string, command: string, timeout: number, cacheable: (out: string) => boolean = () => true): string {
  const t0 = Date.now();
  const run = () => execFileSync(py, ["-m", "autosim_eval", command], {
    cwd: pyDir(), encoding: "utf8", timeout, stdio: ["ignore", "pipe", "ignore"],
  });
  const record = (cache: ProbeProvenance["cache"], probedAt: string, probeSeconds: number, loc?: { file: string; key: string }) =>
    provenance.push({ command, cache, probedAt, probeSeconds, ...(loc ? { key: loc.key, file: loc.file } : {}) });
  const answers = process.env[PROBE_ANSWERS_ENV];
  if (answers) {
    const pinned = (JSON.parse(readFileSync(answers, "utf8")) as Record<string, unknown>)[command];
    if (typeof pinned === "string") {
      record("pinned", new Date(t0).toISOString(), 0);
      return pinned;
    }
  }
  const loc = cacheLocation(py, command);
  if (!loc) {
    const out = run();
    record("off", new Date(t0).toISOString(), (Date.now() - t0) / 1000);
    return out;
  }
  const hit = () => {
    const e = readEntry(loc.file, command);
    if (e) record("hit", e.probedAt, e.probeSeconds, loc);
    return e?.stdout;
  };
  const early = hit();
  if (early !== undefined) return early;
  mkdirSync(dirname(loc.file), { recursive: true });
  const lock = `${loc.file}.lock`;
  let fd: number | undefined;
  while (fd === undefined) {
    try {
      fd = openSync(lock, "wx");
    } catch {
      const waited = hit();
      if (waited !== undefined) return waited;
      try {
        if (Date.now() - statSync(lock).mtimeMs > timeout + 60_000) rmSync(lock, { force: true });
      } catch { /* the holder just released it */ }
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 250);
    }
  }
  try {
    const again = hit();
    if (again !== undefined) return again;
    const started = Date.now();
    const out = run();
    const seconds = (Date.now() - started) / 1000;
    const probedAt = new Date(started).toISOString();
    if (!cacheable(out)) {
      record("uncached", probedAt, seconds, loc);
      return out;
    }
    const entry: CacheEntry = { schema: "autosim-probe-cache/1", command, key: loc.key, probedAt, probeSeconds: seconds, stdout: out };
    const tmp = `${loc.file}.${process.pid}.tmp`;
    writeFileSync(tmp, JSON.stringify(entry));
    renameSync(tmp, loc.file);
    record("miss", probedAt, seconds, loc);
    return out;
  } finally {
    closeSync(fd);
    rmSync(lock, { force: true });
  }
}

export function detectLibraries(python?: string): string[] {
  const py = python ?? evalPython();
  try {
    // pysr import warms Julia on first call; one-time per run. A report in which an import hit its
    // cap is not reused.
    const out = probeStdout(py, "libraries", 120_000, (text) => {
      const l = text.split("\n").reverse().find((x) => x.includes('"available"'));
      try {
        return Boolean(l) && !((JSON.parse(l!) as { timedOut?: unknown[] }).timedOut?.length);
      } catch {
        return false;
      }
    });
    // The JSON {"available": [...]} is the last stdout line (juliapkg noise precedes it).
    const line = out.split("\n").reverse().find((l) => l.includes('"available"'));
    const parsed = line ? (JSON.parse(line) as { available?: unknown }) : {};
    return Array.isArray(parsed.available) ? (parsed.available as string[]) : [];
  } catch {
    return [];
  }
}

/** What `autosim_eval julia-libraries` found in the eval sandbox's own Julia project/depot.
 *  `available` and `unavailable` together cover the curated set; BOTH are advertised, because a
 *  silent omission does not stop an agent reaching for a package (attempts die at `using Trixi`
 *  when Trixi is not loadable). Both empty = the
 *  probe did not run — the caller must fall back rather than claim nothing is available. */
export interface JuliaLibraryReport {
  available: string[];
  unavailable: string[];
  /** Per-package ALGORITHM reachability, probed with `isdefined` inside the same subprocess as the
   *  package's own `using`. A package that loads is not the same as an algorithm you can call:
   *  `OrdinaryDiffEq` exposes `SplitODEProblem` while every IMEX algorithm that solves one lives in
   *  a package the curated project does not carry, so a candidate constructs the problem and dies
   *  at `solve`. Absent/empty = the symbol half was NOT probed (an older data plane, or an
   *  unreadable child) — never "nothing is reachable". */
  symbols?: Record<string, { available: string[]; unavailable: string[] }>;
  /** The project Julia ITSELF reports as active (`Base.active_project()`), not a path the caller
   *  guessed: the juliapkg per-venv project (or the one `PYTHON_JULIAPKG_PROJECT` names), which is
   *  the environment the candidate actually runs in. */
  project?: string | null;
  depot?: string | null;
  /** Julia's own version string, e.g. "1.12.6". */
  version?: string | null;
  /** Hashes of the ACTIVE Project.toml / Manifest.toml. `run.json` records the manifest hash beside
   *  `packageLockHash`, so a bundle can state which side of an environment change it ran on. */
  projectSha256?: string | null;
  manifestSha256?: string | null;
}

/** Julia packages that actually load where the CANDIDATE runs (the eval sandbox's project + depot).
 *  Mirrors `detectLibraries`: one subprocess per package inside the data plane, generous timeout
 *  (a first `using` may precompile), run once per run and only on a `--simulation-lang julia` run.
 *  Best-effort: any failure returns two empty lists, which the prompt reads as "unprobed". */
export function detectJuliaLibraries(python?: string): JuliaLibraryReport {
  const py = python ?? evalPython();
  const empty: JuliaLibraryReport = { available: [], unavailable: [] };
  try {
    // The identity probe plus 17 packages x the data plane's own per-package cap
    // (120 s, `py/autosim_eval/cli.py`) is 2,160 s, plus slack. A blown outer timeout loses the
    // WHOLE report, so it must exceed the inner budget.
    // A report with `error` (juliacall did not start) or with packages that hit the per-package cap
    // (a slow first precompile) is not reused: the next run probes again.
    const out = probeStdout(py, "julia-libraries", 2_400_000, (text) => {
      const l = text.split("\n").reverse().find((x) => x.includes('"julia"'));
      try {
        const j = (l ? JSON.parse(l) : {}) as { julia?: { error?: unknown; timedOut?: unknown[] } };
        return Boolean(j.julia) && !j.julia!.error && !(j.julia!.timedOut?.length);
      } catch {
        return false;
      }
    });
    const line = out.split("\n").reverse().find((l) => l.includes('"julia"'));
    const parsed = line ? (JSON.parse(line) as { julia?: Partial<JuliaLibraryReport> & { error?: string } }) : {};
    const julia = parsed.julia;
    // `error` = juliacall could not start an embedded Julia at all, so "everything unavailable"
    // would be a fabrication, not a measurement. Report unprobed instead.
    if (!julia || julia.error) return empty;
    const text = (value: unknown): string | null => (typeof value === "string" && value ? value : null);
    return {
      available: Array.isArray(julia.available) ? julia.available : [],
      unavailable: Array.isArray(julia.unavailable) ? julia.unavailable : [],
      symbols: parseSymbols(julia.symbols),
      project: text(julia.project),
      depot: text(julia.depot),
      version: text(julia.version),
      projectSha256: text(julia.projectSha256),
      manifestSha256: text(julia.manifestSha256),
    };
  } catch {
    return empty;
  }
}

function parseSymbols(raw: unknown): JuliaLibraryReport["symbols"] {
  if (!raw || typeof raw !== "object") return undefined;
  const out: NonNullable<JuliaLibraryReport["symbols"]> = {};
  for (const [name, value] of Object.entries(raw as Record<string, unknown>)) {
    const entry = value as { available?: unknown; unavailable?: unknown } | null;
    if (!entry || typeof entry !== "object") continue;
    if (!Array.isArray(entry.available) || !Array.isArray(entry.unavailable)) continue;
    out[name] = { available: entry.available as string[], unavailable: entry.unavailable as string[] };
  }
  return Object.keys(out).length > 0 ? out : undefined;
}

/** Integrators that can solve a `SplitODEProblem`. This is a CLASSIFICATION of names, never a claim
 *  about the environment: whether any of them is reachable comes from the probe, and a name absent
 *  from the probe's own curated list is ignored below rather than counted as missing. So a stale
 *  entry here can only mis-group a name — it can never fabricate an availability verdict, which is
 *  the failure mode of a hardcoded package snapshot. */
const JULIA_SPLIT_SOLVERS = ["SBDF2", "SBDF3", "SBDF4", "IMEXEuler", "CNAB2", "CNLF2",
                             "KenCarp3", "KenCarp4", "KenCarp47", "TRBDF2", "ETDRK2", "ETDRK4"];
export const JULIA_SPLIT_PROBLEM = "SplitODEProblem";

interface JuliaAlgorithmFacts {
  /** True when at least one package reported a symbol verdict — i.e. the algorithm half ran. */
  probed: boolean;
  /** Per available package, in probe order: which curated symbols were reachable and which not. */
  perPackage: { name: string; available: string[]; unavailable: string[] }[];
  /** The packages from which `SplitODEProblem` is actually constructible here. */
  splitProblemFrom: string[];
  /** Split/IMEX integrator names that were probed, and the reachable subset of them. */
  splitSolversProbed: string[];
  splitSolversAvailable: string[];
  /** The measured trap: the problem type is constructible, split solvers WERE probed, and none of
   *  them is reachable — so the idiomatic formulation compiles and then dies at `solve`. False the
   *  moment the environment gains one, with no edit here. */
  splitTrap: boolean;
}

/** Reduce a probe report to the algorithm facts the prompt and the skill both render. One source,
 *  two registers — so the two surfaces cannot drift into saying different things about one probe. */
export function juliaAlgorithmFacts(probe?: JuliaLibraryReport): JuliaAlgorithmFacts {
  const empty: JuliaAlgorithmFacts = {
    probed: false, perPackage: [], splitProblemFrom: [],
    splitSolversProbed: [], splitSolversAvailable: [], splitTrap: false,
  };
  const symbols = probe?.symbols;
  if (!probe || !symbols) return empty;
  const perPackage = probe.available
    .filter((name) => symbols[name])
    .map((name) => ({ name, available: symbols[name]!.available, unavailable: symbols[name]!.unavailable }));
  if (perPackage.length === 0) return empty;
  const reachable = new Set(perPackage.flatMap((p) => p.available));
  const probedNames = new Set(perPackage.flatMap((p) => [...p.available, ...p.unavailable]));
  const splitSolversProbed = JULIA_SPLIT_SOLVERS.filter((s) => probedNames.has(s));
  const splitSolversAvailable = splitSolversProbed.filter((s) => reachable.has(s));
  const splitProblemFrom = perPackage.filter((p) => p.available.includes(JULIA_SPLIT_PROBLEM)).map((p) => p.name);
  return {
    probed: true,
    perPackage,
    splitProblemFrom,
    splitSolversProbed,
    splitSolversAvailable,
    // All three conjuncts are load-bearing: without the second, a probe that never asked about
    // split solvers would report the trap from silence.
    splitTrap: splitProblemFrom.length > 0 && splitSolversProbed.length > 0 && splitSolversAvailable.length === 0,
  };
}

