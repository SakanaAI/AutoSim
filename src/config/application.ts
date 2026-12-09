// Application directories (`AUTOSIM_APP_DIR`, `autosim run --app`) as the TypeScript control plane
// sees them (docs/applications.md).
//
// An application registers its datasets from a directory inside its own repository; the Python data
// plane loads it (`py/dataset_registry.py`, `load_application`) and merges the datasets into the
// registry, so seeding, evaluation, observation and media need nothing from this side. This module
// covers what the control plane reads from the same directories:
//
//   - provenance: which directory, repository and commit a run used (`run.json` `applications`);
//   - the roots the agent sandbox hides (each directory, its repository, the data roots the seed
//     records);
//   - metric display files `<app dir>/metrics/<kind>.json`, which say how the values a dataset's
//     metric hook reports are shown in the agent prompts and the trace
//     (`src/analysis/forecastSkill.ts`).
//
// With no application loaded every function returns nothing. The directories hold code and text
// only; nothing here reads data.

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, realpathSync, statSync } from "node:fs";
import { delimiter, join, relative, resolve, sep } from "node:path";
import { z } from "zod";

export const APP_DIR_ENV = "AUTOSIM_APP_DIR";

/** The application directories named by `AUTOSIM_APP_DIR` (path-delimiter separated), resolved and
 *  de-duplicated in order. */
export function applicationDirs(env: NodeJS.ProcessEnv = process.env): string[] {
  const out: string[] = [];
  for (const p of (env[APP_DIR_ENV] ?? "").split(delimiter)) {
    const t = p.trim();
    if (!t) continue;
    // Symlinks resolved as `pathlib.Path.resolve` does, so both planes name a directory alike.
    const r = existsSync(t) ? realpathSync(t) : resolve(t);
    if (!out.includes(r)) out.push(r);
  }
  return out;
}

/**
 * Apply `autosim run --app <dir>` to this process: `AUTOSIM_APP_DIR` becomes the given directories, so
 * every subprocess (evaluator, observation, media) loads them. Refuses a value that disagrees with an
 * already exported `AUTOSIM_APP_DIR`, and a directory without `__init__.py`. Returns the resolved list.
 */
export function applyAppOption(dirs: readonly string[], env: NodeJS.ProcessEnv = process.env): string[] {
  const wanted = applicationDirs({ [APP_DIR_ENV]: dirs.join(delimiter) });
  if (wanted.length === 0) return applicationDirs(env);
  const existing = applicationDirs(env);
  if (existing.length > 0 && existing.join(delimiter) !== wanted.join(delimiter)) {
    throw new Error(`--app ${wanted.join(delimiter)} disagrees with ${APP_DIR_ENV}=${existing.join(delimiter)}`);
  }
  for (const d of wanted) {
    if (!existsSync(join(d, "__init__.py"))) throw new Error(`--app ${d}: not an application directory (no __init__.py)`);
  }
  env[APP_DIR_ENV] = wanted.join(delimiter);
  resetApplicationDisplays();
  return wanted;
}

interface ApplicationProvenance {
  dir: string;
  /** Top level of the Git repository holding the directory, or null outside Git. */
  repository: string | null;
  remote: string | null;
  gitCommit: string | null;
  /** True when Git lists a change inside the directory (interpreter caches excluded); null outside Git. */
  gitDirty: boolean | null;
  /** SHA-256 over the directory's files (`applicationContentSha256`). */
  contentSha256: string;
}

function git(dir: string, args: string[]): string | null {
  try {
    return execFileSync("git", ["-C", dir, ...args], {
      encoding: "utf8", stdio: ["ignore", "pipe", "ignore"], timeout: 20_000,
    }).replace(/\s+$/, "");
  } catch {
    return null;
  }
}

const HASH_SKIP_DIRS = new Set(["__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".git"]);
const HASH_SKIP_FILES = new Set([".DS_Store"]);
const isCachePath = (rel: string): boolean => {
  const parts = rel.trim().replace(/^"|"$/g, "").split("/").filter(Boolean);
  return parts.some((p) => HASH_SKIP_DIRS.has(p)) || HASH_SKIP_FILES.has(parts.at(-1) ?? "") || rel.trim().endsWith(".pyc");
};

/**
 * SHA-256 over the files of an application directory: files in byte order of their relative POSIX
 * paths, each contributing `<relative path> NUL <bytes> NUL`; caches skipped. `run.json` records it
 * for each application directory of the run.
 */
export function applicationContentSha256(dir: string): string {
  const files: { rel: Buffer; path: string }[] = [];
  const walk = (d: string): void => {
    for (const e of readdirSync(d, { withFileTypes: true })) {
      const p = join(d, e.name);
      if (e.isDirectory()) {
        if (!HASH_SKIP_DIRS.has(e.name)) walk(p);
      } else if (e.isFile() && !HASH_SKIP_FILES.has(e.name) && !e.name.endsWith(".pyc")) {
        files.push({ rel: Buffer.from(relative(dir, p).split(sep).join("/")), path: p });
      }
    }
  };
  walk(dir);
  files.sort((a, b) => Buffer.compare(a.rel, b.rel));
  const h = createHash("sha256");
  const nul = Buffer.from([0]);
  for (const f of files) h.update(Buffer.concat([f.rel, nul, readFileSync(f.path), nul]));
  return h.digest("hex");
}

/** Directory, repository, commit, working-tree state and content digest of one directory. */
export function directoryProvenance(dir: string): ApplicationProvenance {
  const status = git(dir, ["status", "--porcelain", "--untracked-files=all", "--", "."]);
  const changed = status === null ? null : status.split("\n")
    .map((l) => l.trim().split(/\s+/).slice(1).join(" ")).filter((p) => p && !isCachePath(p));
  return {
    dir,
    repository: git(dir, ["rev-parse", "--show-toplevel"]) || null,
    remote: git(dir, ["config", "--get", "remote.origin.url"]) || null,
    gitCommit: git(dir, ["rev-parse", "HEAD"]) || null,
    gitDirty: changed === null ? null : changed.length > 0,
    contentSha256: applicationContentSha256(dir),
  };
}

/** Provenance of every loaded application directory (empty without one). */
export function applicationProvenance(env: NodeJS.ProcessEnv = process.env): ApplicationProvenance[] {
  return applicationDirs(env).map(directoryProvenance);
}

/** Data roots the seed records for its applications (`applications[].dataRoots`), registered by
 *  `autosim run` after it reads the seed, so the agent sandbox can hide them. */
let seedDataRoots: string[] = [];
export function registerSeedApplications(apps: readonly { dataRoots?: readonly string[] }[] | undefined): void {
  seedDataRoots = [...new Set((apps ?? []).flatMap((a) => a.dataRoots ?? []))];
}

/**
 * Directories the agent sandbox blanks on behalf of the loaded applications: each application
 * directory, the Git repository holding it (an application repository can keep raw data with
 * held-out periods beside its code), and the data roots the seed recorded. Empty without one.
 */
export function applicationHiddenRoots(env: NodeJS.ProcessEnv = process.env): string[] {
  const dirs = applicationDirs(env);
  const candidates: (string | null)[] = [];
  for (const d of dirs) {
    candidates.push(d, git(d, ["rev-parse", "--show-toplevel"]));
  }
  candidates.push(...seedDataRoots);
  const out: string[] = [];
  for (const r of candidates) {
    if (r && !out.includes(r) && isDirectory(r)) out.push(r);
  }
  return out;
}

function isDirectory(p: string): boolean {
  try { return statSync(p).isDirectory(); } catch { return false; }
}

// ── Metric display files ─────────────────────────────────────────────────────────────────────────

const VAL_KEY = /^val[A-Z_]/;
const metricName = z.string().regex(VAL_KEY, "metric names start with 'val' and a capital or '_'");
const PromptLine = z.union([z.string(), z.object({ text: z.string(), optional: z.boolean().default(false) })]);

/** Entry keys of an earlier file format; a file that still has one is refused with the key's name. */
const REMOVED_METRIC_KEYS = ["enabled", "proposedBy"] as const;

/**
 * A metric defined by the problem (`metrics` of a display file): computed by the evaluator from one
 * function of `<kind>.py` per metric (`py/autosim_eval/problem_metrics.py`), or, with `builtin`, a
 * metric of the comparison harness (for example `valRmse`) that the file only describes.
 */
export const ProblemMetric = z.preprocess((entry, ctx) => {
  if (entry && typeof entry === "object") {
    for (const key of REMOVED_METRIC_KEYS) {
      if (key in entry) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: `the key '${key}' was removed (every listed metric is computed); delete it from the entry`,
        });
      }
    }
  }
  return entry;
}, z.object({
  name: metricName,
  /** Short display name, for example "RMSE". */
  title: z.string().default(""),
  description: z.string().default(""),
  unit: z.string().default(""),
  /** `none`: a reported value with no better end; only for a `builtin` entry (the evaluator refuses
   *  it on a computed metric). */
  direction: z.enum(["lower", "higher", "none"]).default("lower"),
  function: z.string().default(""),
  aggregate: z.enum(["mean", "median", "min", "max"]).default("mean"),
  builtin: z.boolean().default(false),
}));
export type ProblemMetric = z.infer<typeof ProblemMetric>;

/** Switches of the comparison harness's penalty facets; true (default) keeps today's behavior. */
const PenaltySwitches = z.object({
  dynamics: z.boolean().default(true),
  variance: z.boolean().default(true),
}).strict();

/** The reader's label of a problem metric: its title (else description), unit and better direction. */
function problemMetricLabel(m: ProblemMetric): string {
  const unit = m.unit ? `, ${m.unit}` : "";
  return m.direction === "none"
    ? `${m.title || m.description || m.name} (reported value${unit})`
    : `${m.title || m.description || m.name} (${m.direction} is better${unit})`;
}

/**
 * A metric display file (`<app dir>/metrics/<kind>.json`). `keys` are the metric names the hook
 * reports, in display order (the Python evaluator reads the same list). Templates name a metric as
 * `{key}` or `{key:spec}` (`.Nf`, `.Ng`, `d`); a missing or non-finite value renders `n/a`.
 * The enabled computed entries of `metrics` join `keys` (after the listed ones) and get a label
 * from their title or description, so a file that defines metrics needs no `keys`. A file whose
 * metrics are all disabled or builtin reports no key (RMSE only) and still carries `penalties`.
 */
const MetricDisplayFile = z.object({
  keys: z.array(metricName).default([]),
  metrics: z.array(ProblemMetric).default([]),
  penalties: PenaltySwitches.default({}),
  /** Reader's labels (version record metrics, summary rows). A `valRmse` label replaces the generic
   *  one. */
  labels: z.record(z.string(), z.string()).default({}),
  /** Default format of a placeholder without a spec. */
  format: z.string().regex(/^(\.\d+[fg]|d)$/).default(".2f"),
  prompt: z.object({
    /** Printed once above a tree whose rows carry the facet. */
    legend: z.string().default(""),
    /** One compact template per tree row. */
    facet: z.string().default(""),
    /** The block under the parent's RMSE in the generation prompt. */
    lines: z.array(PromptLine).default([]),
    /** [label, key] rows of the summary call's measurement table; default one row per key. */
    rows: z.array(z.tuple([z.string(), z.string()])).optional(),
    /** Best-so-far lines; `direction` says which end is better. */
    bests: z.array(z.object({
      key: z.string(),
      label: z.string(),
      direction: z.enum(["min", "max", "toward1"]),
    })).default([]),
  }).default({}),
});

export const MetricDisplay = MetricDisplayFile.transform((d) => {
  const computed = d.metrics.filter((m) => !m.builtin);
  const keys = [...d.keys, ...computed.map((m) => m.name).filter((k) => !d.keys.includes(k))];
  const labels = { ...Object.fromEntries(computed.map((m) => [m.name, problemMetricLabel(m)])), ...d.labels };
  // Without prompt templates of its own, a file that defines metrics gets one generation-prompt line
  // per computed metric and a best-so-far line in the metric's direction.
  const fmt = (m: ProblemMetric) => `{${m.name}:.4g}`;
  const lines = d.prompt.lines.length > 0 || computed.length === 0 ? d.prompt.lines : [
    "Problem metrics on the validation cases (reported measurements):",
    ...computed.map((m) => ({ text: `- ${labels[m.name]}: ${fmt(m)}`, optional: true })),
  ];
  const bests = d.prompt.bests.length > 0 ? d.prompt.bests : computed.map((m) => ({
    key: m.name,
    label: `${m.direction === "lower" ? "lowest" : "highest"} ${m.description || m.name} (validation)`,
    direction: m.direction === "lower" ? "min" as const : "max" as const,
  }));
  return { ...d, keys, labels, prompt: { ...d.prompt, lines, bests } };
}).refine((d) => d.keys.length > 0 || d.metrics.length > 0, { message: "a display file lists `keys` or `metrics`" });
export type MetricDisplay = z.infer<typeof MetricDisplay> & { kind: string; source: string };

const displayCache = new Map<string, MetricDisplay[]>();

/**
 * Every display file of every application directory (`<dir>/metrics/*.json`), in directory and
 * file-name order. Cached per value of `AUTOSIM_APP_DIR`. A file that does not parse throws: a display
 * the prompts cannot render is an operator error, reported where it occurs.
 */
export function applicationDisplays(env: NodeJS.ProcessEnv = process.env): MetricDisplay[] {
  const key = env[APP_DIR_ENV] ?? "";
  const cached = displayCache.get(key);
  if (cached) return cached;
  const out: MetricDisplay[] = [];
  for (const dir of applicationDirs(env)) {
    const metrics = join(dir, "metrics");
    if (!existsSync(metrics)) continue;
    for (const name of readdirSync(metrics).filter((n) => n.endsWith(".json")).sort()) {
      const source = join(metrics, name);
      let raw: unknown;
      try {
        raw = JSON.parse(readFileSync(source, "utf8"));
      } catch (err) {
        throw new Error(`${source}: not JSON (${(err as Error).message})`);
      }
      const parsed = MetricDisplay.safeParse(raw);
      if (!parsed.success) throw new Error(`${source}: not a metric display file: ${parsed.error.message}`);
      out.push({ ...parsed.data, kind: name.replace(/\.json$/, ""), source });
    }
  }
  displayCache.set(key, out);
  return out;
}

/** Test seam: forget the cached display files. */
export function resetApplicationDisplays(): void {
  displayCache.clear();
}
