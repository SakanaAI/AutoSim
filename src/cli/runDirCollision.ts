// The commands `autosim run` (and `autosim init`) print when a run directory cannot take the run, and
// the command that continues a stopped run.
//
// AutoSim never overwrites a run, so the refusal of a used run directory lists the commands to type
// next: continue from that run into a new directory (only when that run holds a version of a
// requested dataset), repeat the command in a new directory, or remove the old run first (only when
// its directory holds nothing but the files of a run and is not the current directory). The
// commands repeat the user's own arguments with `--kb` (and `--previous-kb`) changed. A run that
// stops on a resumable error prints the same kind of command (`stoppedRunCommand`).

import { existsSync, readdirSync } from "node:fs";
import { basename, dirname, join, relative, resolve, sep } from "node:path";

import { openReadOnlyDatabase } from "../kb/readOnly.js";

/** `s` as one shell word: unchanged when it holds only characters a shell leaves alone, else in
 *  single quotes. */
export function shellWord(s: string): string {
  return /^[A-Za-z0-9_@%+=:,./-]+$/.test(s) ? s : `'${s.replace(/'/g, "'\\''")}'`;
}

/** `path` as the user types it from `cwd`: relative below `cwd`, absolute elsewhere. */
function shown(path: string, cwd: string): string {
  const rel = relative(cwd, path);
  return rel && !rel.startsWith("..") && !rel.startsWith(sep) ? rel : path;
}

/** The first of `<path>`, `<path>-2`, `<path>-3`, ... that does not exist (`<path>` itself only when
 *  `includeSelf`). A path that already ends in `-<n>` counts on from it: `check-2` gives `check-3`. */
function freshPath(path: string, includeSelf: boolean): string {
  if (includeSelf && !existsSync(path)) return path;
  const numbered = /^(.*[^/])-(\d+)$/.exec(path);
  const base = numbered ? numbered[1]! : path;
  for (let n = numbered ? Number(numbered[2]) + 1 : 2; ; n++) {
    const candidate = `${base}-${n}`;
    if (!existsSync(candidate)) return candidate;
  }
}

/** The value of option `name` in `args` (`--name value` or `--name=value`), or null. */
function optionValue(args: readonly string[], name: string): string | null {
  for (let i = 0; i < args.length; i++) {
    const a = args[i]!;
    if (a === name) return args[i + 1] ?? null;
    if (a.startsWith(`${name}=`)) return a.slice(name.length + 1);
  }
  return null;
}

/** `args` with option `name` set to `value`: every earlier occurrence replaced by one, or appended.
 *  A null `value` removes the option. */
function withOption(args: readonly string[], name: string, value: string | null): string[] {
  const out: string[] = [];
  let set = false;
  for (let i = 0; i < args.length; i++) {
    const a = args[i]!;
    if (a === name || a.startsWith(`${name}=`)) {
      if (a === name) i++;
      if (!set && value !== null) out.push(name, value);
      set = true;
      continue;
    }
    out.push(a);
  }
  return set || value === null ? out : [...out, name, value];
}

/** The dataset ids of `--datasets` in `args`, or null without the option. */
function requestedDatasets(args: readonly string[]): string[] | null {
  const csv = optionValue(args, "--datasets");
  if (csv === null) return null;
  const ids = csv.split(",").map((s) => s.trim()).filter(Boolean);
  return ids.length ? ids : null;
}

/** The files and directories a run writes into its run directory, beside its KB. */
const RUN_ENTRIES = new Set([
  "run.json", "trace.jsonl", "tool_calls.log", "metrics.json", "summary.md", "status.json", "call_usage.jsonl",
  "agent_call_failures.jsonl", "application-seed.json", "attempts", "rollouts", "views", "analysis-content", "skill",
  "problem", ".DS_Store",
]);

/** Whether `dir` holds nothing but the files of a run: its KB `kbFile` (with the SQLite side files),
 *  `kb.sqlite`, and the bundle entries. */
function holdsOnlyRunFiles(dir: string, kbFile: string): boolean {
  let names: string[];
  try { names = readdirSync(dir); } catch { return false; }
  const kbNames = new Set([kbFile, "kb.sqlite"].flatMap((k) => [k, `${k}-wal`, `${k}-shm`, `${k}-journal`]));
  return names.every((n) => RUN_ENTRIES.has(n) || kbNames.has(n) || /\.tmp-\d+-\d+$/.test(n));
}

/** Whether `dir` is `cwd` or one of its parents. */
function holdsCwd(dir: string, cwd: string): boolean {
  const rel = relative(dir, cwd);
  return rel === "" || (rel !== ".." && !rel.startsWith(`..${sep}`) && !rel.startsWith(sep));
}

/** Whether `dir` is a run directory of its own: not the current directory or one of its parents,
 *  and holding nothing but the files of a run. Only such a directory is offered for removal, and a
 *  new run of the same kind goes beside it. */
export function ownRunDirectory(dir: string, kbFile: string, cwd: string): boolean {
  return !holdsCwd(resolve(dir), resolve(cwd)) && holdsOnlyRunFiles(dir, kbFile);
}

/** The KB path for a new run of `args` when the run directory `dir` is taken: `<dir>-<n>/<kb file>`
 *  beside a run directory of its own, else `<dir>/runs/<first dataset>[-<n>]/<kb file>`, a run
 *  directory below the shared one (the user's project, for example). */
export function newRunKbPath(dir: string, args: readonly string[], cwd: string): string {
  const kb = optionValue(args, "--kb");
  const kbFile = kb && kb.endsWith(".sqlite") ? basename(kb) : "kb.sqlite";
  const name = requestedDatasets(args)?.[0] ?? "run";
  const target = ownRunDirectory(dir, kbFile, cwd) ? freshPath(dir, false) : freshPath(join(dir, "runs", name), true);
  return join(target, kbFile);
}

/** Simulations of `datasetIds` (every dataset when null) in the KB at `path`; 0 when the file or
 *  its table is missing. */
export function kbVersionCount(path: string, datasetIds: readonly string[] | null): number {
  if (!existsSync(path) || (datasetIds && datasetIds.length === 0)) return 0;
  let db: ReturnType<typeof openReadOnlyDatabase> | undefined;
  try {
    db = openReadOnlyDatabase(path);
    const row = (datasetIds
      ? db.prepare(`SELECT COUNT(*) AS n FROM simulations WHERE datasetId IN (${datasetIds.map(() => "?").join(", ")})`).get(...datasetIds)
      : db.prepare("SELECT COUNT(*) AS n FROM simulations").get()) as { n: number } | undefined;
    return Number(row?.n ?? 0);
  } catch {
    return 0;
  } finally {
    db?.close();
  }
}

const command = (a: readonly string[]): string => ["autosim", ...a].map(shellWord).join(" ");

/** The message for a run directory that holds the run evidence `stalePath` (its `run.json`, or a KB
 *  left without `run.json` by a start that failed); `args` are the arguments after `autosim`. */
export function runDirCollisionMessage(stalePath: string, args: string[] = process.argv.slice(2), cwd: string = process.cwd()): string {
  const dir = dirname(resolve(stalePath));
  const kb = optionValue(args, "--kb");
  const kbFile = kb && kb.endsWith(".sqlite") ? basename(kb) : "kb.sqlite";
  const next = withOption(args, "--kb", shown(newRunKbPath(dir, args, cwd), cwd));
  const hasRun = existsSync(join(dir, "run.json"));
  const head = hasRun || !stalePath.endsWith(".sqlite")
    ? `error: ${shown(dir, cwd)} already holds a run (${basename(stalePath)}); AutoSim never overwrites a run. Next, one of:`
    : `error: ${shown(dir, cwd)} holds a knowledge base (${basename(stalePath)}) without run.json, left by a start that ` +
      "did not finish; AutoSim never reuses it. Next, one of:";
  const lines = [head];
  // A continuation is refused when the earlier KB holds no version of the requested datasets.
  const earlierKb = [join(dir, kbFile), join(dir, "kb.sqlite")].find(existsSync);
  const datasets = requestedDatasets(args);
  const continuable = hasRun && earlierKb !== undefined && kbVersionCount(earlierKb, datasets) > 0;
  if (continuable) {
    lines.push(`  continue from that run:        ${command(withOption(next, "--previous-kb", shown(earlierKb, cwd)))}`);
  }
  lines.push(`  run again in a new directory:  ${command(next)}`);
  const removable = ownRunDirectory(dir, kbFile, cwd);
  if (removable) lines.push(`  remove ${hasRun ? "that run" : "it"} first:${hasRun ? "         " : "              "}rm -r ${shellWord(shown(dir, cwd))}`);
  if (hasRun && !continuable) {
    lines.push(`that run holds no version of ${datasets ? datasets.join(", ") : "any dataset"}, so it cannot be continued`);
  }
  if (!removable) {
    lines.push(`${shown(dir, cwd)} also holds files that are not the run's, so no removal command is given; ` +
      "keep each run in a directory of its own");
  }
  return lines.join("\n") + "\n";
}

/** How a run stopped on a resumable error continues, as the end of its fix (`--kb` is the stopped
 *  run's KB). With versions of the run's datasets in that KB: `continue with:` the same command with
 *  `--previous-kb` set to that KB and `--kb` in a new directory. Without one, a continuation would
 *  be refused, so: the same command again in a new directory. `args` are the arguments after
 *  `autosim` (null: the command is described in words). */
export function stoppedRunCommand(
  kbPath: string, hasVersions: boolean, args: readonly string[] | null, cwd: string = process.cwd(),
): string {
  const kb = resolve(kbPath);
  if (!args) {
    return hasVersions
      ? `continue with the same options plus --previous-kb ${kb} and a new --kb`
      : "run the same command again with a new --kb (no version was recorded, so there is nothing to continue from)";
  }
  const next = withOption(args, "--kb", shown(newRunKbPath(dirname(kb), args, cwd), cwd));
  return hasVersions
    ? `continue with: ${command(withOption(next, "--previous-kb", shown(kb, cwd)))}`
    : "run the same command again in a new directory (no version was recorded, so there is nothing to " +
      `continue from): ${command(withOption(next, "--previous-kb", null))}`;
}
