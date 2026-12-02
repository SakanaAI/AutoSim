// `autosim doctor`: check that this installation can run AutoSim, and print a pass or fail list.
//
// Checks, in order: Node and its built-in SQLite; the package files; the data plane interpreter
// (`src/util/pythonPlane.ts`: how it was chosen, its version, the imports the data plane needs, the
// optional extras); the sandbox of candidate programs on this platform; each application directory
// given with `--app` (it loads through the registry, and the sandbox can hide it); the headless CLI
// and the agent a run would use (`src/agents/resolve.ts`: `--agent`, the application's agent.yaml,
// the launching agent).
// Exit code 1 when any check fails; a warning does not fail.

import { spawnSync } from "node:child_process";
import { existsSync, readFileSync, realpathSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join, resolve, sep } from "node:path";

import { AgentResolutionError, describeAgentLine, resolveRunAgents } from "../../agents/resolve.js";
import { headlessBinary } from "../../agents/spec.js";
import { applicationDirs, applyAppOption } from "../../config/application.js";
import { applicationAgentConfig } from "../../config/agent.js";
import {
  packageInfo, packageRoot, pyDir, pythonRecordPath, readPythonRecord, resolveEvalPython,
} from "../../util/pythonPlane.js";
import { DATA_PLANE_IMPORTS, versionVerdict } from "./setup.js";

type CheckStatus = "pass" | "warn" | "fail" | "info";

interface Check {
  name: string;
  status: CheckStatus;
  detail: string;
}

interface DoctorOptions {
  app?: string[];
  /** The agent to check, as `autosim run --agent` takes it. */
  agent?: string;
  json?: boolean;
}

/** Optional modules reported as installed or not (none of them fails the check). */
const EXTRAS: Record<string, string> = {
  imageio_ffmpeg: "media", the_well: "well", juliacall: "julia", sympy: "solvers", pytest: "test", torch: "test",
};

/** One interpreter run that answers every Python question of the report. */
const PROBE = String.raw`
import importlib, json, os, sys
need = json.loads(sys.argv[1]); extras = json.loads(sys.argv[2])
out = {"version": "%d.%d.%d" % sys.version_info[:3], "prefix": sys.prefix, "missing": {}, "extras": {}}
for m in need:
    try:
        importlib.import_module(m)
    except Exception as e:
        out["missing"][m] = "%s: %s" % (type(e).__name__, str(e)[:200])
# Extras are looked up, not imported: importing juliacall starts Julia, torch takes seconds.
import importlib.util
for m in extras:
    try:
        out["extras"][m] = importlib.util.find_spec(m) is not None
    except Exception:
        out["extras"][m] = False
# Julia candidates: juliacall and the juliapkg project it activates (autosim setup --extras julia).
# Read from juliapkg's own record; Julia is not started.
out["julia"] = None
if out["extras"].get("juliacall"):
    try:
        from juliapkg.state import STATE
        info = {"project": STATE["project"], "depot": STATE["depot"], "resolved": False}
        try:
            meta = json.load(open(STATE["meta"]))
            info.update(resolved=True, executable=meta.get("executable"), version=meta.get("version"),
                        packages=[p.get("name") for p in meta.get("pkgs", [])])
        except Exception:
            pass
        out["julia"] = info
    except Exception as e:
        out["julia"] = {"error": "%s: %s" % (type(e).__name__, str(e)[:200])}
try:
    from autosim_eval.sandbox import bwrap_available
    out["bwrap"] = bool(bwrap_available())
except Exception as e:
    out["bwrap"] = None
if os.environ.get("AUTOSIM_APP_DIR"):
    try:
        import dataset_registry as r
        out["applications"] = [{"name": a.name, "dir": a.dir, "datasets": list(a.datasets),
                                "datasetRoots": a.dataset_roots()} for a in r.APPLICATIONS]
    except Exception as e:
        out["applicationError"] = "%s: %s" % (type(e).__name__, str(e)[:600])
print(json.dumps(out))
`;

interface ProbeResult {
  version: string;
  prefix: string;
  missing: Record<string, string>;
  extras: Record<string, boolean>;
  bwrap: boolean | null;
  applications?: { name: string; dir: string; datasets: string[]; datasetRoots?: Record<string, string> }[];
  applicationError?: string;
  julia: null | {
    project?: string; depot?: string; resolved?: boolean; executable?: string; version?: string;
    packages?: string[]; error?: string;
  };
}

/** The Julia line: information when Julia is not set up (a Python-only setup is complete), a pass
 *  when juliacall, a resolved project and bubblewrap are there, a warning otherwise. */
export function juliaCheck(julia: ProbeResult["julia"], bwrap: boolean | null, wanted: string[]): Check {
  if (!julia) return { name: "julia", status: "info", detail: "not set up (Python candidates only; autosim setup --extras julia adds Julia)" };
  if (julia.error) return { name: "julia", status: "warn", detail: `juliacall is installed, juliapkg did not answer: ${julia.error}` };
  if (!julia.resolved) {
    return { name: "julia", status: "warn", detail: `juliacall is installed, its project ${julia.project} is not resolved; run autosim setup --extras julia` };
  }
  const missing = wanted.filter((w) => !(julia.packages ?? []).includes(w));
  const where = `Julia ${julia.version} (${julia.executable}), project ${julia.project}, depot ${julia.depot}`;
  if (missing.length) return { name: "julia", status: "warn", detail: `${where}; missing ${missing.join(", ")}; run autosim setup --extras julia` };
  if (!bwrap) return { name: "julia", status: "warn", detail: `${where}; Julia candidates need bubblewrap, so the evaluator refuses them here` };
  return { name: "julia", status: "pass", detail: `${where}; packages ${(julia.packages ?? []).join(", ")}` };
}

/** The Julia packages of the `julia` extra (`py/julia-packages.json`). */
function juliaPackages(plane: string): string[] {
  try {
    return Object.keys((JSON.parse(readFileSync(join(plane, "julia-packages.json"), "utf8")) as { packages: object }).packages);
  } catch { return []; }
}

function within(child: string, parent: string): boolean {
  const real = (p: string): string => { try { return realpathSync(p); } catch { return resolve(p); } };
  const c = real(child), p = real(parent);
  return c === p || c.startsWith(p + sep);
}

function gitTopLevel(dir: string): string | null {
  const r = spawnSync("git", ["-C", dir, "rev-parse", "--show-toplevel"], { encoding: "utf8" });
  return r.status === 0 ? r.stdout.trim() : null;
}

function nodeChecks(): Check[] {
  const [maj = 0, min = 0] = process.versions.node.split(".").map(Number);
  const ok = maj > 22 || (maj === 22 && min >= 13);
  const checks: Check[] = [{
    name: "node", status: ok ? "pass" : "fail",
    detail: ok ? `Node ${process.versions.node}` : `Node ${process.versions.node}; AutoSim needs Node 22.13 or newer`,
  }];
  try {
    createRequire(import.meta.url)("node:sqlite");
    checks.push({ name: "node sqlite", status: "pass", detail: "node:sqlite loads" });
  } catch (e) {
    checks.push({ name: "node sqlite", status: "fail", detail: `node:sqlite does not load: ${(e as Error).message}` });
  }
  return checks;
}

type Triple = [number, number, number];
const cmpTriple = (a: Triple, b: Triple): number => a[0] - b[0] || a[1] - b[1] || a[2] - b[2];

/** Whether `version` (for example `v22.18.0`) satisfies an `engines.node` range. The grammar is the
 *  part of semver that `engines` fields use: comparators `>=`, `>`, `<=`, `<` and `^` joined by spaces
 *  (and), alternatives joined by `||` (or). `>`, `<=` need a full version; anything else (`~`, `x`,
 *  `*`, hyphen ranges, bare versions) throws, so a range this check cannot read is reported and never
 *  guessed. */
export function nodeSatisfies(version: string, range: string): boolean {
  const have = /^v?(\d+)\.(\d+)\.(\d+)/.exec(version.trim());
  if (!have) throw new Error(`cannot read the Node version '${version.trim()}'`);
  const v: Triple = [Number(have[1]), Number(have[2]), Number(have[3])];
  return range.split("||").some((alternative) => alternative.trim().split(/\s+/).every((token) => {
    const m = /^(>=|>|<=|<|\^)(\d+)(?:\.(\d+))?(?:\.(\d+))?$/.exec(token);
    if (!m) throw new Error(`unsupported engines.node syntax '${token}' in '${range}'`);
    const op = m[1]!;
    const given = m.slice(2, 5).filter((x) => x !== undefined).length;
    if ((op === ">" || op === "<=") && given < 3) throw new Error(`engines.node '${token}' needs a full version`);
    const t: Triple = [Number(m[2]), Number(m[3] ?? 0), Number(m[4] ?? 0)];
    switch (op) {
      case ">=": return cmpTriple(v, t) >= 0;
      case ">": return cmpTriple(v, t) > 0;
      case "<=": return cmpTriple(v, t) <= 0;
      case "<": return cmpTriple(v, t) < 0;
      default: return cmpTriple(v, t) >= 0 && cmpTriple(v, t[0] > 0 ? [t[0] + 1, 0, 0] : [0, t[1] + 1, 0]) < 0;
    }
  }));
}

/** The `engines.node` of the headless package that `headlessBin` belongs to: the nearest
 *  `package.json` named `@roberttlange/headless` above the binary's real path (the bundled copy, a
 *  copy named by `AUTOSIM_HEADLESS_BIN`, or one on PATH). Null: the package declares none. */
export function headlessEngines(headlessBin: string): string | null {
  for (let dir = dirname(realpathSync(headlessBin)); dir !== dirname(dir); dir = dirname(dir)) {
    const file = join(dir, "package.json");
    if (!existsSync(file)) continue;
    const pkg = JSON.parse(readFileSync(file, "utf8")) as { name?: string; engines?: { node?: string } };
    if (pkg.name === "@roberttlange/headless") return pkg.engines?.node ?? null;
  }
  throw new Error(`no @roberttlange/headless package.json above ${headlessBin}`);
}

/** The Node a headless call would start: the headless CLI begins with `#!/usr/bin/env node`, so the
 *  `node` first on the PATH of the run (which can differ from the Node running AutoSim, for example
 *  after a version manager switched) must meet the `engines.node` of the headless package. The probe
 *  runs in the run's whole environment (version managers select a Node by variables), without
 *  `NODE_OPTIONS`, and times out so that a wedged shim cannot hang `doctor`. */
export function headlessNodeCheck(env: NodeJS.ProcessEnv, headlessBin: string, engines?: string | null): Check {
  const name = "headless node";
  let range: string | null;
  try {
    range = engines === undefined ? headlessEngines(headlessBin) : engines;
  } catch (e) {
    return { name, status: "fail", detail: `cannot read the headless package of ${headlessBin}: ${(e as Error).message}` };
  }
  if (range === null) return { name, status: "info", detail: "the headless package declares no Node requirement" };
  const { NODE_OPTIONS: _dropped, ...probeEnv } = env;
  const r = spawnSync("node", ["--version"], { encoding: "utf8", env: probeEnv, timeout: 5000 });
  const shown = r.status === 0 ? r.stdout.trim() : "";
  if (!shown) {
    const why = r.error?.message ?? (r.stderr?.trim() || `exit ${r.status}`);
    return { name, status: "fail", detail: `no working \`node\` on PATH (${why}); the headless CLI starts with \`#!/usr/bin/env node\`` };
  }
  try {
    return nodeSatisfies(shown, range)
      ? { name, status: "pass", detail: `${shown} on PATH meets the headless CLI (node ${range})` }
      : { name, status: "fail", detail: `${shown} on PATH does not meet the headless CLI (node ${range}); put a suitable Node first on PATH` };
  } catch (e) {
    return { name, status: "fail", detail: (e as Error).message };
  }
}

/** Run the checks and return them; `env` is the environment the commands of a run would see. */
export function doctor(o: DoctorOptions, env: NodeJS.ProcessEnv = process.env): Check[] {
  const checks: Check[] = nodeChecks();
  const info = packageInfo();
  const root = packageRoot();
  const plane = pyDir(env);
  checks.push(existsSync(join(plane, "autosim_eval", "__init__.py"))
    ? { name: "package", status: "pass", detail: `${info.name} ${info.version} at ${root}` }
    : { name: "package", status: "fail", detail: `the data plane sources are missing from ${plane}` });

  // The interpreter.
  const chosen = resolveEvalPython(env);
  const record = readPythonRecord(env);
  const how: Record<typeof chosen.source, string> = {
    AUTOSIM_EVAL_PYTHON: "AUTOSIM_EVAL_PYTHON",
    setup: `the environment of autosim setup (${pythonRecordPath(env)})`,
    checkout: "the .venv of this checkout",
    PATH: "python3 on PATH (no environment recorded; run autosim setup)",
  };
  let appEnv: NodeJS.ProcessEnv = { ...env };
  if (o.app?.length) {
    try {
      applyAppOption(o.app, appEnv);
    } catch (e) {
      checks.push({ name: "application", status: "fail", detail: (e as Error).message });
      appEnv = { ...env };
    }
  }
  const probe = spawnSync(chosen.python, ["-c", PROBE, JSON.stringify(DATA_PLANE_IMPORTS), JSON.stringify(Object.keys(EXTRAS))], {
    cwd: plane, env: appEnv, encoding: "utf8", timeout: 300_000,
  });
  let result: ProbeResult | null = null;
  try {
    result = JSON.parse((probe.stdout ?? "").trim().split("\n").pop() ?? "") as ProbeResult;
  } catch { /* reported below */ }
  if (!result) {
    const why = probe.error ? probe.error.message : (probe.stderr ?? "").trim().slice(-400) || `exit ${probe.status}`;
    checks.push({ name: "python", status: "fail", detail: `${chosen.python} (${how[chosen.source]}) does not run: ${why}` });
    if (record && chosen.source !== "setup") {
      checks.push({ name: "python", status: "info", detail: `recorded environment ${record.python} ${existsSync(record.python) ? "exists" : "is missing; run autosim setup"}` });
    }
  } else {
    const verdict = versionVerdict(result.version);
    checks.push({
      name: "python", status: verdict.error ? "fail" : verdict.warning ? "warn" : chosen.source === "PATH" ? "warn" : "pass",
      detail: `Python ${result.version} at ${chosen.python}, chosen by ${how[chosen.source]}${verdict.error ? `; ${verdict.error}` : verdict.warning ? `; ${verdict.warning}` : ""}`,
    });
    const missing = Object.keys(result.missing);
    checks.push(missing.length
      ? { name: "python imports", status: "fail", detail: `missing: ${missing.map((m) => `${m} (${result!.missing[m]})`).join("; ")}; run autosim setup` }
      : { name: "python imports", status: "pass", detail: `${DATA_PLANE_IMPORTS.length} modules of the data plane import` });
    const extras = Object.entries(result.extras);
    checks.push({
      name: "python extras", status: "info",
      detail: extras.map(([m, ok]) => `${m} (${EXTRAS[m]}) ${ok ? "yes" : "no"}`).join(", "),
    });
    checks.push(juliaCheck(result.julia, result.bwrap, juliaPackages(plane)));
    // The sandbox of candidate programs.
    if (result.bwrap) {
      checks.push({ name: "sandbox", status: "pass", detail: "bubblewrap: candidate programs run without network and without the data roots; the agent runs with the data roots hidden" });
    } else {
      const why = process.platform === "linux"
        ? "bubblewrap (bwrap) is not installed or user namespaces are disabled"
        : `bubblewrap does not exist on ${process.platform}`;
      checks.push({
        name: "sandbox", status: "warn",
        detail: `${why}: candidate programs run under an in-process guard that blocks reads of the data roots; ` +
          "the coding agent runs without isolation and can read every file you can, including validation and test data; " +
          "Julia candidates are refused",
      });
    }
    // Application directories.
    for (const dir of applicationDirs(appEnv)) {
      const loaded = result.applications?.find((a) => a.dir === dir);
      if (result.applicationError) {
        checks.push({ name: "application", status: "fail", detail: `${dir} does not load: ${result.applicationError}` });
        break;
      }
      if (!loaded) {
        checks.push({ name: "application", status: "fail", detail: `${dir} was not loaded by the registry` });
        continue;
      }
      checks.push({ name: "application", status: "pass", detail: `${loaded.name} at ${dir}: ${loaded.datasets.join(", ")}` });
      // Where each dataset reads its data. A missing directory is a warning: data that are staged or
      // downloaded later (for example the data of the example application) are not there yet.
      for (const [dataset, root] of Object.entries(loaded.datasetRoots ?? {})) {
        if (!existsSync(root)) {
          checks.push({
            name: "data", status: "warn",
            detail: `${dataset}: the data directory ${root} does not exist; stage or download the data (see the application's README)`,
          });
        }
      }
      // The sandbox hides an application's directory and repository from candidates and agents, but
      // it cannot hide a directory that holds the evaluator itself or its interpreter.
      const hidden = [dir, gitTopLevel(dir)].filter((d): d is string => Boolean(d));
      const inside = [["the AutoSim package", root], ["the Python environment", result.prefix]]
        .filter(([, p]) => hidden.some((h) => within(p!, h)));
      if (inside.length) {
        checks.push({
          name: "application", status: "warn",
          detail: `${inside.map(([n]) => n).join(" and ")} ${inside.length > 1 ? "lie" : "lies"} inside ${hidden[hidden.length - 1]}, so the sandbox cannot hide that directory from candidate programs; install AutoSim globally (npm install -g) and keep the environment of autosim setup outside the application repository`,
        });
      }
    }
  }

  // The headless CLI, which starts every coding agent (a dependency of the package).
  const headless = headlessBinary(appEnv);
  checks.push(headless
    ? { name: "headless", status: "pass", detail: headless }
    : { name: "headless", status: "fail", detail: `the headless CLI is missing from ${packageRoot()}/node_modules; reinstall AutoSim` });
  if (headless) checks.push(headlessNodeCheck(appEnv, headless));
  // The agent, resolved as a run resolves it, in the words the run prints before its first
  // iteration. An agent named by --agent or by the application's agent.yaml that cannot run fails
  // the check; without a named agent the failure is a warning, since `autosim run --agent` can
  // still name one.
  let named = Boolean(o.agent?.trim());
  try {
    if (!named) named = applicationAgentConfig(appEnv) !== null;
    const { main } = resolveRunAgents({ agent: o.agent, needAgent: true, env: appEnv });
    const harness = main.harnessBinary ? `; ${main.harnessBinary.path}${main.harnessBinary.version ? ` (${main.harnessBinary.version})` : ""}` : "";
    checks.push({ name: "agent", status: "pass", detail: describeAgentLine("calls", main).replace(/^\[agent\] calls: /, "") + harness });
  } catch (e) {
    if (e instanceof AgentResolutionError) {
      checks.push({ name: "agent", status: named ? "fail" : "warn", detail: e.message });
    } else {
      checks.push({ name: "agent", status: "fail", detail: e instanceof Error ? e.message : String(e) });
    }
  }
  return checks;
}

export function describeChecks(checks: Check[]): string {
  const width = Math.max(...checks.map((c) => c.name.length));
  const lines = checks.map((c) => `${c.status.padEnd(4)}  ${c.name.padEnd(width)}  ${c.detail}`);
  const failed = checks.filter((c) => c.status === "fail").length;
  const warned = checks.filter((c) => c.status === "warn").length;
  lines.push(failed ? `${failed} check(s) failed` : `ready${warned ? ` (${warned} warning(s))` : ""}`);
  return lines.join("\n") + "\n";
}

export function doctorCommand(o: DoctorOptions): void {
  const checks = doctor(o);
  process.stdout.write(o.json ? JSON.stringify({ checks, ok: !checks.some((c) => c.status === "fail") }, null, 2) + "\n" : describeChecks(checks));
  if (checks.some((c) => c.status === "fail")) process.exitCode = 1;
}
