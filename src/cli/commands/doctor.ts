// `autosim doctor`: check that this installation can run AutoSim, and print a pass or fail list.
//
// Checks, in order: Node and its built-in SQLite; the package files; the data plane interpreter
// (`src/util/pythonPlane.ts`: how it was chosen, its version, the imports the data plane needs, the
// optional extras); the sandbox of candidate programs on this platform; each application directory
// given with `--app` (it loads through the registry, and the sandbox can hide it); the headless CLI
// and the agent a run would use (`src/agents/resolve.ts`: `--agent`, the application's agent.yaml,
// the launching agent). When an agent is named (`--agent` or agent.yaml) and it resolves, one short
// call through the agent adapter, as a run makes it, checks that it is logged in and replies.
// Every `fail` and `warn` line carries a fix: a command to copy, or the step to take where no command
// exists. Exit code 1 when any check fails; a warning does not fail.

import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join, resolve, sep } from "node:path";

import { agentFailureOf, HARNESS_INSTALL, HARNESS_LOGIN, modelSettingHint } from "../../agents/failure.js";
import { AgentResolutionError, describeAgentLine, resolveRunAgents } from "../../agents/resolve.js";
import {
  agentTarget, HARNESS_NAMES, harnessBinary, headlessBinary, isHarness, parseAgentSpec, targetEnv, type Harness,
} from "../../agents/spec.js";
import { USAGE_LIMIT_EXIT_CODE, usageLimitMarker } from "../../analysis/usageLimit.js";
import { applicationDirs, applyAppOption } from "../../config/application.js";
import { applicationAgentConfig } from "../../config/agent.js";
import {
  packageInfo, packageRoot, pyDir, pythonRecordPath, readPythonRecord, resolveEvalPython,
} from "../../util/pythonPlane.js";
import { nodeSatisfies, nodeUpgradeFix, requiredNode } from "../../util/nodeVersion.js";
import { DATA_PLANE_IMPORTS, versionVerdict } from "./setup.js";

type CheckStatus = "pass" | "warn" | "fail" | "info";

interface Check {
  name: string;
  status: CheckStatus;
  detail: string;
  /** What to do about a `fail` or `warn`: a command to copy, or the step where no command exists. */
  fix?: string;
}

interface DoctorOptions {
  app?: string[];
  /** The agent to check, as `autosim run --agent` takes it. */
  agent?: string;
  json?: boolean;
  /** The live call of a named agent: the headless CLI by default; tests pass a stand-in, or false to
   *  leave the call out. */
  live?: LiveRunner | false;
}

/** The global install of docs/install.md (step 2): a tarball packed from a clone. The package is not
 *  published on npm, so a fix never names `npm install -g autosim`. */
const TARBALL_INSTALL = "npm ci && npm pack && npm install -g ./autosim-*.tgz";
const INSTALL_DOC = "(docs/install.md, step 2)";

/** The command of the global install: packed from this checkout, or from a new clone. */
function globalInstallCommand(root: string): string {
  return existsSync(join(root, ".git"))
    ? `cd ${root} && ${TARBALL_INSTALL}`
    : `git clone https://github.com/SakanaAI/AutoSim && cd AutoSim && ${TARBALL_INSTALL}`;
}

/** How AutoSim is installed again: `npm ci` in a checkout, the global install of docs/install.md
 *  otherwise. */
export function reinstallFix(root: string = packageRoot()): string {
  return existsSync(join(root, ".git")) ? `cd ${root} && npm ci && npm run build` : `${globalInstallCommand(root)}   ${INSTALL_DOC}`;
}

/** The fix of a missing bubblewrap on this platform. */
function sandboxFix(): string {
  return process.platform === "linux"
    ? "sudo apt-get install bubblewrap   (Fedora: sudo dnf install bubblewrap; if it is installed, enable unprivileged user namespaces)"
    : `no command: bubblewrap does not exist on ${process.platform}; run AutoSim on Linux with bubblewrap to isolate candidates and the agent`;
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
  if (julia.error) return { name: "julia", status: "warn", detail: `juliacall is installed, juliapkg did not answer: ${julia.error}`, fix: "autosim setup --extras julia" };
  if (!julia.resolved) {
    return { name: "julia", status: "warn", detail: `juliacall is installed, its project ${julia.project} is not resolved`, fix: "autosim setup --extras julia" };
  }
  const missing = wanted.filter((w) => !(julia.packages ?? []).includes(w));
  const where = `Julia ${julia.version} (${julia.executable}), project ${julia.project}, depot ${julia.depot}`;
  if (missing.length) return { name: "julia", status: "warn", detail: `${where}; missing ${missing.join(", ")}`, fix: "autosim setup --extras julia" };
  if (!bwrap) return { name: "julia", status: "warn", detail: `${where}; Julia candidates need bubblewrap, so the evaluator refuses them here`, fix: sandboxFix() };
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
  const range = requiredNode();
  let ok = false;
  let why = `AutoSim needs Node ${range}`;
  try { ok = nodeSatisfies(process.versions.node, range); } catch (e) { why = (e as Error).message; }
  const checks: Check[] = [{
    name: "node", status: ok ? "pass" : "fail",
    detail: ok ? `Node ${process.versions.node}` : `Node ${process.versions.node}; ${why}`,
    ...(ok ? {} : { fix: nodeUpgradeFix(range) }),
  }];
  try {
    createRequire(import.meta.url)("node:sqlite");
    checks.push({ name: "node sqlite", status: "pass", detail: "node:sqlite loads" });
  } catch (e) {
    checks.push({ name: "node sqlite", status: "fail", detail: `node:sqlite does not load: ${(e as Error).message}`, fix: nodeUpgradeFix(range) });
  }
  return checks;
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
    return { name, status: "fail", detail: `cannot read the headless package of ${headlessBin}: ${(e as Error).message}`, fix: reinstallFix() };
  }
  if (range === null) return { name, status: "info", detail: "the headless package declares no Node requirement" };
  const { NODE_OPTIONS: _dropped, ...probeEnv } = env;
  const r = spawnSync("node", ["--version"], { encoding: "utf8", env: probeEnv, timeout: 5000 });
  const shown = r.status === 0 ? r.stdout.trim() : "";
  if (!shown) {
    const why = r.error?.message ?? (r.stderr?.trim() || `exit ${r.status}`);
    return { name, status: "fail", detail: `no working \`node\` on PATH (${why}); the headless CLI starts with \`#!/usr/bin/env node\``, fix: nodeUpgradeFix(range) };
  }
  try {
    return nodeSatisfies(shown, range)
      ? { name, status: "pass", detail: `${shown} on PATH meets the headless CLI (node ${range})` }
      : { name, status: "fail", detail: `${shown} on PATH does not meet the headless CLI (node ${range}); put a suitable Node first on PATH`, fix: nodeUpgradeFix(range) };
  } catch (e) {
    return { name, status: "fail", detail: (e as Error).message, fix: nodeUpgradeFix(range) };
  }
}

/** The fix of an `--app` that does not apply: a repository given in place of its `autosim/`
 *  directory, a disagreement with `AUTOSIM_APP_DIR`, or a directory that is no application. */
function appOptionFix(app: string[], env: NodeJS.ProcessEnv): string {
  if (env.AUTOSIM_APP_DIR) return `unset AUTOSIM_APP_DIR && autosim doctor --app ${app.join(" --app ")}`;
  const inner = app.map((d) => resolve(d)).find((d) => !existsSync(join(d, "__init__.py")) && existsSync(join(d, "autosim", "__init__.py")));
  if (inner) return `autosim doctor --app ${join(inner, "autosim")}`;
  return "autosim example copy my-application --stage   (a starting application; see docs/applications.md)";
}

/** The command that shows the full error of an application directory that does not load. */
function appLoadFix(dir: string): string {
  return `eval "$(autosim setup --show)" && AUTOSIM_APP_DIR=${dir} PYTHONPATH="$AUTOSIM_EVAL_PYDIR" "$AUTOSIM_EVAL_PYTHON" -c "import dataset_registry"   (prints the traceback)`;
}

/** The fix of a dataset whose data directory `root` does not exist: the application's one staging
 *  script (`tools/stage_*.py`, which takes the data root and writes `<data root>/<dataset>`) when it
 *  has one, else the step to take. */
function dataFix(dir: string, root: string): string {
  let scripts: string[] = [];
  try { scripts = readdirSync(join(dir, "tools")).filter((f) => /^stage_.*\.py$/.test(f)); } catch { /* no tools/ */ }
  return scripts.length === 1
    ? `eval "$(autosim setup --show)" && "$AUTOSIM_EVAL_PYTHON" ${join(dir, "tools", scripts[0]!)} ${dirname(root)}`
    : `no command: stage or download the data into ${root} as the application's README describes`;
}

/** The harness of an agent spec, or null for a command of the user's own. */
function harnessOfSpec(spec: string | null): Harness | null {
  if (!spec) return null;
  const parsed = parseAgentSpec(spec);
  return parsed.kind === "harness" && isHarness(parsed.harness) ? parsed.harness : null;
}

/** The fix of an agent that does not resolve, from the refusal `message` of `src/agents/resolve.ts`
 *  and the named spec (null: none named). */
function agentFix(message: string, spec: string | null, env: NodeJS.ProcessEnv): string {
  const harness = harnessOfSpec(spec);
  if (/reinstall AutoSim/.test(message)) return reinstallFix();
  if (harness && /is not installed or not on PATH/.test(message)) return HARNESS_INSTALL[harness];
  if (harness && /: no model for /.test(message)) return `autosim doctor --agent ${harness}:<model>   (docs/coding-agents.md lists the models)`;
  if (harness && /: effort /.test(message)) return `autosim doctor --agent ${spec!.replace(/@[a-z]+$/, "@high")}`;
  if (spec && !harness && /: no executable /.test(message)) return `chmod +x ${spec}   (or give the path of an executable adapter)`;
  // No agent named, several launching agents, or another refusal: name an installed agent.
  const installed = HARNESS_NAMES.filter((h) => h !== "cursor" && harnessBinary(h, env) !== null);
  return installed.length
    ? `autosim doctor --agent ${installed[0]}`
    : `${HARNESS_INSTALL.claude}   (or another agent of docs/coding-agents.md), then autosim doctor --agent claude`;
}

/** What the live call returned. */
export interface LiveCall {
  status: number | null;
  stdout: string;
  stderr: string;
  /** A spawn error or the backstop timeout. */
  error?: string;
  seconds: number;
}

/** Runs the live call: the adapter `command` in `cwd`, the prompt on stdin. */
export type LiveRunner = (command: string, o: { env: NodeJS.ProcessEnv; cwd: string; input: string; timeoutSeconds: number }) => LiveCall;

/** The prompt of the live call: a few tokens in and out, no tool use. */
const LIVE_PROMPT = "Reply with the single word OK and nothing else. Do not run tools or edit files.";
/** The call budget of the live call in seconds (`AUTOSIM_AGENT_BUDGET_SECONDS` of the adapter). */
const LIVE_BUDGET_SECONDS = 120;
/** The reply file the adapter writes in reply mode. */
const LIVE_REPLY_FILE = "reply.md";

const spawnLive: LiveRunner = (command, o) => {
  const started = Date.now();
  // Backstop above the adapter's own budget, so that a wedged process cannot hang `doctor`.
  const r = spawnSync(command, [], {
    env: o.env, cwd: o.cwd, input: o.input, encoding: "utf8", timeout: (o.timeoutSeconds + 30) * 1000, maxBuffer: 1 << 24,
  });
  return {
    status: r.status, stdout: r.stdout ?? "", stderr: r.stderr ?? "", seconds: (Date.now() - started) / 1000,
    ...(r.error ? { error: r.error.message } : {}),
  };
};

/** One short call of the agent `spec` (a harness spec with its model) through the shipped adapter
 *  (`adapters/headless.sh`), as a run's write-up call makes it (reply mode), in an empty temporary
 *  directory. A reply passes. The outcome is read as a run reads it (`agents/failure.ts`,
 *  `analysis/usageLimit.ts`): a refused login fails with the provider's words and the harness's
 *  login command; a model the agent does not know fails with where to list and set models; a usage limit, an agent CLI that cannot run, or no reply fail with the step to take
 *  or the command that repeats the call. */
export function liveAgentCheck(spec: string, env: NodeJS.ProcessEnv, run: LiveRunner = spawnLive): Check {
  const name = "agent live";
  const target = agentTarget(spec, env);
  const harness = target.harness!;
  const { NODE_OPTIONS: _dropped, ...base } = env;
  const callEnv: NodeJS.ProcessEnv = {
    ...targetEnv(target, base),
    AUTOSIM_AGENT_BUDGET_SECONDS: String(LIVE_BUDGET_SECONDS),
    AUTOSIM_INTERNAL_AGENT_REPLY_FILE: LIVE_REPLY_FILE,
    AUTOSIM_INTERNAL_AGENT_CALL: "doctor",
  };
  const dir = mkdtempSync(join(tmpdir(), "autosim-doctor-"));
  let r: LiveCall;
  let reply = "";
  try {
    r = run(target.command, { env: callEnv, cwd: dir, input: LIVE_PROMPT, timeoutSeconds: LIVE_BUDGET_SECONDS });
    try { reply = readFileSync(join(dir, LIVE_REPLY_FILE), "utf8").trim(); } catch { /* no reply file */ }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
  const effort = target.effort && harness !== "gemini" && harness !== "antigravity" ? ` --reasoning-effort ${target.effort}` : "";
  const repeat = `${target.headless ?? "headless"} ${harness} --model ${target.model}${effort} --prompt 'Reply with OK'`;
  if (r.status === 0 && reply) {
    return { name, status: "pass", detail: `${spec} replied in ${r.seconds.toFixed(1)} s (one call through the agent adapter)` };
  }
  const limit = usageLimitMarker(r.stdout) ?? (r.status === USAGE_LIMIT_EXIT_CODE ? { at: null, text: "usage limit" } : null);
  if (limit) {
    return {
      name, status: "fail", detail: `${spec} is logged in, and its provider refused the call for a usage limit: ${limit.text}`,
      fix: `no command: wait until the limit resets${limit.at ? ` (${limit.at})` : ""}, or name another model with --agent`,
    };
  }
  const failure = agentFailureOf({
    agent: spec, stdout: r.stdout, exitCode: r.status, stderrTail: r.stderr,
    failure: r.error && r.status === null && !/ETIMEDOUT/.test(r.error) ? `${spec} spawn failed: ${r.error}` : null,
  });
  if (failure?.kind === "agentAuthentication") {
    return { name, status: "fail", detail: `${spec} refused the login: ${failure.message.slice(0, 400)}`, fix: HARNESS_LOGIN[harness] };
  }
  if (failure) {
    const missing = /AUTOSIM_INTERNAL_AGENT_EXEC_FAILED/.test(r.stdout) || / spawn failed: /.test(failure.message);
    const unknownModel = /^AUTOSIM_INTERNAL_AGENT_MODEL_NOT_FOUND /m.test(r.stdout);
    return {
      name, status: "fail", detail: `${spec}: ${failure.message.slice(0, 400)}`,
      fix: missing ? HARNESS_INSTALL[harness]
        : unknownModel ? modelSettingHint(spec)
          : `${repeat}   (repeats the call and shows the agent's error)`,
    };
  }
  if (r.error) {
    return {
      name, status: "fail", detail: `${spec} gave no reply within ${LIVE_BUDGET_SECONDS} s (${r.error})`,
      fix: `${repeat}   (repeats the call; check the network and the login: ${HARNESS_LOGIN[harness]})`,
    };
  }
  const tail = `${r.stdout}\n${r.stderr}`.split("\n").map((l) => l.trim()).filter(Boolean).slice(-3).join(" | ").slice(0, 400);
  return {
    name, status: "fail",
    detail: r.status === 0 ? `${spec} returned no reply (the adapter ended after ${r.seconds.toFixed(1)} s)` : `${spec} call failed (exit ${r.status}): ${tail || "no output"}`,
    fix: `${repeat}   (repeats the call and shows the agent's error)`,
  };
}

/** Run the checks and return them; `env` is the environment the commands of a run would see. */
export function doctor(o: DoctorOptions, env: NodeJS.ProcessEnv = process.env): Check[] {
  const checks: Check[] = nodeChecks();
  const info = packageInfo();
  const root = packageRoot();
  const plane = pyDir(env);
  checks.push(existsSync(join(plane, "autosim_eval", "__init__.py"))
    ? { name: "package", status: "pass", detail: `${info.name} ${info.version} at ${root}` }
    : { name: "package", status: "fail", detail: `the data plane sources are missing from ${plane}`, fix: reinstallFix(root) });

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
      checks.push({ name: "application", status: "fail", detail: (e as Error).message, fix: appOptionFix(o.app, env) });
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
    checks.push({
      name: "python", status: "fail", detail: `${chosen.python} (${how[chosen.source]}) does not run: ${why}`,
      fix: chosen.source === "AUTOSIM_EVAL_PYTHON" ? "unset AUTOSIM_EVAL_PYTHON && autosim setup" : "autosim setup",
    });
    if (record && chosen.source !== "setup") {
      checks.push({ name: "python", status: "info", detail: `recorded environment ${record.python} ${existsSync(record.python) ? "exists" : "is missing; run autosim setup"}` });
    }
  } else {
    const verdict = versionVerdict(result.version);
    const pythonStatus: CheckStatus = verdict.error ? "fail" : verdict.warning ? "warn" : chosen.source === "PATH" ? "warn" : "pass";
    checks.push({
      name: "python", status: pythonStatus,
      detail: `Python ${result.version} at ${chosen.python}, chosen by ${how[chosen.source]}${verdict.error ? `; ${verdict.error}` : verdict.warning ? `; ${verdict.warning}` : ""}`,
      ...(pythonStatus === "pass" ? {} : { fix: verdict.error || verdict.warning ? "autosim setup --python 3.12" : "autosim setup" }),
    });
    const missing = Object.keys(result.missing);
    checks.push(missing.length
      ? {
        name: "python imports", status: "fail", detail: `missing: ${missing.map((m) => `${m} (${result!.missing[m]})`).join("; ")}`,
        fix: chosen.source === "AUTOSIM_EVAL_PYTHON"
          ? `"$AUTOSIM_EVAL_PYTHON" -m pip install -r ${join(plane, "requirements.txt")}   (or unset AUTOSIM_EVAL_PYTHON && autosim setup)`
          : "autosim setup",
      }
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
        fix: sandboxFix(),
      });
    }
    // Application directories.
    for (const dir of applicationDirs(appEnv)) {
      const loaded = result.applications?.find((a) => a.dir === dir);
      if (result.applicationError) {
        checks.push({ name: "application", status: "fail", detail: `${dir} does not load: ${result.applicationError}`, fix: appLoadFix(dir) });
        break;
      }
      if (!loaded) {
        checks.push({ name: "application", status: "fail", detail: `${dir} was not loaded by the registry`, fix: appLoadFix(dir) });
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
            fix: dataFix(dir, root),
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
          detail: `${inside.map(([n]) => n).join(" and ")} ${inside.length > 1 ? "lie" : "lies"} inside ${hidden[hidden.length - 1]}, so the sandbox cannot hide that directory from candidate programs; install AutoSim globally from a tarball (docs/install.md) and keep the environment of autosim setup outside the application repository`,
          fix: inside.map(([n]) => (n === "the AutoSim package" ? globalInstallCommand(root) : "autosim setup")).join(" && ") +
            (inside.some(([n]) => n === "the AutoSim package") ? `   ${INSTALL_DOC}` : ""),
        });
      }
    }
  }

  // The headless CLI, which starts every coding agent (a dependency of the package).
  const headless = headlessBinary(appEnv);
  checks.push(headless
    ? { name: "headless", status: "pass", detail: headless }
    : { name: "headless", status: "fail", detail: `the headless CLI is missing from ${packageRoot()}/node_modules; reinstall AutoSim`, fix: reinstallFix(root) });
  if (headless) checks.push(headlessNodeCheck(appEnv, headless));
  // The agent, resolved as a run resolves it, in the words the run prints before its first
  // iteration. An agent named by --agent or by the application's agent.yaml that cannot run fails
  // the check; without a named agent the failure is a warning, since `autosim run --agent` can
  // still name one. A named agent that resolves to a harness gets the live call.
  let namedSpec = o.agent?.trim() || null;
  try {
    if (!namedSpec) namedSpec = applicationAgentConfig(appEnv)?.agent ?? null;
    const { main } = resolveRunAgents({ agent: o.agent, needAgent: true, env: appEnv });
    const harness = main.harnessBinary ? `; ${main.harnessBinary.path}${main.harnessBinary.version ? ` (${main.harnessBinary.version})` : ""}` : "";
    checks.push({ name: "agent", status: "pass", detail: describeAgentLine("calls", main).replace(/^\[agent\] calls: /, "") + harness });
    if (namedSpec && o.live !== false && main.harness && main.model && main.headless) {
      checks.push(liveAgentCheck(main.spec, appEnv, o.live));
    }
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    checks.push({
      name: "agent", status: namedSpec || !(e instanceof AgentResolutionError) ? "fail" : "warn", detail: message,
      fix: agentFix(message, namedSpec, appEnv),
    });
  }
  return checks;
}

export function describeChecks(checks: Check[]): string {
  const width = Math.max(...checks.map((c) => c.name.length));
  const lines = checks.flatMap((c) => [
    `${c.status.padEnd(4)}  ${c.name.padEnd(width)}  ${c.detail}`,
    ...(c.fix && (c.status === "fail" || c.status === "warn") ? [`${" ".repeat(4)}  ${" ".repeat(width)}  fix: ${c.fix}`] : []),
  ]);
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
