#!/usr/bin/env node
// `autosim` — the control-plane CLI. Every stage is a first-class command so
// humans and agents share one surface.

// First: filters the SQLite experimental warning of Node 22 before any module loads node:sqlite.
import "./nodeWarnings.js";
import { existsSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { Command, Option } from "commander";

import { BundleReuseError } from "../loop/bundle.js";
import { runDirCollisionMessage } from "./runDirCollision.js";
import { isVerbose, setVerbose } from "../util/verbose.js";

import { initCommand, iterCommand, MissingDataAccessError, runCommand, type RunCmdOpts } from "./commands/run.js";
import { analyzeCommand } from "./commands/analyze.js";
import { evaluateCommand } from "./commands/evaluate.js";
import { observeOperator, observePredict, observeProfile } from "./commands/observe.js";
import { applicationDatasetIds, problemNewCommand } from "./commands/problem.js";
import { setupCommand } from "./commands/setup.js";
import { skillsInstallCommand, skillsListCommand } from "./commands/skills.js";
import { doctorCommand } from "./commands/doctor.js";
import { exampleCopyCommand } from "./commands/example.js";
import { exportBytecodeCache, exportRecordedPython, packageInfo } from "../util/pythonPlane.js";
import { vizGraph, vizRmse, vizAnimate, vizFrames, vizExport, vizUi, vizViews } from "./commands/viz.js";
import {
  analysisLs,
  calibrationLs,
  journalLs,
  calibrationShow,
  capabilityLs,
  datasetLs,
  kbQuery,
  kbStatus,
  observationLs,
  observationShow,
  simulationBest,
  simulationLs,
  simulationNote,
  simulationShow,
} from "./commands/inspect.js";
import { ApplicationCodeError } from "../config/appCheck.js";
import { formatRunError } from "../loop/runError.js";

// Agent-facing KB commands accept --kb or the AUTOSIM_INTERNAL_KB env (set for the agent
// subprocess), so the inner agent can run `autosim kb query "..."` against the run.
const resolveKb = (kb?: string): string => {
  const p = kb ?? process.env.AUTOSIM_INTERNAL_KB;
  if (!p) throw new Error("KB path required: pass --kb <path> or set AUTOSIM_INTERNAL_KB");
  const abs = resolve(p);
  if (existsSync(abs) && statSync(abs).isDirectory()) return join(abs, "kb.sqlite");
  return p;
};

/** `--json` of the commands that print text for a person (`inspectText.ts`). Inside an agent call
 *  they always print JSON, so the option is left out of the help an agent sees. */
const jsonOption = (): Option =>
  new Option("--json", "print the record as JSON (for scripts)")
    .hideHelp(process.env.AUTOSIM_INTERNAL_AGENT_SHIM === "1");

const program = new Command();
program
  .name("autosim")
  .description("AutoSim: a coding agent writes simulation code from data; AutoSim evaluates, gates and keeps it in a knowledge base")
  .version(packageInfo().version);
// Every command except `setup` and `doctor` uses the interpreter recorded by `autosim setup` when
// AUTOSIM_EVAL_PYTHON is unset, and passes it on to its subprocesses; an installed package keeps the
// Python bytecode in the user cache (src/util/pythonPlane.ts).
program.hook("preAction", (_program, action) => {
  exportBytecodeCache();
  if (action.name() !== "setup" && action.name() !== "doctor" && action.parent?.name() !== "skills") {
    exportRecordedPython();
  }
});

const toInt = (v: string) => parseInt(v, 10);
// The agent tools (`observe`, `observation`, `calibration`, `dataset ls`, `kb query`, `kb capability`,
// `simulation note`) are hidden from `autosim --help`: an agent call reaches them through its
// `autosim` shim (src/analysis/shimGuard.ts), which prints its own list of permitted commands.
const observe = program.command("observe", { hidden: true }).description("produce compact train-data observations");
observe.command("profile")
  .description("measure fields, scales, dynamics, spatial spectra, and correlations")
  .option("--dataset <id>", "dataset id (defaults to the current workbench dataset)")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .option("--max-samples <n>", "training samples to inspect (default 4, cap 16)", toInt)
  .option("--max-frames <n>", "frames per sample to inspect (default 32, cap 64)", toInt)
  .option("--scalar-names <csv>", "optional names for constant scalar values")
  .action(async (o: { dataset?: string; kb?: string; maxSamples?: number; maxFrames?: number; scalarNames?: string }) => {
    const dataset = o.dataset ?? (process.env.AUTOSIM_INTERNAL_DATASET_ID || undefined);
    if (!dataset) throw new Error("observe profile: pass --dataset <id> or run inside an agent call of a run");
    await observeProfile(resolveKb(o.kb), { ...o, dataset });
  });
observe.command("operator")
  .description("per-mode linear symbol L(k) the data's own dt-derivatives imply, given YOUR declared nonlinearity")
  .option("--dataset <id>", "dataset id (defaults to the current workbench dataset)")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .option("--max-samples <n>", "training windows to pool (default 2, cap 8)", toInt)
  .option("--max-frames <n>", "frames per window (default 32, cap 64)", toInt)
  .option("--reduction <mode>", "radial (default; |k| shells) | map2d (keep kx,ky) | both. A radial reduction averages over the DIRECTION of k and destroys an angular signature exactly, so it is a choice the caller makes rather than a default the tool applies silently")
  .option("--nonlinearity <json|path>", "the nonlinear term YOUR candidate assumes, as inline JSON or a path to a JSON file. Omit it and the tool measures the EFFECTIVE symbol, which on a saturated state carries no operator-order information")
  .option("--reaction-basis <degrees>", "comma-separated polynomial degrees (e.g. `2,3,4`) to FIT the reaction at instead of declaring it. Reported at every degree on purpose: a polynomial basis is a deliberate misspecification of a non-polynomial reaction, and too poor a basis is measured to return a confident WRONG SIGN of the decisive transport coefficient with only a worse R2 as the warning")
  .option("--no-null-control", "skip the isotropic surrogate the angular reading is compared against. On by default — an angular number without the estimator's own floor beside it is not a measurement")
  .action(async (o: { dataset?: string; kb?: string; maxSamples?: number; maxFrames?: number; reduction?: string; nonlinearity?: string; reactionBasis?: string; nullControl?: boolean }) => {
    const dataset = o.dataset ?? (process.env.AUTOSIM_INTERNAL_DATASET_ID || undefined);
    if (!dataset) throw new Error("observe operator: pass --dataset <id> or run inside an agent call of a run");
    await observeOperator(resolveKb(o.kb), { ...o, dataset });
  });

for (const tool of ["binned", "residual"] as const) {
  observe.command(tool)
    .description(tool === "binned"
      ? "predict problems: training targets in quantile bins of one input component"
      : "predict problems: a stored program's training residuals (fit, then predict, in the sandboxed evaluator) in quantile bins of one input component")
    .option("--dataset <id>", "dataset id (defaults to the current workbench dataset)")
    .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
    .option("--input <name>", "input array to bin by (default: the first input)")
    .option("--component <i>", "flat component of that input (default 0)", toInt)
    .option("--bins <n>", "number of quantile bins (default 8, 2 to 16)", toInt)
    .option("--simulation <id>", "residual: the program whose training residuals are binned")
    .action(async (o: { dataset?: string; kb?: string; input?: string; component?: number; bins?: number; simulation?: string }) => {
      const dataset = o.dataset ?? (process.env.AUTOSIM_INTERNAL_DATASET_ID || undefined);
      if (!dataset) throw new Error(`observe ${tool}: pass --dataset <id> or run inside an agent call of a run`);
      await observePredict(resolveKb(o.kb), tool, { ...o, dataset });
    });
}

const problem = program.command("problem").description("set up a problem from a data source");
problem.command("new")
  .description("scaffold a rollout problem (trajectories) or a predict problem (examples of input and target arrays) as an application directory from a data file and a draft (schema autosim-problem/1); docs/applications.md, \"Your own problem in five steps\"")
  .requiredOption("--data <path>", "an .npz of named arrays, a directory of .npz files, or a .csv table (predict)")
  .requiredOption("--draft <path>", "the draft JSON: id, fields/scalars/dt/windows (rollout) or protocol/inputs/targets (predict), description, split rule, optional goal and metrics")
  .requiredOption("--out <dir>", "the application directory to write; it must not exist")
  .option("--data-root", "reference the .npz in place (its directory becomes the data root) instead of copying it")
  .option("--check", "validate the draft against the data and print the plan; write nothing")
  .option("--json", "print the report as JSON")
  .action((o: { data: string; draft: string; out: string; dataRoot?: boolean; check?: boolean; json?: boolean }) =>
    problemNewCommand(o));

program.command("setup")
  .description("create the Python environment of the data plane (numerical requirements of py/requirements*.txt) and record its interpreter for later commands")
  .option("--venv <dir>", "environment directory (default: the user cache directory, ~/.cache/autosim/python); keep it outside application repositories")
  .option("--python <python>", "base interpreter, or with uv a version such as 3.12 (default: 3.12 with uv, else the first python3.10 to python3.14 on PATH)")
  .option("--extras <csv>", "extra requirement profiles: media, well, solvers, julia, test (py/requirements-<extra>.txt)")
  .option("--installer <uv|pip>", "installer (default: uv when it is on PATH, else python -m venv and pip)")
  .option("--force", "remove an existing environment at the location and create it again")
  .option("--dry-run", "print the plan; write nothing")
  .option("--show", "print AUTOSIM_EVAL_PYTHON and AUTOSIM_EVAL_PYDIR as shell assignments (eval \"$(autosim setup --show)\"); change nothing")
  .option("--json", "print the report as JSON")
  .action((o: { venv?: string; python?: string; extras?: string; installer?: string; force?: boolean; dryRun?: boolean; show?: boolean; json?: boolean }) =>
    setupCommand(o));
program.command("doctor")
  .description("check Node, the Python environment and its imports, the sandbox, application directories and the agent; print a pass or fail list (exit 1 on a failure)")
  .option("--app <dir>", "an application directory to check (repeatable)", (v: string, prev: string[] = []) => [...prev, v])
  .option("--agent <agent>", "the agent to check, as for `run` (default: the application's agent.yaml, else the launching coding agent). A named agent (this option, or the agent.yaml of an --app directory) gets one short live call to check its login; without one, doctor makes no agent call")
  .option("--json", "print the checks as JSON")
  .action((o: { app?: string[]; agent?: string; json?: boolean }) => doctorCommand(o));
const example = program.command("example").description("the example application of the package");
example.command("copy")
  .description("copy an example application (examples/<name>) into a new directory, with its .gitignore, and print the next commands")
  .argument("<dir>", "the new directory; it must not exist")
  .option("--example <name>", "damped-wave (a damped travelling wave, core environment only) | driven-oscillator (predict protocol starter mapping driving parameters to steady-state response; core environment only) | plankton-patches (a synthetic two-field dataset generated by a staging script; core environment only) | turbulent-radiative-layer-2d (The Well's turbulent radiative layer, a dataset of the AutoSim paper; needs the well extra and a 0.7 GB download)", "damped-wave")
  .option("--stage", "also stage the example's data (runs its staging script with the Python that `autosim setup` recorded; refused for an example whose data is a download)")
  .action((dir: string, o: { example: string; stage?: boolean }) => exampleCopyCommand(dir, o));

const skills = program.command("skills").description("list or install the Agent Skills bundled with AutoSim");
skills.command("list")
  .description("list the bundled Agent Skills (skills/<name>/SKILL.md)")
  .option("--json", "print the list as JSON")
  .action((o: { json?: boolean }) => skillsListCommand(o));
skills.command("install")
  .description("install the bundled Agent Skills into ~/.agents/skills and any detected agent skills directories (Claude Code, Codex CLI, Gemini CLI, Cursor, Sakana Code); in a terminal without options it asks for the scope and the agents")
  .option("--target <names>", "auto (default) | all | comma-separated subset of agents, claude, codex, gemini, cursor, sakana")
  .option("--project", "install into the current project instead of the home directory: the top level of the Git repository that holds the current directory (which can be a parent directory), else the current directory; --dry-run prints it")
  .option("--dir <path>", "install into one explicit directory instead of the per-agent skill directories")
  .option("--dry-run", "print target directories without writing")
  .option("--json", "print the report as JSON")
  .action((o: { target?: string; dir?: string; project?: boolean; dryRun?: boolean; json?: boolean }) => skillsInstallCommand(o));

/** The options of `autosim run`, shared by `autosim init` (which prepares the same run in steps). */
function withRunOptions(cmd: Command): Command {
  return cmd
  .requiredOption("--kb <path>", "the KB file to create, <run dir>/kb.sqlite; the run bundle is written beside it, so the directory must hold no earlier run")
  .option("--datasets <csv>", "comma-separated dataset ids, modelled in this order on one shared KB")
  .option("--app <dir>", "application directory (`<application repo>/autosim`, docs/applications.md) that defines the datasets; repeatable. Without --seed the run writes the seed from these directories", (v: string, prev: string[] = []) => [...prev, v])
  .option("--agent <agent>", "the coding agent that makes the run's calls: claude, codex, gemini, opencode, pi, cursor, antigravity or sakana, optionally with :<model> and @<effort> (claude:claude-opus-5-5@high), or the path of your own adapter; default: the application's agent.yaml, else the coding agent that started AutoSim (docs/coding-agents.md)")
  .option("--iterations <n>", "iterations spent on each dataset (default 0: prepare and score the reference controls only)", toInt)
  .option("--simulation-lang <lang>", "language of the programs the agent writes: python (default) or julia (julia needs bubblewrap)")
  .option("--solved-rmse <n>", "stop a dataset early once every scored channel of its reported version has a val RMSE at or below N (default 1e-4, absolute, in the units of the data; 0 never stops)", parseFloat)
  .option("--previous-kb <path>", "continue a completed run: the kb.sqlite of that run, or its run directory, copied as this run's starting KB")
  .option("--seed <path>", "seed JSON written by py/seed_kb.py, used in place of the seed generated from --app")
  .option("--analysis-media <mode>", "media rendered for the agent's analysis calls: none (default, off) or video (opt-in; requires a video-capable model and increases token usage)")
  .option("--analysis-media-fps <n>", "frame rate (fps) for analysis video renders when --analysis-media video is set (default 4)", toInt)
  .option("--analysis-media-cases <n>", "validation initial conditions included in each comparison video when --analysis-media video is set (default 2)", toInt)
  .option("--metrics-feedback <mode>", "validation metrics surfaced to the agent: full (default) or minimal (val/train RMSE only, typically paired with --analysis-media video)")
  .option("--no-analysis-content", "skip generating analysis-content/ (math-to-code mappings, parameter tracking, run summary and plain-language summary) to save tokens")
  .option("--quiet", "suppress the progress lines and the heartbeat on stderr (failure causes are still printed)")
  .option("--verbose", "also print diagnostic lines on stderr: the provider command line of each agent call, horizon clamps of the held-out pass")
  // Kept for reruns and tests, hidden from the help: a pinned selection horizon, and the stub
  // evaluator and analysis method (no Python, no agent).
  .addOption(new Option("--window-horizon <n>", "pin the selection horizon to N steps").argParser(toInt).hideHelp())
  .addOption(new Option("--eval <kind>", "subprocess | stub").default("subprocess").hideHelp())
  .addOption(new Option("--analysis <kind>", "agent | stub").default("agent").hideHelp());
}

/** The refusal of a run without `--datasets`; with `--app` it lists the datasets of those
 *  applications, so the line to type is in the message (the choice stays the user's: the order of
 *  the datasets is part of a run). */
function missingDatasetsMessage(app: string[] | undefined): string {
  const base = "run: name the datasets with --datasets";
  if (!app?.length) return base;
  try {
    const ids = applicationDatasetIds(app);
    return ids.length ? `${base} (the application defines: ${ids.join(", ")})` : base;
  } catch (e) {
    return `${base} (the datasets of the application could not be listed: ${(e as Error).message})`;
  }
}

/** Commander option values of a run-like command, checked and mapped to `RunCmdOpts`. */
function runOptsFrom(opts: Record<string, unknown>): RunCmdOpts {
  const evalKind = opts.eval as string;
  const analysis = opts.analysis as string;
  if (evalKind !== "stub" && evalKind !== "subprocess") {
    throw new Error(`--eval must be stub|subprocess, got '${evalKind}'`);
  }
  if (!["stub", "agent"].includes(analysis)) {
    throw new Error(`--analysis must be stub|agent, got '${analysis}'`);
  }
  if (!opts.datasets) throw new Error(missingDatasetsMessage(opts.app as string[] | undefined));
  const analysisMedia = opts.analysisMedia as string | undefined;
  if (analysisMedia !== undefined && analysisMedia !== "none" && analysisMedia !== "video") {
    throw new Error(`--analysis-media must be none|video, got '${analysisMedia}'`);
  }
  const metricsFeedback = opts.metricsFeedback as string | undefined;
  if (metricsFeedback !== undefined && metricsFeedback !== "full" && metricsFeedback !== "minimal") {
    throw new Error(`--metrics-feedback must be full|minimal, got '${metricsFeedback}'`);
  }
  // Every option above must be forwarded here, or it is dropped to its schema default.
  return {
    kb: opts.kb as string,
    datasets: opts.datasets as string | undefined,
    agent: opts.agent as string | undefined,
    modelLang: opts.simulationLang as string | undefined, // commander camelCases --simulation-lang to simulationLang
    iterations: opts.iterations as number | undefined,
    previousKb: opts.previousKb as string | undefined,
    solvedRmse: opts.solvedRmse as number | undefined,
    windowHorizon: opts.windowHorizon as number | undefined,
    seed: opts.seed as string | undefined,
    app: opts.app as string[] | undefined,
    ...(analysisMedia !== undefined ? { analysisMedia: analysisMedia as "none" | "video" } : {}),
    ...(opts.analysisMediaFps !== undefined ? { analysisMediaFps: opts.analysisMediaFps as number } : {}),
    ...(opts.analysisMediaCases !== undefined ? { analysisMediaCases: opts.analysisMediaCases as number } : {}),
    ...(metricsFeedback !== undefined ? { metricsFeedback: metricsFeedback as "full" | "minimal" } : {}),
    analysisContent: opts.analysisContent !== false,
    eval: evalKind as "stub" | "subprocess",
    analysis: analysis as "stub" | "agent",
    quiet: opts.quiet === true,
  };
}

withRunOptions(program
  .command("run")
  .description("search for a simulation of each dataset: per iteration the agent chooses a parent, writes one candidate program, AutoSim scores and admits it, and the agent writes it up; the bundle (run.json, attempts/, summary.md, metrics.json) is written beside the KB"))
  .action(async (opts: Record<string, unknown>) => {
    setVerbose(opts.verbose === true);
    await runCommand(runOptsFrom(opts), { kind: "run", args: process.argv.slice(2) });
  });

withRunOptions(program
  .command("init")
  .description("prepare a run executed in steps with `autosim iter`: create and seed the KB and its bundle, store the run's options in the KB and score the reference controls of the first dataset; runs no iteration (takes every option of `run`)"))
  .action(async (opts: Record<string, unknown>) => {
    setVerbose(opts.verbose === true);
    await initCommand(runOptsFrom(opts));
  });

program
  .command("evaluate")
  .description("score one program on a dataset with the run's evaluator (validation split) and print the metrics as JSON; writes nothing to any KB; exit 4 when the program did not produce a scored evaluation")
  .requiredOption("--program <file>", "the program to evaluate: a rollout in a .py or .jl file")
  .option("--kb <path>", "read the problem from a KB prepared with `init`, or from a run's KB (a copy is read; the KB is not written)")
  .option("--datasets <csv>", "without --kb: the dataset ids of the problem, as for `run`; the first is evaluated unless --dataset is given")
  .option("--dataset <id>", "the dataset of the problem to evaluate on")
  .option("--app <dir>", "application directory that defines the datasets (repeatable, as for `run`)", (v: string, prev: string[] = []) => [...prev, v])
  .option("--seed <path>", "seed JSON written by py/seed_kb.py, used in place of the seed generated from --app")
  .option("--refit", "predict problems with refit splits: also fit the program once per declared training subset and print the refits (parameters, scores, held-out scores) under `refit`")
  .addOption(new Option("--window-horizon <n>", "selection horizon of the validation rollout").argParser(toInt).hideHelp())
  .addOption(new Option("--eval <kind>", "subprocess | stub").default("subprocess").hideHelp())
  .action(async (opts: Record<string, unknown>) => {
    const evalKind = opts.eval as string;
    if (evalKind !== "stub" && evalKind !== "subprocess") {
      throw new Error(`--eval must be stub|subprocess, got '${evalKind}'`);
    }
    if (!opts.kb && !opts.datasets) {
      throw new Error("evaluate: provide --kb or --datasets");
    }
    await evaluateCommand({
      program: opts.program as string,
      kb: opts.kb as string | undefined,
      datasets: opts.datasets as string | undefined,
      dataset: opts.dataset as string | undefined,
      // A run spec names one agent; evaluate calls none.
      agent: "none",
      seed: opts.seed as string | undefined,
      app: opts.app as string[] | undefined,
      windowHorizon: opts.windowHorizon as number | undefined,
      refit: opts.refit === true,
      eval: evalKind as "stub" | "subprocess",
    });
  });

program
  .command("iter")
  .description("run the next iteration of a run prepared with `autosim init`, with the options stored in its KB; exit 3 when the run is already complete")
  .requiredOption("--kb <path>", "the KB written by `autosim init`")
  .option("--quiet", "suppress the progress lines and the heartbeat on stderr (failure causes are still printed)")
  .option("--verbose", "also print diagnostic lines on stderr (as for `run`)")
  .action(async (opts: { kb: string; quiet?: boolean; verbose?: boolean }) => {
    setVerbose(opts.verbose === true);
    await iterCommand({ kb: opts.kb, quiet: opts.quiet === true });
  });

program
  .command("analyze")
  .description("generate or backfill analysis-content/ (math-to-code mappings, parameter tracking, discoveries and the plain summary) for a run bundle; exit 4 when any item fails, 26 or 75 when the agent cannot run or meets a usage limit (as for `run`)")
  .requiredOption("--kb <path>", "path to the run directory or its kb.sqlite file")
  .option("--agent <agent>", "agent to use (default: the run's recorded agent, else the launching coding agent)")
  .option("--versions <csv>", "comma-separated version ids to map; a valid mapping already on disk is kept, so a listed version that has one is not mapped again (default: every admitted version lacking a valid mapping)")
  .option("--retry-failed", "retry versions whose previous mapping generation failed", false)
  .option("--no-discoveries", "skip writing discoveries.md and plain-summary.md")
  .option("--quiet", "suppress progress lines on stderr", false)
  .addOption(new Option("--analysis <kind>", "agent | stub").default("agent").hideHelp())
  .action(async (opts: { kb: string; agent?: string; versions?: string; retryFailed?: boolean; discoveries?: boolean; quiet?: boolean; analysis?: string }) => {
    if (opts.analysis && opts.analysis !== "agent" && opts.analysis !== "stub") {
      throw new Error(`--analysis must be stub|agent, got '${opts.analysis}'`);
    }
    await analyzeCommand({
      kb: opts.kb,
      agent: opts.agent,
      versions: opts.versions,
      retryFailed: opts.retryFailed === true,
      discoveries: opts.discoveries !== false,
      quiet: opts.quiet === true,
      analysis: (opts.analysis ?? "agent") as "agent" | "stub",
    });
  });

const kb = program.command("kb").description("inspect the knowledge base of a run");
kb.command("status")
  .description("count the datasets, simulations, calibrations, analyses and observations, with the best simulation of each dataset, as JSON")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .action((o: { kb?: string }) => kbStatus(resolveKb(o.kb)));
const capability = kb.command("capability", { hidden: true }).description("inspect portable capabilities");
capability.command("ls")
  .description("every capability definition with its shelf rank and reuse count")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .option("--dataset <id>", "rank as the shelf of this dataset would (omit = every capability in the KB)")
  .action((o: { kb?: string; dataset?: string }) => capabilityLs(resolveKb(o.kb), o));
kb.command("journal")
  .description("list the development journal (selection and tried entries, one per row) as JSON; read-only, refused to agents")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .option("--dataset <id>", "only this dataset's entries")
  .action((o: { kb?: string; dataset?: string }) => journalLs(resolveKb(o.kb), o));
kb.command("query", { hidden: true })
  .description("rank the KB records by a free-text query, as JSON")
  .argument("<text>", "free-text query")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .option("--k <n>", "max hits", (v) => parseInt(v, 10), 10)
  .action((text: string, o: { kb?: string; k: number }) => kbQuery(resolveKb(o.kb), text, o.k));
const dataset = program.command("dataset", { hidden: true }).description("inspect the datasets of a KB");
dataset.command("ls")
  .description("list the datasets of the KB as JSON")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .action((o: { kb?: string }) => datasetLs(resolveKb(o.kb)));

const simulation = program.command("simulation").description("inspect the simulations of a KB");
simulation.command("ls")
  .description("list the simulations of the KB as JSON")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .option("--dataset <id>", "filter by dataset")
  // The agent prompts name `--status active`; every stored simulation is active.
  .option("--status <status>", "active")
  .action((o: { kb?: string; dataset?: string; status?: "active" }) => simulationLs(resolveKb(o.kb), o));
simulation.command("show")
  .description("one simulation with its metrics, code, parents and children")
  .argument("<id>", "simulation id")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .addOption(jsonOption())
  .action((id: string, o: { kb?: string; json?: boolean }) => simulationShow(resolveKb(o.kb), id, o));
simulation.command("best")
  .description("the reported version of a dataset")
  .requiredOption("--dataset <id>", "dataset id")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .addOption(jsonOption())
  .action((o: { kb?: string; dataset: string; json?: boolean }) => simulationBest(resolveKb(o.kb), o));
simulation.command("note", { hidden: true })
  .description("set a simulation's notes (annotation)")
  .argument("<id>", "simulation id")
  .requiredOption("--text <text>", "note text")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .action((id: string, o: { kb?: string; text: string }) => simulationNote(resolveKb(o.kb), id, o));

const viz = program.command("viz").description("visualize a run (finished or running)");
viz.command("ui")
  .description("open runs in the AutoSim viewer, served on 127.0.0.1; the page follows a run that is still going")
  .argument("<runs...>", "run directories, kb.sqlite paths, or directories that hold run directories")
  .option("--port <n>", "port to bind on 127.0.0.1 (default: the first free port from 8780 to 8799)", toInt)
  .option("--headless", "print the address without opening a browser", false)
  .action((runs: string[], o: { port?: number; headless?: boolean }) => vizUi(runs, o));
viz.command("graph")
  .description("print the experiment's datasets/simulations/analyses as an ASCII graph")
  .argument("<experiment>", "run dir (with kb.sqlite) or a kb.sqlite path")
  .action((p: string) => vizGraph(p));
viz.command("rmse")
  .description("roll a simulation out vs its dataset's real data; print per-step RMSE")
  .argument("<experiment>", "run dir (with kb.sqlite) or a kb.sqlite path")
  .requiredOption("--simulation <id>", "simulation id to evaluate")
  .option("--max-samples <n>", "max val samples to average over", (v) => parseInt(v, 10))
  .action((p: string, o: { simulation: string; maxSamples?: number }) => vizRmse(p, o));
viz.command("animate")
  .description("render (and cache) a real-vs-simulation rollout animation for a simulation")
  .argument("<experiment>", "run dir (with kb.sqlite) or a kb.sqlite path")
  .requiredOption("--simulation <id>", "simulation id to animate")
  .option("--force", "regenerate even if a cached animation exists", false)
  .option("--n-steps <n>", "rollout steps (default 64)", (v) => parseInt(v, 10))
  .option("--n-samples <n>", "number of trajectories to render (default 3)", (v) => parseInt(v, 10))
  .option("--fps <n>", "frames per second", (v) => parseInt(v, 10))
  .option("--out-dir <dir>", "where to write media; defaults to the current directory. NEVER writes into <experiment> unless you point it there")
  .action((p: string, o: { simulation: string; force?: boolean; nSteps?: number; nSamples?: number; fps?: number; outDir?: string }) => vizAnimate(p, o));
viz.command("frames")
  .description("render static 2-panel [GT | sim] PNGs at selected timesteps for post-hoc visual inspection")
  .argument("<experiment>", "run dir (with kb.sqlite) or a kb.sqlite path")
  .requiredOption("--simulation <id>", "simulation id to render")
  .option("--steps <csv>", "0-indexed timesteps, comma-separated (default 0,64,128,192,256; terminal always added)")
  .option("--n-steps <n>", "max horizon to roll (capped at trajectory length; default 256)", (v) => parseInt(v, 10))
  .option("--n-samples <n>", "number of trajectories/seeds to render (default 1)", (v) => parseInt(v, 10))
  .option("--field <n>", "field/channel index to show, in the order of the dataset's fields (default 0: the first field)", (v) => parseInt(v, 10))
  .option("--seed <n>", "base sample seed (default 0)", (v) => parseInt(v, 10))
  .action((p: string, o: { simulation: string; steps?: string; nSteps?: number; nSamples?: number; field?: number; seed?: number }) => vizFrames(p, o));
viz.command("views")
  .description("run the application's views (views/<dataset>.py) again on a finished run, into <experiment>/views/")
  .argument("<experiment>", "run dir (with kb.sqlite) or a kb.sqlite path")
  .option("--simulation <id>", "only this version (default: every stored version)")
  .action((p: string, o: { simulation?: string }) => vizViews(p, o));
viz.command("export")
  .description("write the data of the results page (runs.json and one directory per dataset) for one or more runs")
  .argument("<experiment...>", "run dirs (with kb.sqlite) or kb.sqlite paths")
  .requiredOption("--out <dir>", "output directory; the run directories are only read")
  .action((p: string[], o: { out: string }) => vizExport(p, o));

const analysis = program.command("analysis").description("inspect the analyses of a KB");
analysis.command("ls")
  .description("list the analyses (one per attempt) of the KB")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .option("--dataset <id>", "filter by dataset")
  .addOption(jsonOption())
  .action((o: { kb?: string; dataset?: string; json?: boolean }) => analysisLs(resolveKb(o.kb), o));

const observation = program.command("observation", { hidden: true }).description("inspect the stored observation records of candidates");
observation.command("ls")
  .description("list the observation records as JSON")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .option("--dataset <id>", "filter by dataset")
  .option("--simulation <id>", "filter by source simulation")
  .option("--status <s>", "complete | failed")
  .action((o: {
    kb?: string; dataset?: string; simulation?: string; status?: "complete" | "failed";
  }) => observationLs(resolveKb(o.kb), o));
observation.command("show")
  .description("one observation record as JSON")
  .argument("<id>", "observation id")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .action((id: string, o: { kb?: string }) => observationShow(resolveKb(o.kb), id));

const calibration = program.command("calibration", { hidden: true }).description("inspect calibrations (reusable fitting code)");
calibration.command("ls")
  .description("list the calibrations as JSON")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .option("--dataset <id>", "filter by dataset")
  .action((o: { kb?: string; dataset?: string }) => calibrationLs(resolveKb(o.kb), o));
calibration.command("show")
  .description("one calibration as JSON")
  .argument("<id>", "calibration id")
  .option("--kb <path>", "path to the KB SQLite file (or $AUTOSIM_INTERNAL_KB)")
  .action((id: string, o: { kb?: string }) => calibrationShow(resolveKb(o.kb), id));

program.parseAsync(process.argv).catch((err: unknown) => {
  // A run directory that already holds a run is a usage error: the next commands, no stack.
  if (err instanceof BundleReuseError) {
    process.stderr.write(runDirCollisionMessage(err.path));
    process.exit(1);
  }
  // A dataset without data access is a usage error too: one line, no stack.
  if (err instanceof MissingDataAccessError) {
    process.stderr.write(`error: ${err.message}\n`);
    process.exit(1);
  }
  // The application code failed its check before the run: the problems as a run error, no stack.
  if (err instanceof ApplicationCodeError) {
    process.stderr.write(formatRunError(err.runError()));
    process.exit(1);
  }
  // Name ENOSPC explicitly (a full disk is a common cause: KB/result/bundle writes throw, and the
  // run bundle may be truncated).
  const code = (err as { code?: unknown })?.code;
  if (code === "ENOSPC") {
    process.stderr.write("error: DISK FULL (ENOSPC) — a write failed; KB / metrics.json / bundle may be truncated. Free space and re-run.\n");
  }
  // A refusal (a plain Error: a missing file, an unknown dataset, a bad option value) prints its
  // message. A programming error (TypeError, RangeError and the like) and any error under
  // --verbose print the stack, which names where the run died.
  const showStack = err instanceof Error && (err.constructor !== Error || isVerbose() || process.argv.includes("--verbose"));
  process.stderr.write(`error: ${err instanceof Error ? (showStack ? (err.stack ?? err.message) : err.message) : String(err)}\n`);
  // Die now, not "once the event loop happens to drain". `exitCode = 1` alone is a request, and any
  // still-referenced handle (a detached child, an open socket) would keep the dead process waiting at
  // zero CPU. Command handlers own their own cleanup in `finally` blocks, which have already run by
  // the time this catch fires, so there is nothing left to flush; stderr above is a synchronous write.
  process.exit(1);
});
