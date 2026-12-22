// `autosim run`: drive the discovery loop (`autosim run --datasets a,b,c --kb ...`).
//
// Eval and analysis are selectable: the data-plane subprocess and the agent method (the
// defaults), or the stubs (no Python, no agent; test seams). With --seed, the KB is warm-started
// from a seed JSON first (each declared dataset with its description, rubric and reference
// sources), so the loop runs against real access code, not placeholders.

import { readFileSync, existsSync, mkdirSync, readdirSync, rmSync, statSync } from "node:fs";
import { copyKbFile } from "../../kb/readOnly.js";
import { resolve, join, dirname } from "node:path";

import { KB } from "../../kb/store.js";
import { StubEvalClient } from "../../eval/stub.js";
import { SubprocessEvalClient } from "../../eval/subprocess.js";
import { acquireEvalScratch, acquireSplitCache, type ScratchLease } from "../../eval/runScratch.js";
import { StubAnalysis } from "../../analysis/stub.js";
import { AgentAnalysis } from "../../analysis/agent.js";
import {
  AgentSelection, AgentSummary, StubSelection, StubSummary,
  type SelectionMethod, type SummaryMethod,
} from "../../analysis/iterationCalls.js";
import {
  detectLibraries, detectJuliaLibraries, takeProbeProvenance,
} from "../../analysis/libraries.js";
import { renderAgentSkill, type SkillBundle } from "../../analysis/skill.js";
import type { EvalClient } from "../../eval/client.js";
import type { AnalysisMethod } from "../../analysis/method.js";
import { runDiscovery, summarizeIterations } from "../../loop/discovery.js";
import { createTrainWorkspaceLoader, type TrainWorkspace } from "../../analysis/trainWorkspace.js";
import type { IterationLog, LoopCarry, RunCursor } from "../../loop/types.js";
import { INFRASTRUCTURE_FAILURE_EXIT_CODE, INFRASTRUCTURE_FAILURE_STATUS } from "../../loop/infraFailure.js";
import { STALLED_SEARCH_EXIT_CODE, STALLED_SEARCH_STATUS } from "../../loop/stallGuard.js";
import { ADMISSION_TIER } from "../../selection/criterion.js";
import {
  RunSpec,
} from "../../protocol/runspec.js";
import { SeedFile } from "../../protocol/seed.js";
import { applicationDirs, applyAppOption, registerSeedApplications } from "../../config/application.js";
import { applicationAgentConfig } from "../../config/agent.js";
import { checkApplicationCode } from "../../config/appCheck.js";
import { runDefaultMetrics } from "../../config/defaultMetric.js";
import { describeAgent, describeAgentLine, describeRunAgents, resolveRunAgents, type RunAgents } from "../../agents/resolve.js";
import { seedInto } from "./seed.js";
import { applicationSeed } from "./problem.js";
import {
  continuationLine as continuedDatasetLine, definitionFingerprint, definitionMetaKey, definitionMetricKeys,
  goalFingerprint, previousRunSeed,
  refreshContinuedDatasets, rescoreEarlierVersions, storedDefinition, continuationDatasetEvent, recordContinuation,
  type ContinuationDatasetEvent, type ContinuationEvent,
} from "./continuation.js";
import { readGoalState } from "../../goal/goal.js";
import { BundleReuseError, RunBundle, assertFreshBundleDestination, sha256 } from "../../loop/bundle.js";
import { headText } from "../../loop/runSummary.js";
import { RunProgress } from "../../loop/progress.js";
import { continuationCommand, type RunError } from "../../loop/runError.js";
import { kbVersionCount, stoppedRunCommand } from "../runDirCollision.js";
import { goalRunRecords, prepareRunGoals, restoreRunGoals } from "../../goal/run.js";
import { PROVIDER_USAGE_LIMIT_STATUS, USAGE_LIMIT_EXIT_CODE } from "../../analysis/usageLimit.js";
import { AGENT_FAILURE_EXIT_CODE, AGENT_FAILURE_STATUS } from "../../agents/failure.js";
import { FAILED_AGENT_CALLS_EXIT_CODE, FAILED_AGENT_CALLS_STATUS } from "../../loop/discovery.js";
import { endLiveAgentGroups } from "../../analysis/agentProcess.js";
import { appendCallUsage } from "../../analysis/callUsage.js";
import { exportMetricSandbox, metricWorkerPreflight } from "../../goal/metricSandbox.js";
import { DEFAULT_OBSERVE_PROXY } from "../../observation/proxy.js";
import { agentObserveReadsData } from "../../analysis/agentSandbox.js";
import { computeObservationProfile } from "./observe.js";
import { DYNAMICS_GATE_DEFAULT_TAU } from "../../selection/dynamicsGate.js";
import { deliversStaticFields } from "../../loop/staticFields.js";
import { analysisContentHooks } from "../../analysisContent/hook.js";
import { renderDataVideo } from "../../viz/animate.js";
import { viewHooks } from "../../viz/views.js";
import { isPredictDataset } from "../../loop/predictProtocol.js";

export type EvalKind = "stub" | "subprocess";
export type AnalysisKind = "stub" | "agent";

/** The run-spec fields given on the command line. */
export interface InlineSpec {
  /** Comma-separated dataset ids, modelled in this order. */
  datasets?: string;
  /** The agent spec (`src/agents/spec.ts`); resolved by `resolveRunAgents` before the spec is built. */
  agent?: string;
  modelLang?: string;
  iterations?: number;
  previousKb?: string;
  solvedRmse?: number;
  windowHorizon?: number;
  analysisContent?: boolean;
  analysisMedia?: "none" | "video";
  analysisMediaFps?: number;
  analysisMediaCases?: number;
  metricsFeedback?: "full" | "minimal";
}

export interface RunCmdOpts extends InlineSpec {
  kb: string;
  /** `--app <dir>` (repeatable): application directories, exported as `AUTOSIM_APP_DIR` for the run
   *  and its subprocesses and recorded as `spec.applications` (docs/applications.md). */
  app?: string[];
  /** Optional seed JSON (from py/seed_kb.py) to warm-start the KB before running. */
  seed?: string;
  eval: EvalKind;
  analysis: AnalysisKind;
  quiet?: boolean;
}

const csv = (s?: string): string[] =>
  (s ?? "").split(",").map((x) => x.trim()).filter(Boolean);

/** Build and validate a RunSpec from the command-line flags. */
export function buildRunSpec(o: InlineSpec): RunSpec {
  const ids = csv(o.datasets);
  const datasets = ids.map((id) => ({ id }));
  const id = `inline-${ids.at(-1) ?? "run"}`;
  return RunSpec.parse({
    id,
    datasets,
    agent: o.agent?.trim() || undefined,
    modelLang: o.modelLang?.trim() || undefined,
    iterations: o.iterations ?? 0,
    previousKb: o.previousKb?.trim() || null,
    solvedRmse: o.solvedRmse,
    windowHorizon: o.windowHorizon,
    ...(o.analysisContent !== undefined ? { analysisContent: o.analysisContent } : {}),
    ...(o.analysisMedia !== undefined ? { analysisMedia: o.analysisMedia } : {}),
    ...(o.analysisMediaFps !== undefined ? { analysisMediaFps: o.analysisMediaFps } : {}),
    ...(o.analysisMediaCases !== undefined ? { analysisMediaCases: o.analysisMediaCases } : {}),
    ...(o.metricsFeedback !== undefined ? { metricsFeedback: o.metricsFeedback } : {}),
  });
}

export function buildEval(kind: EvalKind): EvalClient {
  return kind === "subprocess" ? new SubprocessEvalClient() : new StubEvalClient();
}

/** Everything about the RUN ENVIRONMENT the agent is told about, probed ONCE per run. Both the
 *  prompt and the skill tree render from exactly these facts, so the two can never disagree. */
export interface AgentEnvironment {
  pythonLibs: string[];
  juliaLibs?: ReturnType<typeof detectJuliaLibraries>;
  /** The in-run skill tree; run-constant, so it is hashed and written once. */
  skill: SkillBundle;
}

/** Probe the data-plane environment and render the run-stable agent material from it. Only called
 *  for an agent run: each probe costs subprocesses, and a stub/reference run advertises nothing.
 *  `staticFields`: a dataset of the run declares static fields (`runDeliversStaticFields`). */
export function probeAgentEnvironment(spec: RunSpec, staticFields = false): AgentEnvironment {
  const pythonLibs = detectLibraries();
  // Advertise from reality for Julia too, and only worth its subprocesses on a julia run: the
  // prompt names what actually loads AND what explicitly does not.
  const juliaLibs = spec.modelLang === "julia" ? detectJuliaLibraries() : undefined;
  const skill = renderAgentSkill({
    language: spec.modelLang,
    staticFields,
    observe: true,
    // The agent's own observe calls cannot read the data inside the agent sandbox; the
    // observation proxy answers them for a run with the KB shim.
    ...(!agentObserveReadsData() && DEFAULT_OBSERVE_PROXY === "off" ? { agentObserve: false } : {}),
    mc: ADMISSION_TIER,
    pythonLibs,
    juliaLibs,
    evalPython: process.env.AUTOSIM_EVAL_PYTHON ?? null,
  });
  return { pythonLibs, juliaLibs, skill };
}

export function buildMethod(
  kind: AnalysisKind,
  kbPath: string,
  spec: RunSpec,
  o: {
    secretEnv?: NodeJS.ProcessEnv;
    environment?: AgentEnvironment;
    loadTrainWorkspace?: (datasetId: string) => Promise<TrainWorkspace | null>;
  } = {},
): AnalysisMethod {
  // Give the agent the libraries actually importable in the data-plane env.
  if (kind === "agent") {
    const env: Partial<AgentEnvironment> & Pick<AgentEnvironment, "pythonLibs"> =
      o.environment ?? { pythonLibs: [] };
    return new AgentAnalysis({
      kbPath,
      observationTools: true,
      loadObservationProfile: (datasetId, visualOutPath) => computeObservationProfile(
        kbPath, { dataset: datasetId, visualOutPath },
      ),
      nScoredFieldsFor: (datasetId: string) => spec.nScoredFieldsBy?.[datasetId],
      availableLibs: env.pythonLibs,
      juliaLibs: env.juliaLibs,
      agentSkill: env.skill,
      secretEnv: o.secretEnv,
      bundleDir: dirname(resolve(kbPath)),
      loadTrainWorkspace: o.loadTrainWorkspace,
      ...(spec.analysisMedia !== undefined ? { analysisMedia: spec.analysisMedia } : {}),
      ...(spec.analysisMediaFps !== undefined ? { analysisMediaFps: spec.analysisMediaFps } : {}),
      ...(spec.metricsFeedback !== undefined ? { metricsFeedback: spec.metricsFeedback } : {}),
      ...(spec.analysisMedia === "video" ? {
        loadObservationVideo: async (datasetId: string, outPath: string, fps: number): Promise<string | null> => {
          const readKb = new KB(kbPath);
          try {
            const ds = readKb.getDataset(datasetId);
            if (!ds || isPredictDataset(ds)) return null;
            const res = await renderDataVideo({
              datasetId,
              accessCode: ds.accessCode,
              outPath,
              fps,
              fieldNames: ds.fieldNames,
            });
            return res.ok ? (res.path ?? null) : null;
          } finally {
            readKb.close();
          }
        },
      } : {}),
    });
  }
  return new StubAnalysis();
}

/** The iteration's two AUXILIARY calls (selection + evaluation), built to match the analysis kind.
 *
 *  - `agent`  → real agent calls on the SAME agent the generation call uses, with the same model and
 *               effort: a run's three calls are one agent taking three turns.
 *  - `stub`   → deterministic fakes, so a stub run still exercises the three-call SHAPE.
 *
 *
 *  Both are given the READ-ONLY `autosim` shim when the run's KB access allows it, so the selection
 *  call can `simulation show` a node before choosing it. They can never curate: the framework stays
 *  the single KB writer and their output is parsed control-plane-side. */
export function buildIterationCalls(
  kind: AnalysisKind, kbPath: string, o: {
    secretEnv?: NodeJS.ProcessEnv;
    loadTrainWorkspace?: (datasetId: string) => Promise<TrainWorkspace | null>;
    minimalMetrics?: boolean;
  } = {},
): { selector?: SelectionMethod; summarizer?: SummaryMethod } {
  if (kind === "stub") return { selector: new StubSelection(), summarizer: new StubSummary() };
  const auxOpts = {
    kbPath,
    secretEnv: o.secretEnv,
    bundleDir: dirname(resolve(kbPath)),
    loadTrainWorkspace: o.loadTrainWorkspace,
    ...(o.minimalMetrics !== undefined ? { minimalMetrics: o.minimalMetrics } : {}),
  };
  return { selector: new AgentSelection(auxOpts), summarizer: new AgentSummary(auxOpts) };
}

/** Whether a dataset of the run declares static fields: the skill tree then documents the fifth
 *  rollout argument. */
export function runDeliversStaticFields(kb: KB, spec: RunSpec): boolean {
  return spec.datasets.some((d) => deliversStaticFields(kb.getDataset(d.id) ?? {}));
}

/** The values of the credential variables that the application's agent.yaml names under
 *  `secret_env`, read from the environment of `autosim`. Values are never written to specs or
 *  artifacts; only the names are recorded. */
export function namedSecretEnv(names: readonly string[] = []): NodeJS.ProcessEnv {
  const result: NodeJS.ProcessEnv = {};
  for (const name of names) {
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) throw new Error(`invalid credential environment name: ${name}`);
    const value = process.env[name];
    if (value === undefined) throw new Error(`credential environment variable is not set: ${name}`);
    result[name] = value;
  }
  return result;
}

/** A dataset of the run that the real evaluator cannot read: absent from the KB, or present with no
 *  loader in its access code (a dataset named without `--app` or `--seed`). */
export class MissingDataAccessError extends Error {
  constructor(readonly datasets: string[]) {
    super(`dataset ${datasets.map((d) => `'${d}'`).join(", ")} has no data access: load its application ` +
      "with --app <dir>, or give a seed with --seed (a first application to try: `autosim example copy first-run --stage`)");
    this.name = "MissingDataAccessError";
  }
}

/** Refuse, before the first agent call, a search (the subprocess evaluator and the agent) on a
 *  dataset without a data loader; otherwise the first call fails at the dataset's first read. */
export function assertDataAccess(kb: KB, spec: RunSpec): void {
  const missing = spec.datasets.map((d) => d.id).filter((id) => !/\bload_samples\b/.test(kb.getDataset(id)?.accessCode ?? ""));
  if (missing.length) throw new MissingDataAccessError(missing);
}

/** Refuse a run whose requested dataset is not in the KB after seeding — the unknown-name failure.
 *
 *  Without it an unregistered dataset name does NOT raise. The loop's `ensureDataset` invents a
 *  placeholder whose access code is a COMMENT, every iteration produces nothing evaluable, and the
 *  process exits **0** after spending its whole agent budget. A loud config refusal before the first
 *  iteration is better than a silent success.
 *
 *  Scoped deliberately to the SEEDED path. A run with no `--seed` (unit tests, hermetic smokes, a
 *  KB warm-started some other way) legitimately relies on the placeholder and is untouched. The
 *  predicate is KB presence, NOT presence in the seed file, which is what keeps
 *  `--previous-kb` correct: a dataset carried in from the copied KB passes even if the
 *  registry no longer emits it. */
export function assertDeclaredDatasetsSeeded(kb: KB, spec: RunSpec, seedIds: string[]): void {
  const missing = spec.datasets.filter(({ id }) => !kb.getDataset(id));
  if (missing.length === 0) return;
  const known = [...new Set([...seedIds, ...kb.listDatasets().map((d) => d.id)])].sort();
  const named = missing.map(({ id }) => `'${id}'`).join(", ");
  throw new Error(
    `unknown dataset: ${named} — not in the seed and not in the KB, so this run would model a ` +
    "placeholder, evaluate nothing, and still exit 0 after spending its whole agent budget." +
    ` Known dataset ids: ${known.join(", ") || "none"}.`,
  );
}

/** Refuse a run whose seed file is missing, or whose datasets are not all in it, before anything is
 *  written. */
export function assertDatasetsInSeed(seedPath: string, spec: RunSpec): void {
  if (!existsSync(seedPath)) throw new Error(`no seed file at ${seedPath}`);
  const seed = SeedFile.parse(JSON.parse(readFileSync(seedPath, "utf8")));
  const known = new Set(seed.datasets.map((d) => d.id));
  const missing = spec.datasets.filter(({ id }) => !known.has(id));
  if (missing.length === 0) return;
  throw new Error(
    `unknown dataset: ${missing.map(({ id }) => `'${id}'`).join(", ")} — not in the seed. ` +
    `Known dataset ids: ${[...known].sort().join(", ") || "none"}.`,
  );
}

/** The metric definitions a seed records for a dataset (null: none). */
function metricDefinitionsOf(seed: SeedFile | null, datasetId: string): unknown {
  return (seed?.applications ?? []).find((a) => a.metricDefinitions?.[datasetId])?.metricDefinitions?.[datasetId] ?? null;
}

function readSeedFile(seedPath: string): SeedFile {
  return SeedFile.parse(JSON.parse(readFileSync(seedPath, "utf8")));
}

/** Warm-start the KB from a seed file. Returns the seed's own dataset ids, so a refusal downstream
 *  can name what WAS available. */
export function seedForRun(kb: KB, seedPath: string, spec: RunSpec): string[] {
  const seed = SeedFile.parse(JSON.parse(readFileSync(seedPath, "utf8")));
  // The agent sandbox hides the data roots the seed records for its applications. A seed generated
  // with other application directories than this run loads is named on stderr: its access code,
  // descriptions and rubrics came from those directories.
  registerSeedApplications(seed.applications);
  const seedDirs = (seed.applications ?? []).map((a) => a.dir).join(":");
  const runDirs = applicationDirs().join(":");
  if (seedDirs !== runDirs) {
    writeProgress(`[app] seed applications (${seedDirs || "none"}) differ from AUTOSIM_APP_DIR (${runDirs || "none"})\n`);
  }
  const seedIds = seed.datasets.map((d) => d.id);
  const declared = spec.datasets.map((d) => d.id);
  if (!declared.length) return seedIds;
  // A continuation takes its datasets from the copied KB, refreshed from the current application files
  // by `refreshContinuedDatasets`; seedInto skips datasets already present, so it seeds only those
  // missing from it. A dataset with no description is an accident: refused here.
  seedInto(kb, seed, { only: new Set(declared), requireDescription: true });
  return seedIds;
}

/** The datasets of the spec whose problem metrics file sets `penalties.dynamics: false`, read from
 *  the seed's `applications[].metricDefinitions` (written by `py/seed_kb.py` from
 *  `<app dir>/metrics/<kind>.json`). */
export function dynamicsPenaltyOffDatasets(seed: SeedFile, spec: RunSpec): string[] {
  const off = new Set<string>();
  for (const app of seed.applications ?? []) {
    for (const [id, defs] of Object.entries(app.metricDefinitions ?? {})) {
      if (defs.penalties.dynamics === false) off.add(id);
    }
  }
  // A `predict` problem has no trajectory, so it has no dynamics penalty either.
  for (const d of seed.datasets) if (d.protocol?.kind === "predict") off.add(d.id);
  return spec.datasets.map((d) => d.id).filter((id) => off.has(id));
}

/** The run-wide settings that come from the problem definitions in the seed, which the run spec,
 *  the KB step state and run.json record:
 *  - a problem that switches the dynamics penalty off reports no `valDynamicsPenalty`, so the
 *    dynamics gate has nothing to read for it: the run turns the gate off and names those datasets
 *    in `dynamicsGateOffBy`;
 *  - a problem that declares its scored channels (`n_scored_fields`) is scored on them
 *    (`nScoredFieldsBy`).
 *  A spec without a readable seed, or whose seed defines neither, is returned unchanged. */
export function applyProblemDefinitions(spec: RunSpec, seedPath: string | undefined): RunSpec {
  // A missing or unreadable seed is reported by the seeding step inside the run, with its cleanup.
  if (!seedPath || !existsSync(seedPath)) return spec;
  let seed: SeedFile;
  try { seed = SeedFile.parse(JSON.parse(readFileSync(seedPath, "utf8"))); } catch { return spec; }
  const off = dynamicsPenaltyOffDatasets(seed, spec);
  const ids = new Set(spec.datasets.map((d) => d.id));
  const scored = Object.fromEntries(seed.datasets
    .filter((d) => ids.has(d.id) && d.nScoredFields !== undefined).map((d) => [d.id, d.nScoredFields!]));
  return {
    ...spec,
    ...(off.length ? { dynamicsGate: false, dynamicsGateOffBy: off } : {}),
    ...(Object.keys(scored).length ? { nScoredFieldsBy: scored } : {}),
  };
}

/** Best-effort stderr progress write that never throws (full disk, closed pipe). */
function writeProgress(line: string): void {
  try {
    process.stderr.write(line);
  } catch {
    /* progress logging is non-essential; keep the run going */
  }
}

/** Resolve --previous-kb (a kb.sqlite path, or the run directory that holds it) to a file. */
function resolvePreviousKbPath(ref: string): string {
  const path = resolve(ref);
  return existsSync(path) && statSync(path).isDirectory() ? join(path, "kb.sqlite") : path;
}

/** A continuation (`--previous-kb`): copy a completed run's KB to be this run's starting KB. */
export function copyPreviousKb(spec: RunSpec, dest: string, write: (line: string) => void = writeProgress): void {
  if (!spec.previousKb) throw new Error("a continuation needs --previous-kb <kb.sqlite path or run directory>");
  const src = resolvePreviousKbPath(spec.previousKb);
  if (!existsSync(src)) throw new Error(`previous KB not found: ${src}`);
  if (resolve(src) === resolve(dest)) throw new Error(`previous KB and target KB are the same file: ${dest}`);
  mkdirSync(dirname(resolve(dest)), { recursive: true });
  // Through SQLite, so records still in the source's `-wal` (a cancelled run) come along.
  copyKbFile(src, dest);
  const ids = spec.datasets.map((d) => d.id);
  const n = previousKbSimulationCount(dest, ids);
  if (n === 0) {
    throw new Error(previousKbEmptyMessage(src, ids));
  }
  write(`previous_kb: copied ${src} -> ${dest} (${n} simulations for ${ids.join(", ")})\n`);
}

/** Simulations of `datasetIds` in the KB at `path` (0 when the table is missing). */
export function previousKbSimulationCount(path: string, datasetIds: readonly string[]): number {
  return kbVersionCount(path, datasetIds);
}

/** The refusal of `--previous-kb` when the copied KB holds no simulation of the run's datasets:
 *  a continuation from it would silently be a fresh run. */
export function previousKbEmptyMessage(src: string, datasetIds: readonly string[]): string {
  return `previous_kb: ${src} holds no simulation for ${datasetIds.join(", ")} (the copy includes ` +
    "records still in its -wal file). A continuation from it would start a fresh run without an earlier " +
    "version, so the run stops here. Check --previous-kb (a kb.sqlite path or run directory), or start a " +
    "new run without --previous-kb.";
}

/** KB meta keys of a run executed in steps (`autosim init`, then `autosim iter`). The knowledge base
 *  carries everything a later step needs: the resolved spec, the execution options, the position
 *  of the next iteration, and the logs of the iterations done so far. */
export const STEP_META = {
  spec: "autosim.run.spec",
  options: "autosim.run.options",
  cursor: "autosim.run.cursor",
  iterations: "autosim.run.iterations",
  carry: "autosim.run.carry",
  environment: "autosim.run.environment",
} as const;

/** Exit code of `autosim iter` on a knowledge base whose run is already complete. Nothing is written. */
export const RUN_COMPLETE_EXIT_CODE = 3;

/** How `runCommand` executes the spec: the whole run (`autosim run`), the preparation only
 *  (`autosim init`: seed, run.json, metric battery, in-band controls, no iteration), or one
 *  iteration of a prepared run (`autosim iter`). */
export type RunStep =
  // `args`: the arguments after `autosim` as typed, which the command a stop prints repeats (absent:
  // the command is described in words).
  | { kind: "run"; args?: readonly string[] }
  | { kind: "init" }
  | { kind: "iter"; spec: RunSpec; cursor: RunCursor; logs: IterationLog[]; carry?: LoopCarry; environment?: AgentEnvironment };

/** A metric definition file of an application directory (`metrics/<kind>.json` and `<kind>.py`,
 *  docs/applications.md), with its content hash at `init`. */
export interface MetricFile { path: string; sha256: string }

/** The metric files of the given application directories, sorted by path. */
export function applicationMetricFiles(dirs: readonly string[]): MetricFile[] {
  const files: MetricFile[] = [];
  for (const dir of dirs) {
    const metrics = join(resolve(dir), "metrics");
    if (!existsSync(metrics)) continue;
    for (const name of readdirSync(metrics).sort()) {
      if (!name.endsWith(".json") && !name.endsWith(".py")) continue;
      const path = join(metrics, name);
      files.push({ path, sha256: sha256(readFileSync(path, "utf8")) });
    }
  }
  return files;
}

/** Refuse a step whose application metric files differ from those recorded at `init`: the
 *  iterations of one run are scored with one set of metric definitions. */
export function assertMetricFilesUnchanged(recorded: readonly MetricFile[] | undefined, dirs: readonly string[]): void {
  if (!recorded) return;
  const now = new Map(applicationMetricFiles(dirs).map((f) => [f.path, f.sha256] as const));
  const changed = recorded.filter((f) => now.get(f.path) !== f.sha256).map((f) => f.path);
  const added = [...now.keys()].filter((path) => !recorded.some((f) => f.path === path));
  if (changed.length || added.length) {
    throw new Error(
      "the application metric files changed since `autosim init` (" +
      [...changed.map((p) => `changed or removed: ${p}`), ...added.map((p) => `added: ${p}`)].join("; ") +
      "); a run is scored with the metric definitions it was prepared with. Prepare a new run with `autosim init`.",
    );
  }
}

/** The stored state of a run executed in steps, read from the KB meta. */
export interface StepState {
  spec: RunSpec;
  options: Omit<RunCmdOpts, "kb" | "quiet"> & { metricFiles?: MetricFile[] };
  cursor: RunCursor & { status?: string; statusDetail?: string };
  logs: IterationLog[];
  carry?: LoopCarry;
  /** The agent environment probed by `init` (absent unless `--analysis agent`). */
  environment?: AgentEnvironment;
}

export function readStepState(kb: KB): StepState {
  const spec = kb.getMeta(STEP_META.spec);
  const options = kb.getMeta(STEP_META.options);
  const cursor = kb.getMeta(STEP_META.cursor);
  if (!spec || !options || !cursor) {
    throw new Error("this knowledge base was not prepared with `autosim init` (no stored run spec)");
  }
  return {
    spec: RunSpec.parse(JSON.parse(spec)),
    options: JSON.parse(options) as StepState["options"],
    cursor: JSON.parse(cursor) as StepState["cursor"],
    logs: JSON.parse(kb.getMeta(STEP_META.iterations) ?? "[]") as IterationLog[],
    ...(kb.getMeta(STEP_META.carry) ? { carry: JSON.parse(kb.getMeta(STEP_META.carry)!) as LoopCarry } : {}),
    ...(kb.getMeta(STEP_META.environment)
      ? { environment: JSON.parse(kb.getMeta(STEP_META.environment)!) as AgentEnvironment } : {}),
  };
}

/** The execution options a later step reuses: every option except the KB path and the console
 *  switch (the resolved spec is stored beside them). */
function storedOptions(opts: RunCmdOpts): StepState["options"] {
  const { kb: _kb, quiet: _quiet, ...rest } = opts;
  return rest;
}

/** Refuse a run directory that already holds a run (`assertFreshBundleDestination`), and one whose KB
 *  file exists without `run.json`: a start that failed left it, and a run there would build on a KB
 *  it did not write. */
function assertFreshRunDirectory(kbPath: string): void {
  assertFreshBundleDestination(kbPath);
  if (existsSync(kbPath)) throw new BundleReuseError(kbPath);
}

/** Remove what a start that failed before `run.json` wrote into the run directory `dir`: the entries
 *  that were not there before it (`before`, null when the directory did not exist), and the
 *  directory itself when the start created it and nothing else is left. */
function removeFailedStart(dir: string, before: ReadonlySet<string> | null): void {
  let created: string[];
  try { created = readdirSync(dir).filter((name) => !before?.has(name)).sort(); } catch { return; }
  for (const name of created) {
    try { rmSync(join(dir, name), { recursive: true, force: true }); } catch { /* a file that stays is listed below */ }
  }
  if (!before) {
    try { if (readdirSync(dir).length === 0) rmSync(dir, { recursive: true, force: true }); } catch { /* the directory stays */ }
  }
  if (created.length) writeProgress(`[start] the run did not start; removed what the start wrote in ${dir}: ${created.join(", ")}\n`);
}

/** `autosim run`, and the steps `autosim init` and `autosim iter`. A start of `run` or `init` that
 *  fails before `run.json` is written (a refused continuation, a failed check of the application
 *  code, an unknown dataset) removes what it wrote into the run directory: the same command, once
 *  corrected, then runs there, and no later run builds on a KB that no run wrote. */
export async function runCommand(rawOpts: RunCmdOpts, step: RunStep = { kind: "run" }): Promise<void> {
  if (step.kind === "iter") return runSteps(rawOpts, step);
  const dir = dirname(resolve(rawOpts.kb));
  let before: Set<string> | null = null;
  try { before = new Set(readdirSync(dir)); } catch { before = null; }
  try {
    await runSteps(rawOpts, step);
  } catch (error) {
    if (!existsSync(join(dir, "run.json"))) removeFailedStart(dir, before);
    throw error;
  }
}

async function runSteps(rawOpts: RunCmdOpts, step: RunStep): Promise<void> {
  const opts = rawOpts;
  // The lines printed before the run's progress (and its status.json) exist, kept for `recentLines`.
  const startLines: string[] = [];
  const say = (text: string): void => {
    startLines.push(...text.split("\n").filter((line) => line.trim()));
    writeProgress(text);
  };
  // `--app` is applied first, so the evaluator and every other subprocess load the same directories.
  const appDirs = opts.app?.length ? applyAppOption(opts.app) : [];
  // The run's agent (docs/coding-agents.md): the option, the application's agent.yaml, else the coding agent
  // that launched AutoSim. Resolved after `--app`, whose directories hold agent.yaml, and before the
  // seed is generated, so a missing agent stops the run at once; `iter` keeps the agents `init`
  // resolved.
  const agents: RunAgents | undefined = step.kind === "iter" ? undefined : resolveRunAgents({
    agent: opts.agent, needAgent: opts.analysis === "agent", placeholder: opts.analysis,
  });
  if (agents && opts.analysis === "agent") for (const line of describeRunAgents(agents)) say(`${line}\n`);
  // `iter` prints the agent its iteration uses, as `run` and `init` do before the first one.
  if (step.kind === "iter" && opts.analysis === "agent") {
    say(`${describeAgentLine("calls", describeAgent(step.spec.agent, "run-spec", process.env, {}, false))}\n`);
  }
  // An application run without `--seed` seeds from its directories, as `autosim init --problem`
  // does: the seed is generated into the run directory, after the check that the run is new.
  if (appDirs.length && !opts.seed && step.kind !== "iter") {
    assertFreshRunDirectory(opts.kb);
    opts.seed = applicationSeed(appDirs, opts.kb, opts.modelLang);
  }
  const builtSpec = step.kind === "iter" ? step.spec : buildRunSpec({ ...opts, agent: agents!.main.spec });
  const withApps: RunSpec = appDirs.length ? { ...builtSpec, applications: appDirs } : builtSpec;
  // `iter` runs on the spec `init` stored, which already carries the penalty switches.
  const spec: RunSpec = step.kind === "iter" ? withApps : applyProblemDefinitions(withApps, opts.seed);
  if (spec.dynamicsGateOffBy) {
    say(`[metrics] dynamics gate off: the problem definition of ${spec.dynamicsGateOffBy.join(", ")} has no dynamics penalty (metrics file)\n`);
  }
  // This must precede copy/open/migration/truncation: a stale target is rejected without mutation.
  // `iter` continues the bundle `init` created, so it is the one caller that expects evidence there.
  if (step.kind !== "iter") assertFreshRunDirectory(opts.kb);
  // An unknown dataset id is refused before the KB and the bundle are written, so the same run
  // directory takes the corrected command. A continuation's datasets may come from the copied KB,
  // which the check after seeding covers.
  if (opts.seed && step.kind !== "iter" && !spec.previousKb) assertDatasetsInSeed(opts.seed, spec);
  // The application's own code (metric files, objective) runs once before anything is written.
  if (opts.seed && step.kind !== "iter" && opts.eval === "subprocess") await checkApplicationCode(readSeedFile(opts.seed), spec, say);
  const secretEnv = namedSecretEnv(applicationAgentConfig()?.secretEnv);
  // A continuation copies the prior run's KB into place BEFORE opening it (once, at `init` for steps).
  if (spec.previousKb && step.kind !== "iter") copyPreviousKb(spec, opts.kb, say);
  let kb: KB | undefined;
  let splitCache: ScratchLease | null = null;
  let evalScratch: ScratchLease | null = null;
  let trainLoader: ReturnType<typeof createTrainWorkspaceLoader> | null = null;
  // Read after the `finally` below, never inside the try: the exit code must be raised only once the
  // bundle is finalized and the scratch leases are given back. See INFRASTRUCTURE_FAILURE_EXIT_CODE.
  let infraFailure = false;
  let stalledSearch = false;
  let usageLimitStopped = false;
  let failedCallsStopped = false;
  // The terminal progress lines and the run directory's status.json (src/loop/progress.ts).
  let progress: RunProgress | undefined;
  let agentFailed = false;
  try {
    // The run directory holds the KB and the bundle; a new run creates it (`--app` runs create it
    // earlier, when they write the seed there).
    if (step.kind !== "iter") mkdirSync(dirname(resolve(opts.kb)), { recursive: true });
    progress = new RunProgress({
      dir: dirname(resolve(opts.kb)), runId: spec.id, command: step.kind,
      datasets: spec.datasets.map((d) => d.id), totalIterations: spec.iterations, quiet: opts.quiet,
      earlierLines: startLines,
    });
    progress.start();
    kb = new KB(opts.kb);
    const runKb = kb;
    // How the run continues after a resumable stop: the end of the error's fix and the last log line.
    // A run continues from its KB with `--previous-kb` when the KB holds a version of its datasets;
    // without one a continuation is refused, so the same command runs again in a new directory.
    const continueWith = (error?: RunError | null): string => {
      const kbPath = resolve(opts.kb);
      if (step.kind !== "run") return continuationCommand(kbPath, true);
      const hasVersions = spec.datasets.some((d) => runKb.listSimulations({ datasetId: d.id }).length > 0);
      const next = stoppedRunCommand(kbPath, hasVersions, step.args ?? null);
      // A stop after the iteration was recorded leaves out the analysis content of that iteration.
      return error?.where.step === "content"
        ? `${next}; \`autosim analyze --kb ${kbPath}\` writes the analysis content the stop left out` : next;
    };
    // Dynamics-gated selection (opt-in): configure the run-scoped selector gate BEFORE any
    // iteration, so every `kb.bestSimulation` reader (parent-choice, carrier, held-out test) agrees.
    // In-memory + run-scoped; null clears it, so a KB reused by a later ungated run is unaffected.
    kb.setSelectionGate(spec.dynamicsGate ? { tau: DYNAMICS_GATE_DEFAULT_TAU } : null);
    // Eval-split decode cache: point the data plane at a per-run cache directory so the
    // deterministic split draw is decoded ONCE and reused across every iteration's subprocess eval
    // (the ~2.4x active-matter re-decode overhead). Node-local (all of one run's evals share the
    // node) and content-addressed, so different datasets/seeds/horizons never collide. An operator
    // who exports AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE keeps their choice; AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE="" disables it.
    // The lease is released in the `finally` below: the cache is scratch for THIS run only, and tens
    // of GiB of it per run, so leaving it behind fills the node's root disk (see runScratch.ts).
    splitCache = acquireSplitCache(spec.id);
    // Same reasoning for the per-EVAL scratch (request/fit/response arrays, up to 29 GiB each): give
    // the data plane one run-owned root to create them under, so the directories a hard kill strands
    // have a single owner the job script's trap can delete. An operator who exports
    // AUTOSIM_EVAL_SCRATCH_DIR keeps their choice — that is how a job moves the bulk to a roomier
    // filesystem while the small, path-length-sensitive agent directories stay node-local.
    evalScratch = acquireEvalScratch();
    // Auditable run bundle: artifacts land next to kb.sqlite.
    const bundle = new RunBundle(opts.kb, { resume: step.kind === "iter" });
    // A continuation brings the copied dataset rows up to date with the current application files
    // (and refuses one whose data changed) before the seed adds the datasets the KB lacks.
    const previousSeed = spec.previousKb && step.kind !== "iter" ? previousRunSeed(spec.previousKb) : null;
    const continued = opts.seed && spec.previousKb && step.kind !== "iter"
      ? refreshContinuedDatasets(kb, readSeedFile(opts.seed), spec, previousSeed)
      : [];
    if (opts.seed && step.kind !== "iter") {
      const seedIds = seedForRun(kb, opts.seed, spec);
      // BEFORE the environment probe (minutes on a julia run) and before the first iteration: an
      // unknown dataset name must cost seconds, not a whole agent budget. See the function's note.
      assertDeclaredDatasetsSeeded(kb, spec, seedIds);
    }
    if (opts.eval === "subprocess" && opts.analysis === "agent" && step.kind !== "iter") assertDataAccess(kb, spec);
    // Probe + render BEFORE run.json so the run contract records the exact skill tree the agent will
    // be given, and the bundle can persist those bytes once.
    // The environment is probed once per run, as `run` does: `iter` reuses the probe of `init`, so
    // every iteration is told about the same packages (and a Julia probe is not repeated per step).
    takeProbeProvenance();
    const environment = opts.analysis !== "agent" ? undefined
      : step.kind === "iter" && step.environment ? step.environment
      : probeAgentEnvironment(spec, runDeliversStaticFields(kb, spec));
    const probes = takeProbeProvenance();
    // The scientific goal of each dataset, from its application's `goals/` (src/goal/): prepared once
    // before run.json, read back from the KB by `iter`. Empty without a goal.
    const bundleDir = dirname(resolve(opts.kb));
    // Before the goals: the check of the user's goal metrics runs in the evaluator too.
    const metricSandbox = exportMetricSandbox();
    // The metric worker answers before the first agent call: a worker that
    // cannot run leaves the problem's and the goal's metrics without values, and an objective computed
    // from them would be a sentinel. A failure stops the run before iteration 0 (exit 23). A run
    // without agent calls (stub) relies on the framework controls' check alone.
    const preflight = opts.analysis === "agent" && metricSandbox.isolation === "bwrap" && step.kind !== "iter"
      ? metricWorkerPreflight() : undefined;
    const startupFailure = preflight && !preflight.ok ? `the metric worker's start-up check failed: ${preflight.error}` : undefined;
    if (startupFailure) writeProgress(`[infra] ${startupFailure}\n`);
    const earlierDefinition = new Map(spec.datasets.map(({ id }) => {
      const goal = readGoalState((k) => kb!.getMeta(k), id);
      return [id, {
        stored: storedDefinition(kb!, id), goal: goalFingerprint(goal), goalState: goal,
        keys: definitionMetricKeys(previousSeed, goal, id),
      }];
    }));
    const evalClient = buildEval(opts.eval);
    const { states: goals, notes: goalNotes } = step.kind === "iter"
      ? { states: restoreRunGoals(kb, spec.datasets, bundleDir), notes: [] }
      : startupFailure ? { states: [], notes: [] }
      : await prepareRunGoals({ datasets: spec.datasets, kb, bundleDir, log: writeProgress });
    // The boundary a continuation draws between the earlier versions and this run's (run.json, KB).
    let continuation: ContinuationEvent | undefined;
    if (step.kind !== "iter" && !startupFailure) {
      const seed = opts.seed ? readSeedFile(opts.seed) : null;
      const events: ContinuationDatasetEvent[] = [];
      for (const { id } of spec.datasets) {
        const now = definitionFingerprint(kb, seed, spec, id);
        const r = continued.find((c) => c.datasetId === id);
        if (r) {
          // Earlier versions are scored again when the definition that scores them changed, or when
          // the earlier run did not record it.
          const before = earlierDefinition.get(id)!;
          const metricsChanged = before.stored ? before.stored.metrics !== now.metrics
            : JSON.stringify(metricDefinitionsOf(previousSeed, id)) !== JSON.stringify(metricDefinitionsOf(seed, id));
          const scoring = [...(before.goal !== now.goal ? ["goal"] : []), ...(metricsChanged ? ["metrics"] : [])];
          const current = new Set(definitionMetricKeys(seed, readGoalState((k) => kb!.getMeta(k), id), id));
          const stale = before.keys.filter((k) => !current.has(k));
          const rescore = !before.stored || scoring.length
            ? await rescoreEarlierVersions(kb, evalClient, spec, id, stale) : null;
          writeProgress(`${continuedDatasetLine(r, scoring, rescore)}\n`);
          events.push(continuationDatasetEvent(kb, r, {
            scoring, rescore, previousSeed, seed, previousGoal: before.goalState, goal: readGoalState((k) => kb!.getMeta(k), id),
          }));
        }
        kb.setMeta(definitionMetaKey(id), JSON.stringify(now));
      }
      if (events.length) continuation = recordContinuation(kb, spec, events);
    }
    if (step.kind === "iter") {
      // run.json is the immutable run contract written once by `init`.
      bundle.adoptSpec(spec);
    } else {
      bundle.writeRunJson(spec, kb, {
        seedPath: opts.seed,
        seedSha: opts.seed ? sha256(readFileSync(opts.seed, "utf8")) : undefined,
        skill: environment?.skill,
        julia: environment?.juliaLibs,
        ...(probes.length ? { probes } : {}),
        ...(goals.length ? { goals: goalRunRecords(goals, bundleDir) } : {}),
        ...(goalNotes.length ? { goalNotes } : {}),
        metricSandbox,
        ...(agents ? { agentResolution: agents } : {}),
        defaultMetrics: runDefaultMetrics(opts.seed ? readSeedFile(opts.seed) : null, spec),
        ...(continuation ? { continuation } : {}),
      });
    }
    const viewsHook = viewHooks({
      kb, runDir: bundleDir, rolloutDir: resolve(bundle.rolloutDir()), datasetIds: spec.datasets.map((d) => d.id),
      evaluator: opts.eval, write: opts.quiet ? () => {} : writeProgress,
    });
    const contentHooks = analysisContentHooks({
      kb, kbPath: opts.kb, spec, analysis: opts.analysis, secretEnv,
      write: opts.quiet ? () => {} : writeProgress,
    });
    if (opts.eval === "subprocess" && opts.analysis === "agent") {
      trainLoader = createTrainWorkspaceLoader({
        kbPath: opts.kb,
        appDir: appDirs.length ? appDirs : opts.app,
        horizon: spec.windowHorizon,
      });
    }
    const result = await runDiscovery(
      {
        kb,
        evalClient,
        method: buildMethod(opts.analysis, opts.kb, spec, {
          secretEnv,
          environment,
          loadTrainWorkspace: trainLoader?.load,
        }),
        ...buildIterationCalls(opts.analysis, opts.kb, {
          secretEnv,
          loadTrainWorkspace: trainLoader?.load,
          ...(spec.metricsFeedback === "minimal" ? { minimalMetrics: true } : {}),
        }),
      },
      spec,
      {
        onTrace: (e) => bundle.appendTrace(e),
        ...(contentHooks ? {
          afterIteration: contentHooks.afterIteration,
          writeupMapping: contentHooks.writeupMapping,
        } : {}),
        // After the analysis content: the application's views of each admitted version (docs/views.md).
        ...(viewsHook ? {
          afterIteration: async (log: IterationLog, at: { iteration: number; of: number }) => {
            await contentHooks?.afterIteration(log, at);
            await viewsHook.afterIteration(log);
          },
        } : {}),
        // A terminal early stop records the bar it fired on and the criterion it applied, in the
        // bundle and in the job log. Never only implied by the schema default.
        onSolved: (datasetId, verdict, at) => bundle.recordSolved(datasetId, verdict, at),
        // Stage every admitted rollout into the bundle for replay-rendering. Absolute: the
        // evaluator subprocess writes the staged rollout from its own working directory, so a
        // relative `--kb` path would point it elsewhere.
        rolloutDir: resolve(bundle.rolloutDir()),
        ...(startupFailure ? { startupFailure } : {}),
        // `init` prepares the first dataset and runs no iteration; `iter` runs one from the cursor.
        ...(step.kind === "init" ? { maxIterations: 0 } : {}),
        ...(step.kind === "iter" ? { cursor: step.cursor, maxIterations: 1, ...(step.carry ? { carry: step.carry } : {}) } : {}),
        // The end of the fix of a resumable stop.
        continueWith,
        // A line when each step starts and ends (with its time, its tokens and the cause of a
        // failure), a heartbeat while it runs, and the outcome, time and tokens of each iteration.
        // Progress lines count iterations from 1 within each dataset ("[2/3]"), as summary.md does.
        onPhase: (at, e) => progress!.phase(at, e),
        onIteration: (l, at) => progress!.iteration(l, at),
      },
    );
    // A run that stops early leaves no agent process calling a provider.
    if (result.status === FAILED_AGENT_CALLS_STATUS || result.status === PROVIDER_USAGE_LIMIT_STATUS
      || result.status === AGENT_FAILURE_STATUS) {
      const ended = endLiveAgentGroups();
      if (ended > 0) writeProgress(`[stop] ended ${ended} agent process group(s) still running\n`);
    }
    failedCallsStopped = result.status === FAILED_AGENT_CALLS_STATUS;
    agentFailed = result.status === AGENT_FAILURE_STATUS;
    usageLimitStopped = result.status === PROVIDER_USAGE_LIMIT_STATUS;
    if (usageLimitStopped) {
      // The generation call's usage line (the auxiliary calls wrote theirs).
      const stop = result.stopped?.reason === "provider usage limit" ? result.stopped : undefined;
      if (stop?.callKind === "generation" && stop.usage) {
        appendCallUsage(bundleDir, stop.usage, { datasetId: stop.datasetId });
      }
    }
    // The command that continues a resumable stop, on the last log line and as the fix in status.json.
    const resume = failedCallsStopped || agentFailed || usageLimitStopped ? continueWith(result.error) : null;
    if (resume) writeProgress(`[${failedCallsStopped ? "calls" : agentFailed ? "agent" : "limit"}] ${resume}\n`);
    if (step.kind === "run") {
      // The run's result for a person: per dataset the reported version, its program and write-up,
      // and why its iterations ended. Scripts read metrics.json.
      const heads = bundle.finalize(result, kb);
      process.stdout.write(headText(bundleDir, result, heads));
    } else {
      // A run executed in steps keeps its state in the KB: the resolved spec and options (written
      // by `init`), the cursor and the logs of every iteration so far (rewritten by each step).
      const logs = step.kind === "iter" ? [...step.logs, ...result.iterations] : [];
      const cursor = { ...result.cursor!, status: result.status, ...(result.statusDetail ? { statusDetail: result.statusDetail } : {}) };
      if (step.kind === "init") {
        if (environment) kb.setMeta(STEP_META.environment, JSON.stringify(environment));
        kb.setMeta(STEP_META.spec, JSON.stringify(spec));
        kb.setMeta(STEP_META.options, JSON.stringify({
          // The application directories as resolved (absolute), so `iter` and `evaluate --kb` find
          // them from any working directory.
          ...storedOptions(opts), ...(appDirs.length ? { app: appDirs } : {}),
          metricFiles: applicationMetricFiles(spec.applications ?? []),
        }));
      }
      kb.setMeta(STEP_META.iterations, JSON.stringify(logs));
      if (result.carry) kb.setMeta(STEP_META.carry, JSON.stringify(result.carry));
      kb.setMeta(STEP_META.cursor, JSON.stringify(cursor));
      if (step.kind === "iter") {
        // metrics.json and summary.md describe every iteration of the run, as after `autosim run`.
        const summary = summarizeIterations(result.runId, logs, result.status, result.statusDetail, result.cursor);
        if (result.stopped) summary.stopped = result.stopped;
        if (result.error) summary.error = result.error;
        const heads = bundle.finalize(summary, kb);
        // The last iteration of the run ends it: the result for a person on stderr, the step record
        // on stdout.
        if (cursor.done) writeProgress(headText(bundleDir, summary, heads));
      }
      process.stdout.write(JSON.stringify({
        kb: resolve(opts.kb), runId: result.runId, step: step.kind,
        iterations: result.iterations, cursor,
      }, null, 2) + "\n");
    }
    infraFailure = result.status === INFRASTRUCTURE_FAILURE_STATUS;
    stalledSearch = result.status === STALLED_SEARCH_STATUS;
    // The continuation command is the fix of a resumable stop.
    progress.finish(result, result.error ?? null, resume);
  } catch (error) {
    progress?.fail(error);
    throw error;
  } finally {
    progress?.close();
    kb?.close();
    // Every exit path of a run — clean finish, thrown error, or a failure deep in the loop — gives
    // the node-local scratch back. (Signals are handled inside the leases; a SIGKILL leaves the
    // directory behind.)
    splitCache?.release();
    evalScratch?.release();
    trainLoader?.cleanup();
  }
  // An environment abort leaves the process with a DISTINCT non-zero code, so a job scheduler
  // records a failure ("the measurement was prevented"); exit 0 would read as success. It is an exit
  // code set at the end: the artifacts above are already written, the leases already released, and
  // the scheduler carries the fact without extra work. Every other outcome — solved, plateaued, budget spent — still exits 0.
  // A provider usage limit stopped the run: its own code (75), resumable (`usageLimit.ts`).
  if (usageLimitStopped) process.exitCode = USAGE_LIMIT_EXIT_CODE;
  // Iterations in a row ended with failed agent calls (the failed-call stop).
  else if (failedCallsStopped) process.exitCode = FAILED_AGENT_CALLS_EXIT_CODE;
  // The agent could not run (authentication, a missing or crashing agent CLI); resumable.
  else if (agentFailed) process.exitCode = AGENT_FAILURE_EXIT_CODE;
  else if (infraFailure) process.exitCode = INFRASTRUCTURE_FAILURE_EXIT_CODE;
  // Same contract for a stalled search, with its own code: the two conditions are different facts
  // (a broken eval environment vs deterministic candidate delivery failure), and the exit code is
  // the only place a job scheduler can tell them apart without opening the bundle.
  else if (stalledSearch) process.exitCode = STALLED_SEARCH_EXIT_CODE;
}

/** `autosim init`: prepare a run executed in steps. Takes every option of `autosim run`. */
export async function initCommand(opts: RunCmdOpts): Promise<void> {
  await runCommand(opts, { kind: "init" });
}

/** `autosim iter --kb <path>`: run the next iteration of a run prepared with `autosim init`, with the
 *  spec and options stored in the KB. On a complete run it writes nothing and exits with
 *  RUN_COMPLETE_EXIT_CODE. */
export async function iterCommand(opts: { kb: string; quiet?: boolean }): Promise<void> {
  const kbPath = existsSync(opts.kb) && statSync(opts.kb).isDirectory() ? join(opts.kb, "kb.sqlite") : opts.kb;
  if (!existsSync(kbPath)) throw new Error(`no knowledge base at ${kbPath}; prepare one with \`autosim init\``);
  const probe = new KB(kbPath);
  let state: StepState;
  try { state = readStepState(probe); } finally { probe.close(); }
  if (state.cursor.done) {
    process.stdout.write(JSON.stringify({
      kb: resolve(kbPath), runId: state.spec.id, step: "iter", iterations: [], cursor: state.cursor,
    }, null, 2) + "\n");
    process.exitCode = RUN_COMPLETE_EXIT_CODE;
    return;
  }
  assertMetricFilesUnchanged(state.options.metricFiles, state.spec.applications ?? []);
  const { metricFiles: _metricFiles, ...options } = state.options;
  // The application directories from the spec's resolved (absolute) record, so `iter` runs from any
  // working directory.
  const app = state.spec.applications?.length ? state.spec.applications : options.app;
  await runCommand(
    { ...options, ...(app ? { app } : {}), kb: kbPath, quiet: opts.quiet } as RunCmdOpts,
    {
      kind: "iter", spec: state.spec, cursor: state.cursor, logs: state.logs,
      ...(state.carry ? { carry: state.carry } : {}), ...(state.environment ? { environment: state.environment } : {}),
    },
  );
}
