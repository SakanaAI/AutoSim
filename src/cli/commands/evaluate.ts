// `autosim evaluate`: score ONE given program on a problem with the run's evaluator, read-only.
//
// The naive evaluation of a problem before a search starts: a person (or a setup tool) writes a
// first `rollout` and wants its metrics on the validation split, scored by the trusted evaluator
// exactly as a candidate of the search would be. Nothing is written to any knowledge base: with
// `--kb` the problem is read from a COPY of an initialized KB (or of a run's KB, whose spec is then
// read from the bundle's `run.json`), and without it the problem is seeded into a temporary KB that
// is deleted afterwards. The request carries the run's objective, so `objectiveScore` is the one a
// candidate of that run would receive.

import { existsSync, mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import { copyKbFile } from "../../kb/readOnly.js";
import { tmpdir } from "node:os";
import { dirname, extname, join, resolve } from "node:path";

import { KB } from "../../kb/store.js";
import { exportProblemRoot } from "../../goal/goal.js";
import { exportMetricSandbox } from "../../goal/metricSandbox.js";
import { generateSeed } from "./problem.js";
import { acquireEvalScratch } from "../../eval/runScratch.js";
import { applyAppOption } from "../../config/application.js";
import { definesFit, evalObjective, reEvalSplits } from "../../loop/discovery.js";
import { evaluatePredictRefits } from "../../loop/predictProtocol.js";
import { predictProtocol } from "../../protocol/problemProtocol.js";
import { selectionHorizonFor } from "../../selection/windowSchedule.js";
import { deliversStaticFields } from "../../loop/staticFields.js";
import { RunSpec } from "../../protocol/runspec.js";
import { withProblemProtocol } from "../../eval/protocolClient.js";
import {
  applyProblemDefinitions, assertDeclaredDatasetsSeeded, buildEval, buildRunSpec, readStepState, seedForRun,
  type EvalKind, type InlineSpec,
} from "./run.js";

/** Exit code of `autosim evaluate` when the program did not produce a scored evaluation. */
export const EVALUATION_FAILED_EXIT_CODE = 4;

export interface EvaluateOpts extends InlineSpec {
  program: string;
  /** An initialized KB to read the problem from (never written). */
  kb?: string;
  seed?: string;
  app?: string[];
  /** Dataset of the spec to evaluate on (default: the first). */
  dataset?: string;
  eval: EvalKind;
  /** `--refit`: also run the refits of a `predict` problem with refit splits (fit once per declared
   *  training subset, scored on its held-out splits) and print them under `refit`. */
  refit?: boolean;
}

/** The run spec of a KB: the step state of `autosim init`, else `run.json` beside the KB (a run's
 *  KB stores no step state). */
function problemSpec(kb: KB, kbPath: string): RunSpec {
  try {
    return readStepState(kb).spec;
  } catch (error) {
    const runJson = join(dirname(resolve(kbPath)), "run.json");
    if (!existsSync(runJson)) throw error;
    const spec = (JSON.parse(readFileSync(runJson, "utf8")) as { spec?: unknown }).spec;
    if (!spec) throw new Error(`${runJson} has no spec`);
    return RunSpec.parse(spec);
  }
}

function languageOf(program: string): "python" | "julia" {
  const ext = extname(program).toLowerCase();
  if (ext === ".jl") return "julia";
  if (ext === ".py") return "python";
  throw new Error(`--program must be a .py or .jl file, got ${program}`);
}

/** Open the problem: a copy of `--kb`, or a temporary KB seeded from the options. */
function openProblem(opts: EvaluateOpts, scratch: string): { kb: KB; spec: RunSpec } {
  if (opts.kb) {
    const kbPath = existsSync(opts.kb) && statSync(opts.kb).isDirectory() ? join(opts.kb, "kb.sqlite") : opts.kb;
    if (!existsSync(kbPath)) throw new Error(`no knowledge base at ${kbPath}`);
    const copy = join(scratch, "kb.sqlite");
    // Through SQLite: one consistent snapshot, including records still in the source's `-wal`.
    copyKbFile(kbPath, copy);
    const kb = new KB(copy);
    const state = { spec: problemSpec(kb, kbPath) };
    // The application directories of the run: the spec's resolved (absolute) record, else the
    // stored options of `init`.
    const apps = state.spec.applications?.length ? state.spec.applications
      : (() => { try { return readStepState(kb).options.app ?? []; } catch { return []; } })();
    if (apps.length) applyAppOption(apps);
    // A run with a goal: the evaluator reports the goal metrics of its problem directory.
    exportProblemRoot(dirname(resolve(kbPath)));
    exportMetricSandbox();
    addPlaceholders(kb, state.spec);
    return { kb, spec: state.spec };
  }
  const appDirs = opts.app?.length ? applyAppOption(opts.app) : [];
  const built = buildRunSpec(opts);
  const withApps: RunSpec = appDirs.length ? { ...built, applications: appDirs } : built;
  exportMetricSandbox();
  const kb = new KB(join(scratch, "kb.sqlite"));
  // An application problem scored by the real evaluator needs the access code of its seed. Without
  // `--seed`, the seed of the loaded directories is generated here (as the run launcher does), so the
  // dataset is never the placeholder that defines no `load_samples()`.
  let seed = opts.seed;
  if (!seed && appDirs.length && opts.eval === "subprocess") {
    seed = join(scratch, "seed.json");
    generateSeed(appDirs.join(":"), seed, withApps.modelLang);
  }
  // The scored channels (and the dynamics switch) of the problem definitions, as for a run.
  const spec = applyProblemDefinitions(withApps, seed);
  if (seed) {
    const ids = seedForRun(kb, seed, spec);
    assertDeclaredDatasetsSeeded(kb, spec, ids);
  }
  addPlaceholders(kb, spec);
  return { kb, spec };
}

/** A declared dataset that no seed defined gets the placeholder a run gives it when it reaches the
 *  dataset (see runDiscovery); enough for the stub evaluator. Only ever on the copy or the
 *  temporary KB. */
function addPlaceholders(kb: KB, spec: RunSpec): void {
  for (const { id } of spec.datasets) {
    if (!kb.getDataset(id)) kb.addDataset({ id, accessCode: `# access code for ${id} (warm-start KB placeholder)`, description: null });
  }
}

/** The evaluation as printed: the keys without a value (for example the test and OOD readings of a
 *  validation-only evaluation, or domain facets a dataset does not define) are left out. */
function withoutNulls(ev: object): Record<string, unknown> {
  return Object.fromEntries(Object.entries(ev).filter(([, v]) => v !== null && v !== undefined));
}

export async function evaluateCommand(opts: EvaluateOpts): Promise<void> {
  const runCode = readFileSync(opts.program, "utf8");
  const scratch = mkdtempSync(join(tmpdir(), "autosim-evaluate-"));
  const evalScratch = acquireEvalScratch();
  let kb: KB | undefined;
  try {
    const problem = openProblem(opts, scratch);
    kb = problem.kb;
    const { spec } = problem;
    const datasetId = opts.dataset ?? spec.datasets[0]?.id;
    const dataset = datasetId ? kb.getDataset(datasetId) : null;
    if (!dataset) throw new Error(`dataset ${datasetId ?? "(none)"} is not part of this problem`);
    const language = languageOf(opts.program);
    const fit = definesFit(runCode);
    const rolloutHorizon = selectionHorizonFor(spec.windowHorizon, dataset.maxHorizon ?? null);
    const base = { program: resolve(opts.program), datasetId: dataset.id, language, fit };
    try {
      // The dataset's protocol rides on the request, as in a run (`eval/protocolClient.ts`), so a
      // `predict` problem reaches the predict evaluator.
      const client = withProblemProtocol(buildEval(opts.eval), kb);
      const ev = await client.evaluate({
        simulationId: "__evaluate__",
        datasetId: dataset.id,
        runCode,
        language,
        usedCapabilities: [],
        accessCode: dataset.accessCode,
        comparisonCode: kb.getMeta("comparisonCode") ?? "",
        fieldNames: dataset.fieldNames,
        staticFieldNames: dataset.staticFieldNames,
        exposeStaticFields: deliversStaticFields(dataset),
        // `fit()` runs only when `train` is among the requested splits (the evaluator stages the
        // train records only then), as for a re-evaluation in the loop.
        splits: reEvalSplits(runCode),
        fit,
        feedback: false,
        // The run's objective (an application objective reads the dataset's metric hook).
        objective: evalObjective(),
        nScoredFields: spec.nScoredFieldsBy?.[dataset.id],
        ...(rolloutHorizon !== undefined ? { rolloutHorizon } : {}),
      });
      const scored = ev.ran && typeof ev.valRmse === "number" && Number.isFinite(ev.valRmse);
      // `--refit`: the refits of the loop's refit step (`loop/predictProtocol.ts`), for this program.
      let refit: unknown;
      if (opts.refit) {
        const predict = predictProtocol(dataset.protocol);
        refit = !predict?.refitSplits?.length ? { error: "the problem declares no refit splits" }
          : !fit ? { error: "the program defines no fit(train), so there is nothing to refit" }
          : await evaluatePredictRefits(client, dataset, {
            simulationId: "__evaluate__", runCode, language, usedCapabilities: [],
            comparisonCode: kb.getMeta("comparisonCode") ?? "", fit, objective: evalObjective(),
          }) ?? { error: "the refit request returned nothing" };
      }
      process.stdout.write(JSON.stringify({ ...base, scored, evaluation: withoutNulls(ev), ...(opts.refit ? { refit } : {}) }, null, 2) + "\n");
      if (!scored) process.exitCode = EVALUATION_FAILED_EXIT_CODE;
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      process.stdout.write(JSON.stringify({ ...base, scored: false, error: message }, null, 2) + "\n");
      process.exitCode = EVALUATION_FAILED_EXIT_CODE;
    }
  } finally {
    kb?.close();
    evalScratch?.release();
    rmSync(scratch, { recursive: true, force: true });
  }
}
