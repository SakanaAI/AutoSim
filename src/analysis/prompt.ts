// Pure prompt construction for the headless agent (the rendered
// prompt is a deterministic function of KB state, not of whatever the agent
// wrote to disk). Unit-testable with no subprocess.
//
// This file is the ASSEMBLER: it decides which sections a prompt gets and in what order. The text
// itself lives in two places, and new text belongs in one of them:
//   - `promptCommon.ts` — blocks every language shares (contract, steers, calibration, budget).
//   - `languages/{python,julia}.ts` — everything that differs by simulation language.
// Problem-specific instruction belongs in neither: the KB's dataset description and notes are
// how a dataset states its own geometry, channels and traps, and they reach every run already.

import type { AnalysisContext } from "./method.js";
import { horizonProfileLines } from "./horizonProfile.js";
import { inertIncrementLines } from "../loop/inertIncrement.js";
import { CAPABILITY_SHELF_LIMIT } from "../protocol/capabilityProtocol.js";
import { languageProfile } from "./languages/profile.js";
import {
  SOLUTION_FILE,
  calibrationBlock,
  contractAxes,
  contractRankNote,
  depthLines,
  metricBestsLines,
  perChannelLines,
  profileSpatialRank,
  referenceControlLines,
} from "./promptCommon.js";
import type { BuiltAgentPrompt, PromptOptions } from "./promptCommon.js";
import { forecastSkillLines } from "./forecastSkill.js";
import {
  predictCalibrationTools, predictContractLines, predictHeaderLines, predictLibraryLines, refitTableLines,
} from "./predictContract.js";
import { goalMetricLines, goalSectionLines } from "../goal/prompt.js";
import { compareVersionIds } from "../util/versionIds.js";

// The public surface callers outside this module already depend on.
export { SOLUTION_FILE };
export type { BuiltAgentPrompt, PromptOptions };

export function buildAgentPromptDetailed(ctx: AnalysisContext, opts: PromptOptions = {}): BuiltAgentPrompt {
  const lines: string[] = [];
  let providerPrefixLineCount = 0;
  const language = languageProfile(ctx.language);
  const predict = ctx.predict ?? null;
  const entryName = predict?.entry ?? "rollout";
  const fitOn = true;
  const hasStaticContext = ctx.staticFieldsEnabled === true && (ctx.staticFieldNames?.length ?? 0) > 0;
  const spatialRank = profileSpatialRank(opts.observationProfile);
  const axes = contractAxes(spatialRank);
  // The run-stable contract/environment/tool text lives in the workdir's `autosim/` tree instead of
  // in these bytes, and each moved section leaves a pointer.
  const rolloutArgs = hasStaticContext
    ? "initial_window, scalars, dt, n_steps, static_fields"
    : "initial_window, scalars, dt, n_steps";
  const fenceTag = language.fenceTag;
  const langParams = { ctx, opts, rolloutArgs };
  lines.push(`# Task: build a simulation for the dataset "${ctx.datasetId}"`);
  lines.push("");
  // The language notes go FIRST so they override the shared, Python-shaped sections below.
  for (const l of (predict ? predictHeaderLines(predict, ctx.language, opts.juliaLibs) : language.headerLines(langParams))) lines.push(l);
  // Conservative provider-cache boundary. Everything below can vary between iterations directly
  // (vision, parent/tree/history) or indirectly through stepMode gates embedded in otherwise stable
  // contract/tool sections. Keeping those bytes out prevents a misleading prefix hash across
  // v0→build and no-image→vision transitions.
  providerPrefixLineCount = lines.length;
  if (opts.observationImage) {
    // A dataset without spatial axes gets the time-series card (line plots, `visual.layout`).
    const timeSeriesCard =
      (opts.observationProfile?.measurements.visual as { layout?: unknown } | undefined)?.layout === "time series";
    lines.push("## STEP 1 — inspect the train-only visual dataset observation (REQUIRED)");
    lines.push(
      `Open \`${opts.observationImage}\` with your image-viewing tool (for example \`view_image\` or ` +
        "an image-capable Read tool) NOW, before writing code." + (timeSeriesCard
        ? " It plots informative measured fields of one training sample over all its stored frames (input " +
          "window, then horizon, split by a dashed line) with the one-frame change x[t+1] - x[t] beside each. " +
          "Each row has its own y scale. State one concrete visual observation about the time evolution " +
          "(period, trend, damping, noise), then make the simulator account for it."
        : " It shows informative measured fields at " +
          "several permitted training frames plus a last-minus-first difference panel. Each row uses its " +
          "own robust color scale, so compare spatial pattern and motion within a row, not colors across rows. " +
          "State one concrete visual observation about spatial structure or evolution, then make the simulator " +
          "account for it. Do not infer amplitude relationships from unmatched row color scales."),
    );
    if (opts.observationVideo) {
      lines.push(
        `Also watch \`${opts.observationVideo}\` using your video tool (for example \`video_understanding\` via ` +
        "`get_metadata` and `video_view` at the source fps and resolution>=768) to observe how the original training " +
        "data evolves continuously over time.",
      );
    }
    lines.push("");
  }
  if (opts.candidateResidualImage) {
    const splitLabel = opts.candidateResidualSplit === "train"
      ? "exact retained training-split rollout"
      : "exact retained selection rollout";
    lines.push(`## STEP ${opts.observationImage ? "2" : "1"} — inspect the exact candidate residual (REQUIRED)`);
    lines.push(
      `Open \`${opts.candidateResidualImage}\` with your image-viewing tool NOW, before proposing code.` +
        ` It replays the evaluator's ${splitLabel} for the most recently admitted candidate; ` +
        "candidate code was not rerun or refitted. For each displayed physics field it compares truth, simulation, " +
        "and residual at early and terminal steps" +
        (opts.minimalMetrics ? "." : ", followed by per-field relative residual curves.") +
        " State one concrete observation about which field, region, and time fails. RMSE is not a selection instruction; choose a measured " +
        "physical failure to address.",
    );
    if (opts.candidateRolloutVideo) {
      lines.push(
        `Also watch \`${opts.candidateRolloutVideo}\` using your video tool (for example \`video_understanding\` at ` +
        "the source fps and resolution>=768) to inspect the previous simulation side by side with the original data across every rollout step.",
      );
    }
    lines.push("");
  } else if (opts.candidateRolloutVideo) {
    lines.push(`## STEP ${opts.observationImage ? "2" : "1"} — watch the candidate comparison video (REQUIRED)`);
    lines.push(
      `Watch \`${opts.candidateRolloutVideo}\` with your video tool NOW, before proposing code (for example ` +
      "`video_understanding` via `get_metadata` and `video_view` at the source fps and resolution>=768). " +
      "It shows the original data beside the last admitted simulation and |error| over time. State one concrete " +
      "physical discrepancy you observed in the video and target it in this iteration.",
    );
    lines.push("");
  }
  if (ctx.description) {
    lines.push("## Dataset description");
    lines.push(ctx.description);
    lines.push("");
  } else {
    lines.push("## Dataset description");
    lines.push("(withheld — infer dynamics from the data shape and prior simulations)");
    lines.push("");
  }
  lines.push(...goalSectionLines(ctx.goal, "modification"));

  if (opts.trainWorkspace) {
    const ws = opts.trainWorkspace;
    lines.push("## Training data workspace (inspect, analyze, and test locally)");
    if (ws.protocol === "predict" || predict) {
      const inShapeStr = ws.inputShapes && Object.keys(ws.inputShapes).length
        ? Object.entries(ws.inputShapes).map(([k, s]) => `${k}=[${s.join("x")}]`).join(", ")
        : (ws.inputNames?.join(", ") ?? "inputs");
      const outShapeStr = ws.outputShapes && Object.keys(ws.outputShapes).length
        ? Object.entries(ws.outputShapes).map(([k, s]) => `${k}=[${s.join("x")}]`).join(", ")
        : (ws.outputNames?.join(", ") ?? "outputs");
      lines.push(
        `Read-only training data for \`${ws.datasetId}\` is mounted in your working directory at \`./train_data/\` ` +
        `(${ws.nSamples} examples, inputs: ${inShapeStr}; outputs: ${outShapeStr}). Only the training split is here; validation and test data are ` +
        "strictly held out and scored externally (you receive validation metrics as generalization feedback).",
      );
      lines.push("- `./train_data/metadata.json` — example count, entry function, input/output shapes, and per-array min/max/mean/std.");
      lines.push("- `./train_data/train_samples.npz` and `./train_data/load_train.py` — `load_train_samples()` returns the exact `{\"inputs\": ..., \"targets\": ...}` dictionary passed to `fit(train)`.");
      lines.push("- `./train_data/eval_train.py` — evaluate any candidate script locally before submitting: `python3 ./train_data/eval_train.py simulation.py --samples 16`.");
      lines.push(
        "Use `./train_data/` actively: inspect input-target relationships, check scaling or regimes, calibrate constants, " +
        "and run `eval_train.py` on your candidate to catch shape bugs or NaNs before writing your solution.",
      );
    } else {
      const fields = ws.fieldNames.length ? ws.fieldNames.join(", ") : "unspecified";
      const statics = ws.staticFieldNames.length ? `; static_fields=[${ws.staticFieldNames.join(", ")}]` : "";
      const scalars = ws.scalarNames.length ? `; scalars=[${ws.scalarNames.join(", ")}]` : "";
      lines.push(
        `Read-only training data for \`${ws.datasetId}\` is mounted in your working directory at \`./train_data/\` ` +
        `(${ws.nSamples} samples, input shape [${ws.inputShape.join("x")}], output shape [${ws.outputShape.join("x")}], ` +
        `fields=[${fields}]${statics}${scalars}). Only the training split is here; validation and test data are ` +
        "strictly held out and scored externally (you receive validation metrics as generalization feedback).",
      );
      lines.push("- `./train_data/metadata.json` — split shapes, channel names, `dt`, and per-channel min/max/mean/std.");
      lines.push("- `./train_data/train_samples.npz` and `./train_data/load_train.py` — `load_train_samples()` returns the exact `{data_in, data_out, scalars, dt}` list.");
      lines.push("- `./train_data/eval_train.py` — evaluate any candidate script locally before submitting: `python3 ./train_data/eval_train.py simulation.py --samples 4` (or use the `Data-plane interpreter` from `autosim/references/environment.md`).");
      lines.push(
        "Use `./train_data/` actively: inspect spatial/temporal scales, check finite differences or conservation, calibrate constants, " +
        "and run `eval_train.py` on your candidate to catch shape bugs, NaNs, or blow-ups before writing `candidate.json`.",
      );
    }
    lines.push("");
  }

  // The dataset's interface contract (for example the order and meaning of the staged spatial axes),
  // stated verbatim: it describes the data layout every program must respect.
  if (ctx.promptContract) {
    lines.push(ctx.promptContract);
    lines.push("");
  }

  // Per-dataset rubric: the component checklist + known cheat-signatures for this
  // problem. Task framing (like the description) — it tells the agent what a faithful simulator
  // must CONTAIN and which degenerate shortcuts NOT to take.
  if (ctx.rubric && (ctx.rubric.components.length > 0 || ctx.rubric.cheatSignatures.length > 0)) {
    lines.push("## What a faithful simulator of this data must contain (rubric)");
    if (ctx.rubric.components.length > 0) {
      lines.push("Required components — build toward ALL of these (a stepping stone may start with a subset):");
      for (const c of ctx.rubric.components) lines.push(`- ${c}`);
    }
    if (ctx.rubric.cheatSignatures.length > 0) {
      lines.push("");
      lines.push("Known CHEATS — a low error from any of these is NOT progress; do not take them:");
      for (const s of ctx.rubric.cheatSignatures) lines.push(`- ${s}`);
    }
    if (ctx.rubric.notes) {
      lines.push("");
      lines.push(ctx.rubric.notes);
    }
    lines.push("");
  }

  // Reference implementations (the dataset's reference sources): existing source —
  // often a data GENERATOR, not a forward rollout — that the agent ADAPTS into the contract.
  // The section says WHICH PARTS to carry across, because "adapt" on its own named no action.
  if (ctx.references && ctx.references.length > 0) {
    lines.push("## Reference implementation(s) — ADAPT into the `rollout` below");
    lines.push("Existing source for this problem (often a data GENERATOR, not a forward rollout).");
    lines.push("Adapt it into the rollout contract; do NOT assume it runs as-is.");
    lines.push("");
    lines.push("ADAPTING means carrying its PHYSICS across, not its file structure:");
    lines.push("- take its **scheme** — which operators it applies, in what order, with what splitting;");
    lines.push("- take its **boundary** handling and its treatment of any immersed body or obstacle;");
    lines.push("- take its stability constraints (timestep restriction, projection / divergence cleanup).");
    lines.push("Reimplementing the reference's equations from memory, or writing a generic solver that");
    lines.push("ignores it, discards the one thing this run gives you that a cold run does not have.");
    lines.push("If you depart from the reference, say so in your `fit` findings and say why.");
    ctx.references.forEach((r, i) => {
      lines.push(`### reference ${i + 1}${r.source ? ` (source: ${r.source})` : ""}`);
      if (r.notes) lines.push(r.notes);
      // The RUN's own fence tag. A Julia reference (the seed delivers WaterLily.jl to a julia run)
      // labelled ```python is an inducement to emit the wrong tag — see the parent-simulation block.
      lines.push("```" + fenceTag);
      lines.push(r.code);
      lines.push("```");
      lines.push("");
    });
  }

  // The reference tree is in the agent's cwd. The pointer block is placed BEFORE
  // the contract so routing is seen early, and it states explicitly that the files are optional — an
  // agent that over-explores is the failure the emission directives exist to fix, and a skill that
  // read as a prerequisite checklist would attack that fix directly. Everything needed to emit a
  // scoreable candidate (signature, return shape, output file, language) stays in these bytes.
  if (!predict) {
    lines.push("## Reference files in your working directory (optional reading)");
    lines.push(
      "`AGENTS.md` (already in your context) plus `autosim/SKILL.md` and `autosim/references/` hold " +
      "the run-stable detail: `contract.md` (full signature, time semantics" +
      ", the `fit` hook, the wall cap), `environment.md` (which libraries and " +
      "packages actually load HERE, positively and negatively" +
      ")" +
      (opts.kbTools ? ", `kb.md` (the exact `autosim` commands this run permits)" : "") +
      ", `evaluation.md` (splits, what counts as evaluated, the admission gate)" +
      (opts.observationTools ? ", `observation.md` (the workbench tools and the `proposal.json` field contract)" : "") +
      ", `capabilities.md` (the inline/configure/fork/author operations)" +
      ". Open one when you have a specific question — they are REFERENCE, NOT PREREQUISITES, and you " +
      "can emit a complete candidate from this prompt alone. Before you emit, re-read " +
      "`autosim/references/contract.md` and check your signature and return shape against it.",
    );
    lines.push("");
  }

  if (predict) {
    for (const l of predictContractLines(predict, ctx.language, fitOn)) lines.push(l);
    lines.push("");
    for (const l of predictLibraryLines(ctx.language)) lines.push(l);
    lines.push("");
    for (const l of language.inventoryLines(langParams)) lines.push(l);
    lines.push("");
    lines.push(predictCalibrationTools(ctx.language, fitOn));
    lines.push("");
  } else {
    lines.push("## rollout contract");
    // Shrinks to what an emission needs with zero reads: the signature, the shapes, ownership of the
    // time loop, and the one-line dt trap. The full time-semantics text is in contract.md.
    // The shapes follow the dataset's spatial rank (two axes when no profile says otherwise).
    const shape = (...parts: string[]) => `[${[parts[0]!, ...axes, ...parts.slice(1)].join(", ")}]`;
    const staticShape = `[${[...axes, "F_static"].join(", ")}]`;
    const rankNote = contractRankNote(spatialRank);
    lines.push(
      `Write ${language.contractIntro} with this exact signature:\n\n` +
      `    ${language.rolloutSignature(rolloutArgs)}\n` +
      `        # initial_window: ${shape("T", "F")}  (T observed frames; the last is the most recent)\n` +
      "        # scalars:        [S]     per-trajectory constants\n" +
      "        # dt:             float   the stored-frame time interval\n" +
      "        # n_steps:        int     how many future frames to produce\n" +
      (hasStaticContext
        ? `        # static_fields:  ${staticShape} ordered channels [${ctx.staticFieldNames!.join(", ")}];\n` +
          "        #                 read-only context — condition on it, never return it\n"
        : "") +
      `        # returns:        ${shape("n_steps", "F_dynamic")}  the predicted trajectory\n\n` +
      (rankNote ? `${rankNote}\n\n` : "") +
      "You OWN the time loop: wrap a real solver or write the scheme, and emit the state at " +
      "t0 + k·dt for k = 1..n_steps. `dt` is the spacing between OUTPUT frames in the dataset's own " +
      "time units, NOT your solver's internal step — SUBDIVIDE it internally to satisfy CFL and emit " +
      "only at the `dt` cadence. Full time semantics: `autosim/references/contract.md`.",
    );
    // The calibration block ships in the prompt beside the skill tree: as a pointer only it would be
    // absent from every delivered prompt and hook authorship collapses, even among agents that read
    // the chapter.
    lines.push("");
    for (const l of calibrationLines(langParams)) lines.push(l);
    if (hasStaticContext) {
      lines.push(
        `Each train record also carries \`"static_fields"\` with ordered channels ` +
        `[${ctx.staticFieldNames!.join(", ")}]. Use only train records in fit(); held-out maps and ` +
        `targets remain unavailable.`,
      );
    }
    lines.push("");

    // The solver-choice STEER stays (behavioural); the inventory it steers toward moves.
    lines.push("## Solver choice");
    lines.push(
      "FIRST WRAP a real solver in your rollout — do NOT hand-roll an explicit step unless nothing " +
      "else fits (it stalls at persistence on stiff/turbulent dynamics). Identify the physics family, " +
      "configure the matching solver (BCs + grid from the input window), and return the trajectory. " +
      "Which solver libraries actually load in THIS environment — and which explicitly do not — is in " +
      "`autosim/references/environment.md`.",
    );
    lines.push("");
    for (const l of language.inventoryLines(langParams)) lines.push(l);
    lines.push("");
    // The ranked calibration-tool MENU. Under the skill it lives in `environment.md`; otherwise it is
    // in-prompt. The RULE itself rides the calibration block above in both cases.
    lines.push(
      "The ranked fitting tools available here are in `autosim/references/environment.md`.",
    );
    lines.push("");
  }

  // KB-tool docs are STABLE across iterations, so emit them HERE — inside the
  // cacheable front prefix, before any per-iteration (volatile) context — instead
  // of at the end. That keeps them in the cached prompt prefix so they are not
  // billed as fresh input on every iteration. The per-iteration context (parent
  // simulation, related/cross-dataset, dead-ends, strategy) follows and breaks the
  // cache, as it must.
  if (opts.kbTools) {
    lines.push("## Knowledge base tools (read + curate the WHOLE KB)");
    lines.push(
      `The \`autosim\` CLI is on your PATH against this run's shared KB (\`$AUTOSIM_INTERNAL_KB\`), which spans ` +
      "**all** datasets — use it to reuse prior art from related problems. The exact command set this " +
      "run permits is in `autosim/references/kb.md`. " +
      "NOTE: you do **not** set metrics — write your candidate and the framework evaluates and admits it.",
    );
    lines.push("");
  }

  if (opts.observationTools) {
    lines.push("## Observation workbench (inspect evidence before writing code)");
    // Inside the agent sandbox the agent cannot run the observe tools: the evidence is the profile
    // below, and the text says so.
    lines.push(opts.agentObserve === false
      ? "The observation evidence for this dataset is below: a trusted profile of permitted training " +
        `data, as compact JSON. It exposes no raw val/test/OOD ${predict ? "examples." : "trajectories."}` +
        " The data directories are hidden from your shell in this run, so there is no `autosim observe` command to rerun it."
      : "Use the trusted `autosim observe` tools for the current dataset before choosing a model. " +
        "They inspect permitted training data and return compact JSON; they do not expose raw val/test/OOD " +
        (predict ? "examples." : "trajectories."),
    );
    const automaticIds = opts.automaticObservationIds ?? [];
    const profile = opts.observationProfile ?? {
      status: "failed",
      summary: "automatic observation profile was not supplied",
    };
    lines.push(
      (opts.agentObserve === false
        ? "The framework already ran its training-data profile once for this dataset. "
        : "The framework already ran `autosim observe profile` once for this dataset. ") +
      `Automatic observation id(s): ${automaticIds.join(", ") || "(missing — fail closed)"}. ` +
      "Its result is below:",
    );
    lines.push("```json");
    lines.push(JSON.stringify(profile));
    lines.push("```");
    if (opts.scoredFieldNames && opts.scoredFieldNames.length > 0) {
      const total = Number((opts.observationProfile?.measurements.dimensions as { fieldCount?: number } | undefined)?.fieldCount);
      const all = Number.isFinite(total) && opts.scoredFieldNames.length === total;
      lines.push(
        all
          ? `**Scoring contract:** All ${total} named fields are scored and must be emitted in the observed order.`
          : `**Scoring contract:** Metrics score exactly: ${opts.scoredFieldNames.join(", ")}. The rollout must still preserve the full observed field layout.`,
      );
    }
    lines.push("");
    const sanitizeMeasurements = (meas: Record<string, unknown>) => {
      if (!opts.minimalMetrics) return meas;
      const out: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(meas)) {
        if (["datasetSemantics", "constraints", "correlations"].includes(k)) continue;
        out[k] = v;
      }
      return out;
    };
    const observationRecord = (observation: NonNullable<AnalysisContext["observations"]>[number]) => ({
      id: observation.id,
      simulationId: observation.simulationId,
      toolName: observation.toolName,
      toolVersion: observation.toolVersion,
      scope: observation.scope,
      summary: observation.summary,
      applicability: observation.applicability,
      measurements: sanitizeMeasurements(observation.measurements),
      provenance: observation.provenance,
    });
    if ((ctx.observations?.length ?? 0) > 0) {
      lines.push("Durable prior observations exposed to this attempt:");
      lines.push("```json");
      lines.push(JSON.stringify(ctx.observations!.map(observationRecord)));
      lines.push("```");
    }
    if (predict) {
      if (opts.agentObserve !== false) {
        lines.push("Observation tools: `autosim observe profile`, `autosim observe binned --input <name> [--component <i>] [--bins <n>]`, `autosim observe residual --simulation <id> [--input <name>] [--component <i>]`.");
      }
      lines.push(
        "Alongside the candidate, write `proposal.json` referencing an exposed observation id. " +
        "The framework validates it before numerical evaluation.",
      );
    } else {
      lines.push(
        "Base the candidate on exposed observations. Alongside the simulation, write " +
        "`proposal.json` — its exact field contract, and the workbench tool list, are in " +
        "`autosim/references/observation.md`. The framework validates it before numerical evaluation.",
      );
    }
    lines.push("");
  }

  // The first-step (v0) directive and the incremental-change instruction, placed before the parent
  // block.
  if (ctx.stepMode === "v0") {
    lines.push("## First step — build the SIMPLEST base, not the whole simulator");
    lines.push(
      "This is the FIRST version for this dataset. Write a minimal v0 that establishes a base to " +
        "develop from — e.g. one that just persists the object / carries the boundary geometry forward, " +
        "or applies a single dominant term — NOT a complete solver. Later iterations complexify it. A " +
        "trivially simple or low-accuracy v0 is EXPECTED and fine: it is a stepping stone, not the answer.",
    );
    lines.push("");
  }
  if (ctx.stepMode === "build") {
    lines.push("## Make ONE incremental change");
    lines.push(
      "Build on ONE chosen node with a SINGLE incremental change; complexify step by step — do NOT " +
      "rewrite the whole simulator each iteration.",
    );
    // The rule above is what makes library adoption unreachable after a lineage's first iteration:
    // swapping a hand-rolled core for a solver library DISCARDS the parent rather than extending it,
    // so "do NOT rewrite the whole simulator" forbids exactly the change that would shorten the
    // program. The hatch names that one swap as a sanctioned increment and gives it the byte-cap
    // headroom it may need — once per lineage, which is all it needs, since a lineage that has its
    // library does not need another.
    //
    // A candidate that wraps a named solver is better on the INTERPRETABILITY axis whatever it does
    // to RMSE, so RMSE parity is a win here rather than a null result.
    lines.push("");
    lines.push(
      "**One exception — ADOPTING A SOLVER LIBRARY counts as ONE increment.** Replacing this " +
      "lineage's hand-rolled core with a real solver library (build its Simulation/discretisation, " +
      "step it, return the trajectory) is a SANCTIONED single change, not a forbidden rewrite — " +
      "even though it discards most of the parent's body. Declare it on its own header line " +
      "beside `# PARENT:`:");
    lines.push("");
    lines.push("    # ADOPT: <Package>");
    lines.push("");
    lines.push(
      "The declared package must actually be loaded by your file (`using`/`import`), and an " +
      "adopting candidate is exempt from the workbench source byte cap. This is available ONCE " +
      "per lineage: if the node you build on already has an adopting ancestor, the lineage has " +
      "its library and an `# ADOPT:` there earns no exemption. Keep improving with ordinary " +
      "increments after it.");
    // Which lineages have already spent it. Rendered from the spent set the loop computed, so the
    // agent is not left to infer availability from the archive listing. Empty set => no line
    // (nothing has adopted yet, and the sentence above already covers the general rule).
    const spent = [...(ctx.adoptionSpentParents ?? [])].sort((a, b) => compareVersionIds(a, b));
    if (spent.length > 0) {
      lines.push("");
      lines.push(
        `Already adopted (their lineages have spent the exception): ${spent.map((id) => `\`${id}\``).join(", ")}.`);
    }
    lines.push("");
  }
  const minimal = opts.minimalMetrics === true;
  for (const l of referenceControlLines(ctx.referenceControls)) lines.push(l);
  for (const l of metricBestsLines(ctx.metricBests)) lines.push(l);
  // The horizon-RESOLVED reading of the agent's own last scored attempt, placed immediately before
  // the parent block so the curve is read beside the code that produced it. Absent (zero lines) on
  // iteration 1, with feedback off, and whenever the scorer emitted no per-step curve — so every
  // pre-existing prompt is byte-identical.
  if (!minimal) {
    for (const l of horizonProfileLines(ctx.horizonProfile?.profile ?? null, {
      simulationId: ctx.horizonProfile?.simulationId,
      band: ctx.horizonProfile?.band ?? null,
    })) {
      lines.push(l);
    }
  }
  // …and, immediately before the parent block for the same reason, whether the last increment INTO
  // that parent block changed anything at all. Zero lines whenever the last admitted increment moved
  // a number, so every pre-existing prompt is byte-identical.
  for (const l of inertIncrementLines(ctx.inertIncrement)) lines.push(l);

  if (ctx.bestSimulation) {
    lines.push("## Parent simulation for this iteration (improve on it)");
    const m = ctx.bestSimulation.metrics;
    // Split allow-list: the agent-facing prompt renders TRAIN + VAL only.
    // test/ood are the held-out generalization measure — structurally EXCLUDED from every agent surface
    // (the val→test/ood gap is a POST-HOC diagnostic, never an in-loop steer), so the prompt is
    // leak-free.
    const parts: string[] = [];
    if (m.trainRmse !== undefined) parts.push(`feedback(train)=${m.trainRmse}`);
    if (m.valRmse !== undefined) parts.push(`val(selection)=${m.valRmse}`);
    if (typeof m.trainRmse === "number" && typeof m.valRmse === "number") {
      parts.push(`generalization gap(val-train)=${(m.valRmse - m.trainRmse).toPrecision(4)}`);
    }
    if (parts.length) {
      lines.push(`${predict ? "RMSE over the outputs" : "rollout RMSE"} — ${parts.join(", ")}`);
    }
    if (!minimal) {
      // The SAME val RMSE decomposed over the scored channels, keyed by field name: the pooled scalar
      // cannot distinguish a uniformly-mediocre candidate from one that is excellent on the structured
      // channel and catastrophic on the quiet one, and a fix aimed at the wrong channel is the
      // predictable result. Reported, never a target — selection still ranks on the pooled val RMSE.
      for (const l of perChannelLines(m)) lines.push(l);
      // Amplitude + target-difficulty context. RMSE alone hides an amplitude deficit (a parent can
      // carry half the truth's fluctuation energy and still look unremarkable), and a target that
      // homogenizes over the window makes late-window RMSE easy. Both are VAL-split numbers, so the
      // split allow-list above is satisfied. REPORTED — never folded into a scalar objective.
      const context: string[] = [];
      if (m.valEnergyFraction !== undefined) {
        context.push(`energy fraction (pred/true fluctuation energy; 1=matches, <1=under-energized)=${m.valEnergyFraction}`);
      }
      if (m.valEnergyFractionMin !== undefined) context.push(`worst channel=${m.valEnergyFractionMin}`);
      if (m.valTargetHomogenization !== undefined) {
        context.push(`target homogenization (truth terminal/initial spatial std)=${m.valTargetHomogenization}`);
      }
      if (m.valHomogenizedBaselineRmse !== undefined) {
        context.push(`spatial-mean baseline val RMSE=${m.valHomogenizedBaselineRmse}`);
      }
      if (context.length) lines.push(`amplitude/target context — ${context.join(", ")}`);
      // Application metrics, validation only. Zero lines on every other dataset.
      for (const l of forecastSkillLines(m)) lines.push(l);
      for (const l of goalMetricLines(ctx.goal, m)) lines.push(l);
      // A `predict` problem with refit splits: the parent's fitted parameters per declared subset.
      if (predict?.refitSplits?.length) {
        for (const l of refitTableLines(ctx.bestSimulation, predict.refitSplits,
          "Fits of this program on the declared training subsets (`fit` once per subset, `parameters()`):")) lines.push(l);
      }
      for (const l of depthLines(m)) lines.push(l);
      // Physics-aware diagnostics (feedback on) — tell the agent WHAT is wrong.
      // Prefer diagnostics from the parent's creating Analysis record (`parentDiagnostics`), because
      // call 3 replaces `simulations.notes` with a narrative summary without a `diagnostics:` suffix.
      const parentDiag = ctx.parentDiagnostics?.trim() || ctx.bestSimulation.notes?.split("diagnostics:")[1]?.trim();
      if (parentDiag) {
        lines.push(`diagnostics — ${parentDiag}`);
      }
    }
    if (opts.includeParentNotes && ctx.bestSimulation.notes?.trim()) {
      lines.push(`analysis summary — ${ctx.bestSimulation.notes.replace(/\s+/g, " ").trim()}`);
    }
    // Vision feedback: the error-map Read is front-loaded as STEP 1 (top of the prompt) and targets
    // the agent's OWN LAST ATTEMPT — which may differ from this admitted parent — so it's not repeated here.
    //
    // THE RUN'S OWN FENCE TAG. A CONTEXT block fenced ```python unconditionally would show a julia
    // agent its own Julia parent, its own Julia calibrations and the julia reference labelled
    // `python` while it is told to emit `julia`, and the agent mirrors what it is shown. An extractor
    // that requires a language-matched tag then returns the whole output with the fence markers in
    // it, which Julia parses as a backtick `Cmd` literal. Both halves
    // are needed: this removes the inducement, the extractor tolerates the mistake that is left.
    lines.push("```" + fenceTag);
    lines.push(ctx.bestSimulation.runCode.trim());
    lines.push("```");
    lines.push("");
  }


  if (ctx.relatedSimulations.length > 0) {
    lines.push("## Related simulations in the KB");
    for (const m of ctx.relatedSimulations) lines.push(`- ${m.id} [${m.tags.join(", ")}]`);
    lines.push("");
  }

  if (ctx.crossDatasetSimulations && ctx.crossDatasetSimulations.length > 0) {
    lines.push("## Prior art from other datasets (techniques you may transfer)");
    lines.push(
      "These are the closest simulations from *different* problems in the KB. Reuse any" +
        " operators, discretizations, or structure that transfers:",
    );
    for (const m of ctx.crossDatasetSimulations) {
      const v = m.valRmse != null ? ` val_rmse=${m.valRmse}` : "";
      const match = m.matchedTerms?.length ? ` matched=${m.matchedTerms.join(",")}` : "";
      lines.push(`- ${m.id} [dataset: ${m.datasetId}] [${m.tags.join(", ")}]${v}${match}`);
      if (m.summary) lines.push(`    ${m.summary}`);
    }
    lines.push("");
  }

  if (!predict) {
    lines.push("## Optional simulator-capability implementation");
    lines.push(
      "Every result is still a simulation and is scored by the same hidden evaluator. Choose " +
      "exactly one implementation operation — `inline`, `configure`, `fork` or `author`; when " +
      "uncertain, choose `inline`. Independently, `uses` IMPORTS listed capabilities into whatever " +
      "you write. What each means, the directory layout and the copy recipe are " +
      "in `autosim/references/capabilities.md`. The framework—not you—owns storage, validation, " +
      "and promotion.",
    );
    const capabilities = ctx.availableCapabilities ?? [];
    if (capabilities.length) {
      lines.push(
        "Available immutable capabilities (read-only inputs; copy before editing, or `uses` them " +
        `as-is). The shelf spans this dataset only; \`dataset=\` names where each one originated and \`used=\` how many admitted simulations ` +
        `have implemented or imported it. It is ranked by that reuse evidence (most-used, then ` +
        `most-recent, first) and capped at ${CAPABILITY_SHELF_LIMIT} entries, so it is not a ` +
        "complete catalogue of what exists:",
      );
      for (const entry of capabilities) {
        const bundle = entry.bundle;
        const params = Object.keys(bundle.manifest.parameters);
        lines.push(
          `- ${bundle.capabilityHash} — id=${bundle.manifest.id}; ` +
          `instance=${bundle.instanceHash}; runtime=${bundle.manifest.runtime.language}; ` +
          `dataset=${entry.originDatasetId ?? "unknown"}; used=${entry.useCount}; ` +
          `parameters=${params.length ? params.join(",") : "(none)"}; ` +
          `path=available_capabilities/${bundle.capabilityHash}`,
        );
      }
    } else {
      lines.push("No reusable capability is available yet; choose `inline` or `author`.");
    }
    lines.push("");
  }

  // Reusable calibrations + prior analyses surfaced IN-CONTEXT, so the agent
  // adapts them directly instead of a multi-step CLI hunt.
  if (ctx.calibrations && ctx.calibrations.length > 0) {
    lines.push("## Reusable calibrations (fit code) — ADAPT, don't copy-paste");
    lines.push(
      "Verbatim `fit()` code harvested from simulations that worked on this dataset. It is often" +
        ` coupled to a sim's module globals, so ADAPT it into your own \`fit\`/\`${entryName}\` rather than` +
        " pasting it whole:",
    );
    for (const c of ctx.calibrations) {
      lines.push(`### calibration ${c.id}${c.findings ? ` — ${c.findings}` : ""}`);
      // The run's own tag — a julia run's harvested calibrations are julia. (See the parent block.)
      lines.push("```" + fenceTag);
      lines.push(c.code);
      lines.push("```");
    }
    lines.push("");
  }

  if (ctx.analyses && ctx.analyses.length > 0) {
    lines.push("## Analyses — why prior simulations on this dataset erred (learn from these)");
    lines.push("Diagnoses of where earlier attempts went wrong. Don't repeat these failure modes:");
    const analysisLines: string[] = [];
    for (const a of ctx.analyses) {
      // Direction judgment: the failure mode. `unknown` = not diagnosed.
      // `recommendedOperator` is NOT rendered here — it is read by the SELECTION call as plain tree
      // data instead of being injected into this prompt as a directive.
      const showMode = !minimal && a.failureMode && a.failureMode !== "unknown";
      const judged = showMode ? ` [${a.failureMode}]` : "";
      const diagText = minimal ? "" : a.diagnostics;
      if (!a.findings && !diagText && !judged) continue;
      analysisLines.push(`- ${a.id}${judged}: ${a.findings}`);
      if (diagText) analysisLines.push(`    ${diagText}`);
    }
    lines.push(...analysisLines);
    lines.push("");
  }

  // The dataset's curated development log, written by the reviewing step at the top of each
  // iteration. Placed BEFORE the discovered/dead-end lists because it is the narrative those lists
  // are evidence for — an author reading down the prompt should meet "here is where this problem
  // stands and where the work is going" before the itemised findings.
  if (ctx.datasetNotes && ctx.datasetNotes.trim()) {
    lines.push("## Development log for this problem (what has been tried, and what to do next)");
    lines.push(
      "The journal of the search on this dataset, oldest first: why each parent was chosen and what " +
      "each rejected attempt tried. Read it before you decide what to change.",
    );
    lines.push("");
    lines.push(ctx.datasetNotes.trim());
    lines.push("");
  }

  if (ctx.discovered && ctx.discovered.length > 0) {
    lines.push("## What we've discovered about this dataset (from the data)");
    lines.push("Build on these findings; add to them by returning new findings from `fit`:");
    for (const f of ctx.discovered) lines.push(`- ${f}`);
    lines.push("");
  }

  if (ctx.deadEnds.length > 0) {
    lines.push("## Known dead-ends (do not repeat)");
    for (const d of ctx.deadEnds) lines.push(`- ${d}`);
    lines.push("");
  }

  // The explicit "consult the KB before refining" step.
  lines.push("## Consult the KB before you write");
  lines.push(
    "The calibrations, analyses, prior art, and reference(s) above are your building blocks." +
      ` Before writing your \`${entryName}\`, review them and ADAPT what transfers — a reusable \`fit()\`,` +
      (predict ? " a model form that worked on a related problem, a failure mode to avoid —"
        : " a discretization that worked on a related problem, a failure mode to avoid —") +
      " rather than starting from scratch." +
      " Use `autosim calibration show <id>` / `autosim analysis ls` only if" +
      " you need more than what is already shown above.",
  );
  lines.push("");

  lines.push("## Output");
  if (predict) {
    lines.push(
      `Write \`${language.solutionFile}\` defining \`${entryName}\` (and optional \`fit(train)\`). ` +
      "You may also write `{\"schema\":\"autosim.candidate-choice/v1\",\"kind\":\"inline\"}` to `candidate.json`.",
    );
    lines.push("");
  } else {
    lines.push("Write `candidate.json` and exactly one matching implementation artifact:");
    lines.push(
      "- Inline: `{\"schema\":\"autosim.candidate-choice/v1\",\"kind\":\"inline\"}` plus " +
      `\`${language.solutionFile}\`; do not write \`capability/\`.`,
    );
    lines.push(
      "- Configure: copy a listed directory to `capability/` (`cp -R … capability && chmod -R u+w capability`), " +
      "change only `instance.json`, and write " +
      "`{\"schema\":\"autosim.candidate-choice/v1\",\"kind\":\"configure\"," +
      "\"baseCapabilityHash\":\"<listed hash>\"}`; do not write a separate simulation file.",
    );
    lines.push(
      "- Fork: copy a listed directory to `capability/` and make the copy writable, change reusable " +
      "source/manifest, set manifest " +
      "provenance to `origin=agent_forked` with the listed `parentCapabilityHash`, and write " +
      "`candidate.json` with `kind=fork` and that `baseCapabilityHash`; do not write a separate " +
      "simulation file.",
    );
    lines.push(
      "- Author: create `capability/manifest.json`, `capability/instance.json`, and every declared source " +
      "file; set provenance to `origin=agent_authored` and `parentCapabilityHash=null`; write " +
      "`{\"schema\":\"autosim.candidate-choice/v1\",\"kind\":\"author\"}`; do not write a separate " +
      "simulation file.",
    );
    lines.push(
      "- Import (orthogonal to the four operations above): add `\"uses\":[\"<listed hash>\", …]` to " +
      `\`candidate.json\`. Each used capability's source root goes on the evaluator's ${
        language.capabilityImportPath
      }, so you can ${language.capabilityImportPhrase} from your own ` +
      `\`${language.solutionFile}\`; no entry point is imported and \`configure()\` ` +
      "is not called. An `inline` candidate with `uses` still writes its own simulation file.",
    );
    lines.push(
      "A capability entry point must define the same rollout contract above. The manifest must use " +
      "`autosim.simulator-capability/v1`; the instance must use `autosim.capability-instance/v1`. " +
      "Malformed, ambiguous, undeclared, or unavailable-base output fails before numerical evaluation.",
    );
    lines.push("");
  }
  lines.push(opts.observationTools
    ? `**Inspect the observation profile, then ${predict ? `write \`${language.solutionFile}\` defining \`${entryName}\`` : "emit the chosen candidate artifact"} promptly.**`
    : `**${predict ? `Write \`${language.solutionFile}\` defining \`${entryName}\`` : "Emit the chosen candidate artifact"} first and fast.**`);
  lines.push("Base it on the contract, dataset description, and context above.");
  if (predict) {
    lines.push("**scientific libraries listed** — prefer a model whose structure explains the data (a law,");
    lines.push("a mechanism, a closed form) over a generic fit or a lookup of the training examples.");
    if (opts.trainWorkspace) {
      lines.push(
        "Use `./train_data/` (`./train_data/eval_train.py`) to inspect relationships, calibrate " +
        "parameters, and sanity-check shapes/finiteness on training examples locally (validation and test " +
        "files stay held out), then emit your final runnable candidate cleanly.",
      );
    } else {
      lines.push(
        "Validation and test dataset files stay held out; keep any local checks bounded and " +
        "emit a correct, runnable candidate cleanly.",
      );
    }
  } else {
    lines.push("**scientific libraries listed** — reach for a proper solver (implicit / spectral /");
    lines.push("ODE integrator) rather than a hand-rolled explicit step when the physics is stiff or");
    if (opts.trainWorkspace) {
      lines.push(
        "turbulent. Use `./train_data/` (`./train_data/eval_train.py`) to inspect scales, calibrate " +
        "parameters, and sanity-check shapes/stability on training samples locally (validation and test " +
        "files stay held out), then emit your final runnable candidate cleanly.",
      );
    } else {
      lines.push(
        "turbulent. Validation and test dataset files stay held out; keep any local checks bounded and " +
        "emit a correct, runnable simulation cleanly.",
      );
    }
  }
  lines.push("(You may also print it in a");
  lines.push("```" + fenceTag + " code block.)");
  if (opts.observationTools) {
    lines.push(
      "A workbench iteration is accepted for evaluation only when both the candidate artifact and valid " +
      "`proposal.json` exist. Keep the proposed edit bounded;" +
      " missing/malformed output receives one " +
      "preflight correction attempt; after it, a `proposal.json` that still fails is set aside when the " +
      "program passes every other check, and a program that still fails ends the iteration without " +
      "spending the numerical evaluation budget.",
    );
  }
  return {
    text: lines.join("\n"),
    providerPrefix: lines.slice(0, providerPrefixLineCount).join("\n"),
  };
}

/** The data-driven calibration block for this run: the train-split hook and the calibration rule. */
function calibrationLines(p: {
  ctx: AnalysisContext;
  opts: PromptOptions;
}): string[] {
  const language = languageProfile(p.ctx.language);
  return calibrationBlock({
    fitSignature: language.fitSignature,
    languageName: language.displayName,
    workedExample: language.fitWorkedExample(),
    spatialAxes: contractAxes(profileSpatialRank(p.opts.observationProfile)),
  });
}
