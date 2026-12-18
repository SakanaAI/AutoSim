// The in-run `autosim` skill: the run-stable half of the agent's briefing, delivered as FILES in the
// agent's working directory instead of as prompt text.
//
// Why files. One attempt is one long agentic turn: the prompt is sent once, at token 0, and is never
// restated while tool results accumulate. The task contract, the environment inventory and the tool
// semantics are exactly the parts that must still be true at the moment the agent emits, which is the
// far end of that turn. Codex auto-ingests `AGENTS.md` from the cwd into its developer message and
// reads skill chapters from disk on demand, so a small router plus point-of-need chapters puts the
// contract back in context late, when it is used, rather than only at the start.
//
// Two hard boundaries this module keeps, enforced by tests:
//   1. RUN-STABLE ONLY. The renderer takes run toggles and probe results — not a KB handle, not an
//      eval result, not a dataset. Nothing keyed to a dataset, its physics, its rubric or its parent
//      may appear here: a physics hint in a file every run writes would be a silent scientific
//      treatment applied to every run at once. That also makes the bytes constant for a whole run,
//      which is what makes one content hash per run meaningful.
//   2. NO IMPOSED SCALAR. The chapters describe admission mechanics and NAME the metric families;
//      they never rank them and never say "minimise X". Moving "it is scored on rollout RMSE" into a
//      durable, re-readable file would amplify precisely the objective the project has been retiring.

import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

import { CAPABILITY_SHELF_LIMIT } from "../protocol/capabilityProtocol.js";
import type { JuliaLibraryReport } from "./libraries.js";
import { juliaAlgorithmFacts, JULIA_SPLIT_PROBLEM } from "./libraries.js";
import { FIT_FLAG_SEMANTICS, FIT_SCOPE_RULE, fitWorkedExample } from "./fitExample.js";

/** Router filename. Codex ingests this from the cwd (and its ancestors) into the developer message
 *  once per turn, budget-capped and silently truncated past that cap — so it stays small and carries
 *  routing plus the rules that must never be lost, never the detail. */
export const SKILL_ROUTER_FILE = "AGENTS.md";
export const SKILL_HUB_FILE = "autosim/SKILL.md";
const SKILL_REFERENCE_DIR = "autosim/references";

/** Hard caps, asserted in tests: the router must stay far under codex's project-doc budget, and each
 *  chapter must stay cheap enough to re-read inside a per-attempt wall cap.
 *
 *  `contract.md` carries, all at once: the runnable `fit` example, the "fitting on it is the point"
 *  framing at full strength, the `PROBE` instruction, the scoped rule and what the hook governs.
 *  When the chapter is silent on them, agents that open the file still author fit hooks far less
 *  often, so what the file says matters more than whether it is read. On the julia branch it also
 *  carries the Python↔Julia marshalling facts: arrays arrive as `PyArray`, indexed 1-based, with
 *  the numpy DIMENSION ORDER PRESERVED. That last clause is why this is worth bytes: every other
 *  property here fails loudly (an off-by-one raises `BoundsError`), but an agent that assumes
 *  juliacall reverses dimensions, which is a reasonable guess given column-major Julia, transposes
 *  its entire state and gets a plausible wrong answer with no error at all.
 *
 *  `observation.md` carries the worked PROBE instruction and the `observe operator` reading guide,
 *  including three guards: a reaction basis too poor returns a confident WRONG SIGN on every
 *  trajectory with only a lower R² to warn of it; a radial reduction destroys an angular signature
 *  exactly; an angular harmonic without its null control is not a measurement. Without those three
 *  in the file an agent reads, the tool ships with its failure modes undocumented, and a separate
 *  chapter would put the instruction in a file other than the one the agent reads at the tool.
 *
 *  6.5 KB is about 1.6k tokens, still cheap to re-read late in a turn, which is what this cap is
 *  for. The number moves only for a reason written down here. */
export const SKILL_ROUTER_MAX_BYTES = 3072;
export const SKILL_CHAPTER_MAX_BYTES = 6656;

/** Run-level facts the chapters render from. Deliberately NOT an AnalysisContext: the type signature
 *  is what stops per-iteration or per-dataset material reaching a durable file. */
export interface SkillRunFacts {
  language: string;
  staticFields: boolean;
  observe: boolean;
  mc: string;
  /** Python libraries verified importable in the data plane (`detectLibraries`). */
  pythonLibs: string[];
  /** Julia packages probed in the eval sandbox's own project/depot; undefined = unprobed. */
  juliaLibs?: JuliaLibraryReport;
  /** The data-plane interpreter, for the environment chapter's identity block. */
  evalPython?: string | null;
  /** False when the agent's own `autosim observe` calls cannot read the dataset (the agent sandbox
   *  hides the data roots): the observation chapter then lists no observe command. Absent = today's
   *  chapter, byte-identical. */
  agentObserve?: boolean;
}

interface SkillFile {
  name: string;
  content: string;
}

export interface SkillBundle {
  files: SkillFile[];
  /** Content address over the whole tree (order-independent; see `skillContentSha256`). */
  contentSha256: string;
  bytes: number;
}

export interface WrittenSkillFile {
  name: string;
  sha256: string;
  bytes: number;
}

const sha256 = (text: string | Buffer): string => createHash("sha256").update(text).digest("hex");

/** Content address of a skill tree: sha256 over `name\0sha256\n` for files sorted by name. Same
 *  canonicalisation discipline as `capabilityHash` — order-independent and stable, so a mid-run
 *  divergence shows up as a changed hash in the per-attempt trace. */
export function skillContentSha256(files: ReadonlyArray<{ name: string; sha256: string }>): string {
  const canonical = [...files]
    .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
    .map((f) => `${f.name}\0${f.sha256}\n`)
    .join("");
  return sha256(canonical);
}

const rolloutSignature = (facts: SkillRunFacts): string =>
  facts.staticFields
    ? "rollout(initial_window, scalars, dt, n_steps, static_fields)"
    : "rollout(initial_window, scalars, dt, n_steps)";

// ── chapters ────────────────────────────────────────────────────────────────────────────────────

function renderRouter(chapters: string[]): string {
  const has = (name: string): boolean => chapters.includes(`${SKILL_REFERENCE_DIR}/${name}.md`);
  const lines = [
    "# autosim — how this task works",
    "",
    "You are producing ONE simulation candidate this turn. The framework — not you — runs it, scores",
    "it against hidden data, and decides whether it is admitted. You never set a metric.",
    "",
    "## Rules that override everything below",
    "",
    "1. **Every turn must end with runnable code.** Emit the candidate artifact set declared in your prompt's Output section.",
    "   A turn that returns only prose, a plan, or analysis scores NOTHING and is a wasted iteration.",
    "2. **These files are reference, not prerequisites.** Your prompt already contains everything you",
    "   need to emit a scoreable candidate. Do NOT read your way through this tree before writing —",
    "   open a chapter when you have a specific question, and emit either way.",
    "3. **Before you emit, re-read `autosim/references/contract.md`** and check your signature, your",
    "   return shape and your output filename against it. That is the one read worth making twice.",
    "4. **Use `./train_data/` when mounted.** It holds the read-only training split (`load_train.py`,",
    "   `eval_train.py`); inspect trajectories and test locally while validation and test stay held out.",
    "",
    "## Where the detail lives",
    "",
    "| Read this | When |",
    "|---|---|",
    "| `autosim/SKILL.md` | You want the task in brief and the full chapter index |",
    "| `autosim/references/contract.md` | Writing or checking the function signature, time semantics, output files |",
    "| `autosim/references/environment.md` | Choosing a solver library, using `./train_data/`, or an import failed |",
  ];
  if (has("kb")) lines.push("| `autosim/references/kb.md` | Using the `autosim` CLI to reuse prior art |");
  lines.push("| `autosim/references/evaluation.md` | How splits (`train`, `val`, `test`), gates, and admission work |");
  if (has("observation")) lines.push("| `autosim/references/observation.md` | Using the observation workbench or writing `proposal.json` |");
  if (has("capabilities")) lines.push("| `autosim/references/capabilities.md` | Choosing inline / configure / fork / author |");
  lines.push("");
  return lines.join("\n") + "\n";
}

function renderHub(facts: SkillRunFacts, chapters: string[]): string {
  const has = (name: string): boolean => chapters.includes(`${SKILL_REFERENCE_DIR}/${name}.md`);
  const lines = [
    "---",
    "name: autosim",
    "description: The in-run contract, environment inventory and tool semantics for producing one",
    "  scored simulation candidate in an autosim discovery run.",
    "---",
    "",
    "# autosim",
    "",
    "## The task in brief",
    "",
    `Write a ${facts.language === "julia" ? "Julia" : "Python"} \`${rolloutSignature(facts)}\` that`,
    "predicts the trajectory from the initial window. When `./train_data/` is mounted, inspect",
    "training samples and test locally with `./train_data/eval_train.py`. The framework scores every",
    "candidate against train and hidden val splits, applies a validity gate, and stores admitted",
    "versions in a shared KB. Your prompt holds per-iteration context; this tree holds fixed contracts.",
    "",
    "**Emit first.** Everything here is reference. A candidate written straight from the prompt is a",
    "valid, scoreable turn; a turn spent reading is not.",
    "",
    "## Chapters",
    "",
    "- `references/contract.md` — the exact signature, time semantics, the fit hook, output files, the wall cap.",
    "- `references/environment.md` — which libraries actually load HERE, positively and negatively.",
  ];
  if (has("kb")) lines.push("- `references/kb.md` — what the KB entities mean and which `autosim` commands this run permits.");
  lines.push("- `references/evaluation.md` — splits, what \"evaluated\" requires, the admission gate, what a rejection means.");
  if (has("observation")) lines.push("- `references/observation.md` — the observation workbench tools and the `proposal.json` contract.");
  if (has("capabilities")) lines.push("- `references/capabilities.md` — the inline / configure / fork / author operations and their layout.");
  lines.push("");
  return lines.join("\n") + "\n";
}

function renderContract(facts: SkillRunFacts): string {
  const isJulia = facts.language === "julia";
  const lines = [
    "# The candidate contract",
    "",
    "## Signature",
    "",
    "```" + (isJulia ? "julia" : "python"),
    isJulia ? `function ${rolloutSignature(facts)}` : `def ${rolloutSignature(facts)}:`,
    "    # initial_window: [T, LX, LY, F]  T observed frames; the last index is the most recent.",
    "    #                 LX, LY are POSITIONAL array axes, NOT physical x/y — the physical mapping",
    "    #                 is dataset-specific and is stated in your prompt where it matters.",
    "    # scalars:        [S]     per-trajectory constants",
    "    # dt:             float   the stored-frame time interval",
    "    # n_steps:        int     how many future frames to produce",
    ...(facts.staticFields
      ? [
          "    # static_fields:  [LX, LY, F_static]  known time-independent coefficients/geometry for",
          "    #                 this trajectory, in the channel order your prompt names. READ-ONLY",
          "    #                 inference context: condition the dynamics on it, never concatenate it",
          "    #                 into the evolving state and never return it. You get a defensive copy.",
        ]
      : []),
    "    # returns:        [n_steps, LX, LY, F_dynamic]  the predicted trajectory",
    "```",
    "",
    ...(isJulia
      ? [
          "Julia: `function … end`, native arrays. Load stdlib modules explicitly — `norm`/`mean`/`fft`",
          "are NOT global, and a bare call throws `UndefVarError` before `rollout` ever defines.",
          // Measured with julia 1.12.6 and the eval env's own juliacall.
          // The dimension-order half is the one a wrong guess is SILENT about: an agent that assumes
          // juliacall reverses dimensions (a reasonable guess, given column-major julia) transposes
          // its whole state and gets a plausible-looking wrong answer rather than an error.
          "Arrays arrive as `PyArray`: index 1-based (`w[t, x, y, f]`, `end` for the last) and read",
          "`size(w)` in the SAME dimension order above — `[T, LX, LY, F]` is `w[t, x, y, f]`, NOT",
          "transposed. Index 0 throws `BoundsError`, so an off-by-one is loud.",
          "",
        ]
      : []),
    "You OWN the time loop. Wrap a real solver or write the scheme yourself, then emit the state at",
    "`t0 + k·dt` for `k = 1..n_steps`.",
    "",
    "## Time semantics — the #1 cause of silent blow-ups",
    "",
    "`dt` is the spacing between consecutive OUTPUT frames, in the DATASET's native time units. It is",
    "NOT your solver's internal step. An explicit integrator MUST SUBDIVIDE `dt` internally to satisfy",
    "its CFL limit (choose the internal step from max|u|, the grid spacing and the viscosity; take as",
    "many substeps as needed), then emit ONLY at the `dt` cadence. If your solver works in a",
    "dimensionless time (e.g. tU/L), YOU must map `dt` into that unit from `scalars` and the geometry",
    "in the window. A wrong dt→time scale on a marginally stable solver is a CFL blow-up, not a small",
    "error.",
    "",
    "## The `fit` hook",
    "",
    [
      // ORDERED WHY → EXAMPLE → MECHANICS → RULE. A chapter that leads with "do not let the fit
      // discover the scheme … `rollout` must encode the dynamics BEFORE `fit` ever runs" and drops
      // the `def fit(train):` skeleton, "fitting on it is the point" and the PROBE instruction
      // suppresses fit authorship among the agents that open it: the content of this file decides.
      //
      // The encouragement is at the SAME strength as the prompt's: softening "fitting on it is the
      // point" to "it is the only place you get labelled data" to save bytes reintroduces an
      // asymmetry between the chapter and the prompt.
      "Fitting is ENABLED this run. `fit` receives the TRAIN split WITH ground-truth targets inside",
      "the evaluator: fitting on it is the point. When `./train_data/` is mounted, it exposes those",
      "same training trajectories read-only for local inspection and verification with",
      "`./train_data/eval_train.py`; neither surface exposes validation or test targets. A scheme with",
      "the right form and wrong constants scores worse than persistence, and the input window has",
      "no targets to read them off. Your findings string is carried to the next iteration, so a",
      "measurement survives even if this candidate is rejected.",
      "",
      "A complete, runnable one — copy the shape, not the physics. Self-contained, so a first fit",
      "never waits on `autosim calibration show` having something to show:",
      "",
      "```" + (isJulia ? "julia" : "python"),
      fitWorkedExample(isJulia).replace(/^ {4}/gm, ""),
      "```",
      "",
      `You MAY additionally define \`${isJulia ? "function fit(train)" : "fit(train)"}\`, called ONCE before`,
      "`rollout`. `train` is a list of `{data_in, data_out, scalars, dt}` records" +
        (facts.staticFields ? " (plus `static_fields`)" : "") + " WITH targets; store",
      "what you learn in module globals and return a SHORT findings string. PROBE the data here:",
      // The instruction itself is never deleted: this chapter's silence on it suppresses fit
      // authorship. What moves is the WORKED form: with the workbench on, that lives in
      // `observation.md` beside the tool that performs it, and this line points there. With the
      // workbench off there is no such chapter, so the full sentence stays here.
      facts.observe && facts.agentObserve !== false
        ? "measure spectra, dominant balances, which operators explain dt-derivatives, conservation.\n"
          + "`observation.md` works that instruction through, with `autosim observe operator`."
        : "measure spectra, dominant balances, which operators explain dt-derivatives, conservation.",
      "",
      ...(isJulia
        // Measured with julia 1.12.6: a julia `String` returned from `fit` arrives as a
        // python `str` and is recorded VERBATIM. Anything else — a Dict, a NamedTuple — fails the
        // `isinstance(ret, str)` check and is JSON-dumped through `default=str`, which stringifies
        // the julia repr into one quoted, escaped blob. Unreadable as findings, and the agent gets
        // no signal that it happened.
        ? [
            "`train[1]` IS the first record; index a record by name (`s[\"data_in\"]`, `s[\"dt\"]`).",
            "Return a `String`: it is recorded verbatim, while any other type is stringified into",
            "one quoted blob of its Julia repr.",
            "",
          ]
        : []),
      // ONE scoped sentence, byte-identical to the prompt's, and LAST rather than first.
      `The rule: ${FIT_SCOPE_RULE}`,
      "",
      // Ruling 3: never let "no hook" be read as "nothing fitted", in any surface.
      FIT_FLAG_SEMANTICS,
    ].join("\n"),
    "",
    "## Output",
    "",
    "This run uses the capability-search output contract: write `candidate.json` plus exactly one\n" +
      "matching artifact. Your prompt's Output section is authoritative; `capabilities.md` explains\n" +
      "the operations.",
    "",
    "## Wall cap",
    "",
    "Your rollout is KILLED if it exceeds the eval wall cap (default ~1h, `AUTOSIM_EVAL_WALL_SECONDS`),",
    "and a killed rollout scores nothing. The harness names the cap when it fires; it does not ask you",
    "to trade fidelity for termination in advance.",
    "",
    "## What you are scored on",
    "",
    "The framework scores your trajectory against hidden ground truth. The metric families it reports",
    "are: pointwise error, temporal-variance (motion) ratio against truth, spectral / band-resolved",
    "error, rate (e.g. shed-frequency) ratio where a rate exists, conservation drift, and numerical",
    "stability. No single one of them is the objective, and none is designated the thing to minimise —",
    "`evaluation.md` states what is actually required for admission.",
    "",
  ];
  return lines.join("\n");
}

function renderEnvironment(facts: SkillRunFacts): string {
  const isJulia = facts.language === "julia";
  const lines = [
    "# The environment this candidate runs in",
    "",
    "Everything below was PROBED in the environment your candidate will execute in, once at the start",
    "of this run. A library not named here was not probed: treat it as absent.",
    "",
  ];
  if (isJulia) {
    const probe = facts.juliaLibs;
    const probed = Boolean(probe && (probe.available.length > 0 || probe.unavailable.length > 0));
    lines.push("## Julia packages");
    lines.push("");
    if (!probed) {
      lines.push(
        "The package probe did NOT run for this environment, so nothing here is verified. `WaterLily`,",
        "`Trixi`, `Gridap` and `XCALibre` are commonly precompiled in this sandbox but are UNCONFIRMED:",
        "guard every `using` and be ready to fall back to native Julia. An absent package throws at load,",
        "your `rollout` never defines, and the attempt scores nothing.",
      );
    } else {
      if (probe!.available.length > 0) {
        lines.push("Verified to load here:");
        lines.push("");
        for (const name of probe!.available) lines.push(`- \`${name}\``);
      } else {
        lines.push("No curated Julia package loads here. Write the scheme with native Julia arrays.");
      }
      lines.push("");
      if (probe!.unavailable.length > 0) {
        lines.push(
          `NOT available here — probed and failed to load: ${probe!.unavailable.map((n) => `\`${n}\``).join(", ")}.`,
          "A `using` of any of them throws at load, so `rollout` never defines and the attempt scores",
          "nothing. Do not reach for them and do not try to install them.",
        );
      }
      // The ALGORITHM half, here as well as in the prompt body. Shared facts, so the two renders cannot
      // drift into disagreeing about one probe; silent when the data plane reported no symbols.
      const algo = juliaAlgorithmFacts(probe);
      if (algo.probed) {
        lines.push("");
        lines.push("### Algorithms inside those packages");
        lines.push("");
        lines.push(
          "A package that LOADS is not an algorithm you can CALL. Reachability below was probed with",
          "`isdefined` in this same sandbox:",
          "",
        );
        for (const pkg of algo.perPackage) {
          const yes = pkg.available.length > 0
            ? pkg.available.map((s) => `\`${s}\``).join(", ")
            : "none of the probed names";
          lines.push(`- \`${pkg.name}\`: ${yes}`);
          if (pkg.unavailable.length > 0) {
            lines.push(`  - NOT reachable: ${pkg.unavailable.map((s) => `\`${s}\``).join(", ")}`);
          }
        }
        lines.push("");
        if (algo.splitTrap) {
          lines.push(
            `\`${JULIA_SPLIT_PROBLEM}\` is CONSTRUCTIBLE here but NO solver for it is —`,
            `${algo.splitSolversProbed.map((s) => `\`${s}\``).join(", ")} were all probed and none is`,
            "reachable. A split / IMEX formulation therefore builds fine and then throws at `solve`, so the",
            "attempt scores nothing. Use an integrator listed as reachable above, or write the semi-implicit",
            "update by hand in native Julia.",
            "",
          );
        }
        lines.push(
          "A name not listed above was not probed — treat it as absent rather than assuming the package",
          "exports it.",
        );
      }
    }
    lines.push("");
    lines.push(
      "Do NOT shell out to Python (no `` run(`python …`) ``): Python is unavailable in the Julia",
      "sandbox and a backtick command mis-parses as a `Cmd`.",
      "",
    );
    // Fit tooling, parallel to the python branch below, so a julia run also gets fitting-tool
    // guidance (`\`, `qr`, `LsqFit`, `Optim`, `SymbolicRegression`). Ordered
    // by AVAILABILITY, not just by preference: the stdlib entries are guaranteed present (they ship
    // with Julia), so the guidance is useful even where nothing else loaded, and every optional
    // package is explicitly conditioned on the probed list above: an agent told that a package is
    // importable when it is not loses the attempt on the import.
    lines.push(
      "Fitting tools for `fit`, ranked for the calibrate-don't-discover rule:",
      "",
      "- `A \\ b` (the backslash least-squares solve) — the direct way to calibrate the linear",
      "  coefficients of YOUR scheme. Build the design matrix from the train frames and solve.",
      "  PREFER THIS. Stdlib, always available.",
      "- `LinearAlgebra` — `qr`, `svd`, `pinv`, `cond` for a rank-deficient or ill-conditioned fit;",
      "  `norm`/`dot` for residuals. Stdlib. `using LinearAlgebra` first.",
      "- `Statistics` — `mean`, `std`, `var`, `cor` to measure the scales a constant must match.",
      "  Stdlib. `using Statistics` first.",
      "- a hand-written coarse sweep or bisection over ONE constant — a few dozen rollouts of your",
      "  own scheme is often faster to write, and easier to trust, than reaching for an optimizer.",
      "- `LsqFit`, `Optim`, `Optimization`, `SymbolicRegression` — only if the availability list",
      "  above names them. They are NOT part of the Julia standard library, and a `using` of one",
      "  that is absent throws at load, so `rollout` never defines and the attempt scores nothing.",
      "",
      "Use finite differences across the input frames to estimate ∂ₜ.",
      "",
    );
    if (probe?.project || probe?.depot || probe?.version) {
      lines.push("Environment identity:");
      lines.push("");
      if (probe.version) lines.push(`- Julia \`${probe.version}\``);
      // The project Julia itself reports as active — the one `Pkg` would install into, and the one
      // the availability list above was measured in.
      if (probe.project) lines.push(`- active project: \`${probe.project}\``);
      if (probe.depot) lines.push(`- depot: \`${probe.depot}\``);
      lines.push("");
    }
  } else {
    lines.push("## Python libraries");
    lines.push("");
    lines.push(
      "Always available: `numpy`, `scipy.integrate.solve_ivp` (method-of-lines with a stiff BDF/Radau",
      "integrator), `scipy.sparse[.linalg]` (implicit / IMEX), `scipy.fft` (spectral),",
      "`scipy.ndimage` / `signal` / `linalg`.",
      "",
    );
    if (facts.pythonLibs.length > 0) {
      lines.push(
        `Verified importable in THIS environment: ${facts.pythonLibs.join(", ")}.`,
        "Treat any library NOT in that list as absent — it will fail to import.",
        "",
      );
    }
    lines.push(
      "Solver families, when the matching library is in the verified list: hyperbolic / Euler /",
      "scattering → `clawpack`/pyClaw; spectral or grid PDEs → `dedalus`, `pde` (py-pde);",
      "incompressible → `jax_cfd`; stiff + autodiff → `jax` + `diffrax`. Prefer wrapping one of these",
      "to hand-rolling an explicit step, which stalls at persistence on stiff or turbulent dynamics.",
      "`torch` belongs in a small learned residual, never as a black box.",
      "",
    );
    lines.push(
      "Fitting tools for `fit`, ranked for the calibrate-don't-discover rule: `scipy.optimize` /",
      "`scipy.linalg.lstsq` (calibrate YOUR scheme's physical constants — prefer this); `pysindy`",
      "(sparse PDE identification, to CHECK the terms your derivation predicts); `pysr` (a closed-form",
      "term you cannot derive); `optuna` (numerical constants of a scheme you already wrote).",
      "Use finite differences across the input frames to estimate ∂ₜ.",
      "",
    );
  }
  lines.push(
    "## Training data workspace (`./train_data/`)",
    "",
    "When mounted, `./train_data/` exposes the read-only `train` split:",
    "",
    "- `metadata.json`: counts, shapes, field/scalar names, `dt_values`, `channel_stats`, `n_scored_fields`.",
    "- `train_samples.npz` + `load_train.py`: `from load_train import load_train_samples`.",
    "- `eval_train.py <script.py> [--samples N] [--horizon H]`: runs `fit()` + `rollout()`, checks shape, reports `train_rmse` over scored channels.",
    "",
    "Validation and test data stay outside this workspace.",
    "",
  );
  lines.push("## Hardware");
  lines.push("");
  lines.push("CPU. numpy/scipy-class work; no GPU steer applies to this run.");
  lines.push("");
  if (facts.evalPython) {
    lines.push(`Data-plane interpreter: \`${facts.evalPython}\`.`, "");
  }
  lines.push(
    "Your candidate runs in an isolated child process with held-out validation/test directories replaced by empty",
    "mounts and no network. Use `./train_data/` locally if mounted; do not attempt to read held-out splits or download.",
    "",
  );
  return lines.join("\n");
}

function renderKb(): string {
  const lines = [
    "# The knowledge base",
    "",
    "The KB is shared across ALL datasets in the run, not just the current one — that is what makes it",
    "worth querying: a discretization that worked on a related problem transfers. It holds three kinds",
    "of entity:",
    "",
    "- **simulation** — an admitted `rollout`, with its source, tags and lineage.",
    "- **calibration** — reusable train-data-only fitting code, harvested from an admitted `fit()`.",
    "- **analysis** — a diagnosis of why a simulation erred, with its provenance.",
    "",
    "The `autosim` CLI is on your PATH and already points at this run's KB (`$AUTOSIM_INTERNAL_KB`).",
    "",
    "## Commands this run permits",
    "",
    "Read:",
    "",
    '- `autosim kb query "<text>"` — search datasets/simulations/analyses by relevance',
    "- `autosim kb status` — overview of every dataset and its best simulation",
    "- `autosim simulation best --dataset <id>` — the current best simulation for a dataset",
    "- `autosim simulation ls [--dataset <id>] [--status active]` — list simulations",
    "- `autosim simulation show <id>` — full simulation including source, lineage, and metrics" +
      " (`valRmsePerChannel::<field>` breaks the pooled val RMSE out by scored channel)",
    "- `autosim calibration ls [--dataset <id>]` / `show <id>` — reusable `fit()` code to adapt",
    "- `autosim analysis ls [--dataset <id>]` — analyses and their findings",
    "",
    "Annotate:",
    "",
    '- `autosim simulation note <id> --text "..."` — add a note to a simulation',
    "",
    "That is the whole write surface. Nothing removes, supersedes, prunes or overwrites an",
    "existing entry — those commands refuse. The KB only grows: earlier simulations, analyses",
    "and datasets are the record of what was tried, and they stay.",
    "",
    "## The invariant",
    "",
    "You never set a metric. You write the candidate; the framework evaluates, scores and admits it.",
    "No CLI command can change a score, and reaching for one is wasted budget.",
    "",
  ];
  return lines.join("\n");
}

function renderEvaluation(facts: SkillRunFacts): string {
  const lines = [
    "# How a candidate is evaluated, gated and admitted",
    "",
    "## Splits",
    "",
    "When mounted, `./train_data/` exposes the `train` split read-only beside `fit(train)` in the",
    "evaluator, and `./train_data/eval_train.py` mirrors training evaluation locally. Every iteration",
    "scores `train` and hidden `val` splits so overfitting is visible; admission and selection use the",
    "held-out `val` evaluation. Test and OOD splits remain held out.",
    "",
    "## What \"evaluated\" requires",
    "",
    "A candidate is evaluated only if it RAN (imported, defined `rollout`, completed inside the wall",
    "cap), returned the CORRECT SHAPE `[n_steps, LX, LY, F_dynamic]`, and returned FINITE values.",
    "Anything else is a non-evaluating attempt: it scores nothing at all, which is strictly worse than",
    "a simple candidate that runs.",
    "",
    "## The gate this run applies",
    "",
    `Admission tier: \`${facts.mc}\`. The tiers are ranked`,
    "`none < execution < mc1_finite < error_bounded`, and a candidate is admitted when the",
    "tier it attains is at least the run's tier:",
    "",
    "- `none` — everything is admitted.",
    "- `execution` — it ran and returned the correct shape.",
    "- `mc1_finite` — plus a finite rollout whose temporal amplitude is inside the amplitude band.",
    "- `error_bounded` — plus physics-ok AND a validation RMSE of at most `1e5` (recorded, not required",
    "  by any run tier).",
    "",
    "\"physics-ok\" means the diagnostic stability ratio is at most `1000` and every",
    "conservation drift is at most `1e5`.",
    "",
    "A rejection is not a failure of the run: rejected attempts are recorded with their diagnostics and",
    "become the dead-ends and analyses that later iterations read. What is wasted is an attempt that",
    "never produced code.",
    "",
    "## What selects a parent",
    "",
    "Search scheme: `agent`. The framework picks the parent it shows you; your prompt\nstates whether to build on it incrementally or to branch.",
    "",
  ];
  return lines.join("\n");
}

function renderObservation(facts: SkillRunFacts): string {
  const proposalContract = [
    "## The `proposal.json` contract",
    "",
    "Alongside the candidate, write `proposal.json` with exactly these fields:",
    "",
    "- `parentSimulationIds` — zero entries for a v0, otherwise the id of the parent you are",
    "  building on (your `# PARENT:` header id where this prompt asks for that header, else the",
    "  parent simulation shown in this prompt)",
    "- `observationIds` — one or more observation ids that were exposed IN THIS PROMPT",
    "- `hypothesis` — falsifiable, in one sentence",
    "- `change` — one bounded change",
    "- `expectedChanges` — metric name → `increase` | `decrease` | `toward_1` | `unchanged`",
    "",
    "Test and OOD metrics are forbidden in `expectedChanges`. The framework validates this BEFORE any",
    "numerical evaluation: an iteration is accepted only when both the candidate artifact and a valid",
    "`proposal.json` exist. Missing or malformed output gets one preflight correction attempt. After it,",
    "an invalid `proposal.json` is set aside if the candidate passes; a failing candidate is not evaluated.",
    "",
  ];
  if (facts.agentObserve === false) {
    return [
      "# The observation workbench",
      "",
      "The framework's profile of PERMITTED TRAINING DATA is in your prompt, as compact JSON; it never",
      "exposes raw val/test/ood trajectories. In this run the data directories are hidden from your",
      "shell, so there is no `autosim observe` command to rerun it; read the profile in the prompt.",
      "",
      "- `autosim observation ls [--dataset <id>] [--simulation <id>]` — list durable exposed evidence",
      "- `autosim observation show <id>` — one observation with its applicability and provenance",
      "",
      ...proposalContract,
    ].join("\n");
  }
  return [
    "# The observation workbench",
    "",
    "Trusted `autosim observe` tools inspect PERMITTED TRAINING DATA and return compact JSON. They",
    "never expose raw val/test/ood trajectories. The automatic profile is already in your prompt —",
    "read that first; rerun it only if you need its JSON in the shell.",
    "",
    "- `autosim observe profile` — the bounded train-only profile: scales, dynamics, spectra, correlations",
    "- `autosim observe operator` — the per-mode linear symbol the data's own dt-derivatives imply",
    "- `autosim observation ls [--dataset <id>] [--simulation <id>]` — list durable exposed evidence",
    "- `autosim observation show <id>` — one observation with its applicability and provenance",
    "",
    // THE PROBE INSTRUCTION, as a worked instruction rather than a clause in a hook paragraph. Its
    // previous home was one sentence inside `contract.md`'s `fit` section, filed under the subject
    // of the hook rather than the subject of measurement; `contract.md` now points here for the
    // worked form and keeps the instruction itself only when this chapter is absent.
    "## PROBE the data: spectra, dominant balances, which operators explain dt-derivatives",
    "",
    "`observe operator` answers the third of those directly. On a periodic grid a transport operator",
    "is diagonal in Fourier space, so per mode `d ĉ/dt = M(k) ĉ + N̂`. Subtract the nonlinearity YOU",
    "declare, regress what is left on `ĉ` over the time axis, and `M(k)` falls out — the growth rate",
    "and frequency the data implies at each wavenumber. It imposes NO family: no Laplacian, no integer",
    "order, no isotropy. It reports what your declared ansatz implies, and nothing else.",
    "",
    "```sh",
    "cat > nonlinearity.json <<'JSON'",
    '{"complexPair": [0, 1],',
    ' "terms": [{"target": "A", "coefficient": {"re": [-1], "im": [0, -1]},',
    '            "absPowers": {"A": 2}, "powers": {"A": 1}}]}',
    "JSON",
    "autosim observe operator --nonlinearity nonlinearity.json --reduction both",
    "```",
    "",
    "That declares `N = -(1 + i·s₀)|A|²A` on a Re/Im channel pair, with `s₀` the first per-trajectory",
    "scalar: `coefficient` is a linear form over `[1, *scalars]`, `powers` multiplies channels,",
    "`absPowers` multiplies `|channel|`, `conjugatePowers` multiplies conjugates, and an optional",
    "`denominator` covers a saturating rational term. It is DATA, not code — nothing you write is",
    "executed against the arrays.",
    "",
    "What the output carries that no scalar summary can:",
    "",
    "- `radial[].eigenvalues` — growth rate (`re`) and frequency (`im`) per `|k|`. A rate that is",
    "  NON-MONOTONIC in `|k|`, or negative at `k=0` and positive at some finite `k`, is a structural",
    "  fact about the medium, and it falsifies whole model classes before any constant is fitted.",
    "- `powerLaw.leadingEigenvalueReal` — `offset + coefficient·|k|^exponent`, with a standard error",
    "  and an R², the same shape of reading the harness makes on the time axis. Exponent 2 is an",
    "  ordinary Laplacian; any other value is a different operator. A poor R² is a RESULT — it says",
    "  the symbol is not a power law in `|k|` — not a failed fit.",
    "- `map2d` — the `(kx, ky)` plane, never radially averaged. `--reduction=radial` averages over the",
    "  DIRECTION of `k`: right for an isotropic medium, and it destroys a direction-dependent one",
    "  exactly, at any resolution. If direction could matter, ask for `map2d` or `both`.",
    "- `derivativeStress` — `|λ|·dt` per shell. Above ~0.5 the stored cadence does not resolve that",
    "  mode and its symbol is biased low; fit below it.",
    "",
    "Read `caveats`. With no `--nonlinearity` the tool measures the EFFECTIVE symbol, whose real part",
    "collapses toward zero on a saturated state and carries no operator order at all.",
    "",
    "### If you do NOT know the reaction: `--reaction-basis 2,3,4`",
    "",
    "The reaction is POINTWISE and the transport is linear, so once the operators are applied by FFT",
    "the balance is LINEAR in its unknowns: one least squares per channel returns the transport with",
    "the reaction FITTED from a polynomial basis rather than declared.",
    "",
    "It is reported at every degree you ask for, and that is the point. A polynomial basis is a",
    "deliberate misspecification of a reaction that is not polynomial, and too poor a basis is",
    "measured to return a confident WRONG SIGN of the decisive coefficient, on every trajectory, with",
    "nothing but a lower `r2` to warn of it. Read the highest-`r2` row; if `signStableAcrossBasis` is",
    "false, quote none of them.",
    "",
    "- `dominantBalance.byDegree[].channels[].symbolK2` — the `|k|²` coefficient OF THE SYMBOL. Note",
    "  the sign convention: `symbol(∇²) = −|k|²`, so this is MINUS the fitted Laplacian coefficient.",
    "- `dominantBalance.byDegree[].traceSymbolK2` — its trace, with `sign` and a count of the windows",
    "  it was positive on. For a two-channel medium with any diagonal non-negative diffusion matrix,",
    "  `tr L(k) = −|k|² tr D` whatever the kinetics — so a POSITIVE trace coefficient falsifies that",
    "  entire class before a single constant is fitted. Signs survive much more than magnitudes here.",
    "- `angularHarmonics` — the split of the angular symbol. For ANY constant positive-definite tensor",
    "  the angular dependence has EXACTLY harmonics 0 and 2, so `a2OverA0` is ASPECT content (a tensor",
    "  can make it) and `a4OverA0` is SHAPE content (none can). A large `|A4|` with `|A2|` at the",
    "  control floor means the medium is directionally structured and NO tensor model will help —",
    "  which is the opposite of what trying an axis-aligned tensor, gaining a fraction of a percent",
    "  and recording a dead end would tell you.",
    "- `angularHarmonics.control` — the same reading on an ISOTROPIC surrogate through the identical",
    "  pipeline. Neither harmonic number means anything without it: it is the floor the estimator",
    "  manufactures on its own. It does NOT bound reaction misspecification; the degree sweep does.",
    "",
    "The same probe belongs inside `fit(train)`, which receives the train split WITH targets:",
    "measure spectra, dominant balances, which operators explain the dt-derivatives, and what is",
    "conserved. Put what you measure in the findings string — it is carried to the next iteration",
    "even if this candidate is rejected.",
    "",
    ...proposalContract,
  ].join("\n");
}

function renderCapabilities(facts: SkillRunFacts): string {
  const julia = facts.language === "julia";
  return [
    "# Capability artifacts",
    "",
    "Every result is still a simulation and is scored by the same hidden evaluator. Choose EXACTLY one",
    "implementation operation. When uncertain, choose `inline`.",
    "",
    "- **inline** — one-off experimental code. Write the ordinary simulation file; do not write",
    "  `capability/`.",
    "- **configure** — only a listed capability's typed parameters/bindings change. Copy its directory",
    "  to `capability/`, change ONLY `instance.json`. The capability hash is PRESERVED.",
    "- **fork** — reusable source must change. Copy, edit source/manifest, set manifest provenance to",
    "  `origin=agent_forked` with the listed `parentCapabilityHash`. The capability hash CHANGES.",
    "- **author** — a new independently testable reusable component: write `capability/manifest.json`,",
    "  `capability/instance.json` and every declared source file, with `origin=agent_authored` and",
    "  `parentCapabilityHash=null`.",
    "",
    "## Layout and the copy recipe",
    "",
    "Available capabilities are materialised READ-ONLY at `available_capabilities/<capabilityHash>/`.",
    "The inventory for THIS iteration is listed in your prompt (hash, id, parameter names). Copy before",
    "editing, and make the copy writable — the source tree is mode 0444:",
    "",
    "```sh",
    "cp -R available_capabilities/<hash> capability && chmod -R u+w capability",
    "```",
    "",
    // The truncation disclosure. An agent that reads a capped shelf as the complete catalogue will
    // re-author a utility that already exists, so scope, cap and ranking are all stated. Pinned by
    // a renderer test — deleting any of the three is a silent behaviour change, not a wording edit.
    "The shelf spans THIS dataset only, so every listed capability was already used here;",
    "each prompt line still names the dataset it came from.",
    `It is CAPPED at ${CAPABILITY_SHELF_LIMIT} entries, RANKED by reuse evidence (most admitted`,
    "simulations implementing or importing it first, newest-competitive as the tiebreak), and is NOT a",
    "complete catalogue: a capability you were not shown may still exist.",
    "",
    // THE `runtime` BLOCK. `runtime` is `.strict()` with REQUIRED `language` and `entrypoint`, and
    // the child hard-refuses a language mismatch at preflight. Without this section no
    // candidate-facing text names the `runtime` object or its fields, so an agent has to invent the
    // whole block, and guessing wrong under `--simulation-lang julia` is a hard, unscored failure rather than a
    // warning. The example is rendered in the RUN's own language for exactly that reason.
    "## Authoring a manifest: the `runtime` block",
    "",
    "`manifest.runtime` is the part a new capability cannot be written without, and it is validated",
    "STRICTLY — an unknown key is rejected, not ignored. Every field it accepts:",
    "",
    "- `language` — **required**. `\"python\"` or `\"julia\"`.",
    "- `entrypoint` — **required**. The source file, relative to `capability/`, defining the symbols",
    "  below; it must also appear in `sourceFiles`.",
    "- `rollout` — the rollout symbol's name. Defaults to `\"rollout\"`.",
    "- `fit` — the fit symbol's name. Defaults to `null`; see below.",
    "- `configure` — the configure symbol's name, if it takes typed parameters. Defaults to `null`.",
    "- `projectLockSha256` — an environment lock digest. Defaults to `null`; leave it out.",
    "",
    `A complete \`runtime\` for THIS run, which is a ${julia ? "julia" : "python"} run:`,
    "",
    "```json",
    "{",
    `  "runtime": {`,
    `    "language": "${julia ? "julia" : "python"}",`,
    `    "entrypoint": "${julia ? "solver.jl" : "solver.py"}",`,
    `    "rollout": "rollout",`,
    `    "fit": "fit",`,
    `    "configure": "configure"`,
    "  }",
    "}",
    "```",
    "",
    `\`language\` MUST be \`"${julia ? "julia" : "python"}"\` here. It is not a hint and there is no`,
    "coercion: the evaluator compares it against the run's language and REFUSES a mismatch before any",
    "numerical work, so the attempt is lost with no score. The same check applies to every capability",
    "you `uses`-import. A capability on your shelf always matches this run — the shelf is scoped to",
    `its language — but one you write yourself is only as right as what you type. \`entrypoint\` must`,
    `end \`${julia ? ".jl" : ".py"}\`.`,
    "",
    "## Importing a listed capability (`uses`)",
    "",
    "`uses` is ORTHOGONAL to the operation above: it does not replace your program, it puts shared",
    "utility code on your import path. Add the hashes to `candidate.json` and keep writing your own",
    "simulation file:",
    "",
    "```json",
    '{"schema":"autosim.candidate-choice/v1","kind":"inline","uses":["<hash>"]}',
    "```",
    "",
    julia
      ? "Each used capability's source root is put on the evaluator's `LOAD_PATH`, so a capability laid"
      : "Each used capability's source root is put on the evaluator's `sys.path`, so a source file",
    julia
      ? "out as a package is reachable with `using`. No entry point is included and `configure()` is"
      : "`solver.py` is reachable with `import solver`. No entry point is imported and `configure()` is",
    "NOT called — importing a module is not instantiating a solver. Read the source under",
    "`available_capabilities/<hash>/` to see what it exports. You still own `rollout`.",
    "",
    "## Fail-closed preflight",
    "",
    "`candidate.json` must declare the operation; the manifest must use `autosim.simulator-capability/v1`",
    "and the instance `autosim.capability-instance/v1`. A capability entry point must define the same",
    "rollout contract as `contract.md`. Malformed, ambiguous, undeclared or unavailable-base output",
    "fails BEFORE numerical evaluation — you lose the attempt without a score.",
    "",
    // Without this section an agent authoring a manifest from the prompt alone emits `runtime`
    // without `fit`. That VALIDLY defaults to null, which means "this bundle does not fit", so a
    // capability candidate would have no route to declare a fit at all.
    "## Declaring a `fit` in a manifest",
    "",
    "`manifest.runtime.fit` names the entry point's fit symbol. It defaults to `null`, and `null`",
    "means THIS BUNDLE DOES NOT FIT — the framework will not stage a train split for it and your",
    "`fit` will never be called, silently. If your capability fits, you MUST say so:",
    "",
    "```json",
    `  "runtime": { "language": "${julia ? "julia" : "python"}", "entrypoint": "${julia ? "solver.jl" : "solver.py"}", "rollout": "rollout", "fit": "fit" }`,
    "```",
    "",
    "It is a SYMBOL NAME, not source: the framework looks the name up in the loaded entry point,",
    "so it is spelled the same way in either language.",
    "",
    "Capability source is untrusted and receives exactly the ordinary rollout inputs. It cannot set",
    "metrics or admission. Do not put dataset ids, score thresholds or hidden-target assumptions into a",
    "reusable definition.",
    "",
  ].join("\n");
}

// ── bundle ──────────────────────────────────────────────────────────────────────────────────────

/** Render the whole tree. Pure: same facts in, byte-identical files out. */
export function renderAgentSkill(facts: SkillRunFacts): SkillBundle {
  const chapters: string[] = [`${SKILL_REFERENCE_DIR}/contract.md`, `${SKILL_REFERENCE_DIR}/environment.md`];
  chapters.push(`${SKILL_REFERENCE_DIR}/kb.md`);
  chapters.push(`${SKILL_REFERENCE_DIR}/evaluation.md`);
  if (facts.observe) chapters.push(`${SKILL_REFERENCE_DIR}/observation.md`);
  chapters.push(`${SKILL_REFERENCE_DIR}/capabilities.md`);

  const bodies: Record<string, string> = {
    [`${SKILL_REFERENCE_DIR}/contract.md`]: renderContract(facts),
    [`${SKILL_REFERENCE_DIR}/environment.md`]: renderEnvironment(facts),
    [`${SKILL_REFERENCE_DIR}/kb.md`]: renderKb(),
    [`${SKILL_REFERENCE_DIR}/evaluation.md`]: renderEvaluation(facts),
    [`${SKILL_REFERENCE_DIR}/observation.md`]: renderObservation(facts),
    [`${SKILL_REFERENCE_DIR}/capabilities.md`]: renderCapabilities(facts),
  };

  const files: SkillFile[] = [
    { name: SKILL_ROUTER_FILE, content: renderRouter(chapters) },
    { name: SKILL_HUB_FILE, content: renderHub(facts, chapters) },
    ...chapters.map((name) => ({ name, content: bodies[name]! })),
  ];
  const digests = files.map((f) => ({ name: f.name, sha256: sha256(f.content) }));
  return {
    files,
    contentSha256: skillContentSha256(digests),
    bytes: files.reduce((n, f) => n + Buffer.byteLength(f.content), 0),
  };
}

/** Write the tree into a fresh agent workdir, mode 0444 (mirrors `writeCapabilityInventory`).
 *  Returns what was ACTUALLY written, so provenance records the bytes on disk rather than the bytes
 *  intended — a partial write stays visible instead of being papered over. */
export function writeAgentSkill(workdir: string, bundle: SkillBundle): WrittenSkillFile[] {
  const written: WrittenSkillFile[] = [];
  for (const file of bundle.files) {
    const path = join(workdir, file.name);
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, file.content, { mode: 0o444 });
    written.push({ name: file.name, sha256: sha256(file.content), bytes: Buffer.byteLength(file.content) });
  }
  return written;
}
