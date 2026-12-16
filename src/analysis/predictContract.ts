// The program contract of a `predict` problem (`protocol/problemProtocol.ts`), as the modification
// prompt states it.
//
// A `predict` problem is a set of independent examples of named input and target arrays. The prompt
// sections that describe a trajectory (the rollout signature, time semantics, the solver menu, the
// persistence steer, the GPU steer and the rollout calibration menu) are replaced by the sections
// below. The prompt assembler (`prompt.ts`) and nothing else chooses between the two.

import type { PredictProtocol } from "../protocol/problemProtocol.js";
import type { JuliaLibraryReport } from "./libraries.js";

type Lang = "python" | "julia";

function lang(language: string | undefined): Lang {
  return language === "julia" ? "julia" : "python";
}

/** Whether the problem passes its arrays directly (one input, one output) or as dictionaries. */
export function predictSingle(predict: PredictProtocol): boolean {
  return predict.inputs.length === 1 && predict.outputs.length === 1;
}

/** Whether the entry function returns a dict (several outputs, or unscored extra outputs). */
function returnsDict(predict: PredictProtocol): boolean {
  return !predictSingle(predict) || Object.keys(predict.extraOutputs ?? {}).length > 0;
}

/** The entry function's signature line in the run's language. */
export function predictSignature(predict: PredictProtocol, language: string | undefined): string {
  const arg = predictSingle(predict) ? predict.inputs[0]! : "inputs";
  return lang(language) === "julia" ? `function ${predict.entry}(${arg})` : `def ${predict.entry}(${arg}):`;
}

/** Julia notes rendered at the top of the prompt for a `predict` problem (Python has none). */
export function predictHeaderLines(
  predict: PredictProtocol, language: string | undefined, juliaLibs: JuliaLibraryReport | undefined,
): string[] {
  if (lang(language) !== "julia") return [];
  const lines: string[] = [];
  lines.push("## LANGUAGE: JULIA — write Julia, NOT Python");
  lines.push(
    `Write this program in the **Julia** language. Define \`${predictSignature(predict, "julia")}\` in Julia ` +
    "syntax (`function … end`, 1-based indexing, broadcasting). Write the file `simulation.jl` AND/OR " +
    "print a fenced ```julia block. Do NOT shell out to Python: Python is unavailable in the evaluator.",
  );
  const available = juliaLibs?.available ?? [];
  const unavailable = juliaLibs?.unavailable ?? [];
  if (available.length > 0) {
    lines.push(`**Julia packages probed as loadable in THIS evaluator:** ${available.map((n) => `\`${n}\``).join(", ")}.`);
  }
  if (unavailable.length > 0) {
    lines.push(
      `**Not available here (probed, failed to load):** ${unavailable.map((n) => `\`${n}\``).join(", ")}. ` +
      "A `using` of any of them throws at load and the attempt scores nothing.",
    );
  }
  lines.push(
    "**Load Julia's standard-library modules explicitly** at the top of the file: `using LinearAlgebra` " +
    "(norm, dot, `\\`, qr, pinv), `using Statistics` (mean, std, var). A bare `mean` without " +
    "`using Statistics` throws `UndefVarError` and the program never defines.",
  );
  lines.push(
    "**Arrays across the Python↔Julia boundary:** every input arrives as a Julia `Array{Float64}` with " +
    "the dimension order stated in the contract below (the example axis first, NOT reversed), indexed " +
    "from 1: `x[i, :]` is example `i`. " +
    (returnsDict(predict)
      ? "Return a `Dict` (or NamedTuple) of `Array`s of the stated shapes, keyed by output name."
      : "Return a Julia `Array` of the stated shape."),
  );
  lines.push(
    "**EMIT CODE EVERY TURN — this is mandatory, not optional.** Each iteration you MUST write " +
    `\`simulation.jl\` and/or print a fenced \`\`\`julia block containing a COMPLETE \`function ${predict.entry}(...)\`. ` +
    "A turn that returns only prose scores nothing.",
  );
  lines.push("");
  return lines;
}

/** The `## Program contract` section: signature, batch semantics, scoring and the optional `fit`. */
export function predictContractLines(predict: PredictProtocol, language: string | undefined, fitOn: boolean): string[] {
  const l = lang(language);
  const single = predictSingle(predict);
  const ins = predict.inputs.map((n) => `\`${n}\``).join(", ");
  const outs = predict.outputs.map((n) => `\`${n}\``).join(", ");
  const comment = "#";
  const out: string[] = [];
  out.push("## Program contract (paired examples: inputs to outputs)");
  out.push(
    `This problem is a set of independent examples. Each example has the input array(s) ${ins} and the ` +
    `target array(s) ${outs}; the dataset description gives their meaning and per-example shapes. ` +
    "There is no time axis and nothing to integrate: the program follows a scikit-learn-style " +
    `\`fit\` / \`${predict.entry}\` contract that maps inputs to outputs.`,
  );
  out.push("");
  out.push(`Write ${l === "julia" ? "a Julia `function`" : "a Python function"} with this exact signature:`);
  out.push("");
  out.push(`    ${predictSignature(predict, l)}`);
  const extras = Object.entries(predict.extraOutputs ?? {});
  if (single && extras.length === 0) {
    out.push(`        ${comment} ${predict.inputs[0]}: array [n, *shape of ${predict.inputs[0]}]   the inputs of n examples, example axis first`);
    out.push(`        ${comment} returns: array [n, *shape of ${predict.outputs[0]}]   the predicted ${predict.outputs[0]}, one row per example`);
  } else if (single) {
    out.push(`        ${comment} ${predict.inputs[0]}: array [n, *shape of ${predict.inputs[0]}]   the inputs of n examples, example axis first`);
    out.push(`        ${comment} returns: ${l === "julia" ? "Dict" : "dict"} name -> array [n, *shape], for ${outs} and ${extras.map(([k]) => `\`${k}\``).join(", ")}`);
  } else {
    out.push(`        ${comment} inputs: ${l === "julia" ? "Dict{String,Any}" : "dict"} name -> array [n, *shape], for ${ins}`);
    out.push(`        ${comment} returns: ${l === "julia" ? "Dict" : "dict"} name -> array [n, *shape], for ${outs}${
      extras.length ? ` and ${extras.map(([k]) => `\`${k}\``).join(", ")}` : ""}`);
  }
  if (l === "julia") out.push("    end");
  out.push("");
  out.push(
    `The evaluator calls \`${predict.entry}\` once per split with every example of that split, checks that the ` +
    "returned shape is the declared one and that every value is finite, and scores the root mean square " +
    "error over the outputs on the validation examples, together with the problem's own metrics when it " +
    "defines any. A wrong shape or a non-finite value fails the attempt.",
  );
  if (extras.length) {
    out.push(
      `Also return ${extras.map(([k, like]) => `\`${k}\` (the per-example shape of \`${like}\`)`).join(", ")}: ` +
      "unscored outputs that the problem's metrics read (for example a predictive standard deviation). " +
      "They are not part of the RMSE; they must have the stated shape and finite values.",
    );
  }
  out.push("");
  if (fitOn) {
    const fit = l === "julia" ? "function fit(train)" : "def fit(train)";
    const access = `train["inputs"]["${predict.inputs[0]}"]`;
    out.push(`Optional \`${fit}\`: called ONCE before \`${predict.entry}\`, with the training examples and their targets:`);
    out.push(
      `\`train = {"inputs": {name: [n_train, ...]}, "targets": {name: [n_train, ...]}}\` (for example ` +
      `\`${access}\`). Validation and test targets are never passed to it. Store what you learn in ` +
      `module-level state and read it in \`${predict.entry}\`. Use \`fit\` to estimate the constants of YOUR ` +
      "model (least squares, a small optimisation); the structure of the model belongs in the code. " +
      "Return a short string with the fitted values and their meaning; it is recorded as your findings.",
    );
  } else {
    out.push(`Fitting is off for this run: no \`fit(train)\` is called. Derive the constants of \`${predict.entry}\` ` +
      "from the description and your model.");
  }
  return out;
}

/** The libraries and budget section that replaces the solver menu for a `predict` problem. */
export function predictLibraryLines(language: string | undefined): string[] {
  const l = lang(language);
  return [
    "## Libraries",
    l === "julia"
      ? "Use Julia's arrays and standard library (LinearAlgebra, Statistics) and any package the probed " +
        "list above names. Prefer a model whose structure explains the data (a law, a mechanism, a closed " +
        "form) over a generic fit or a lookup of the training examples."
      : "Use numpy and scipy (`scipy.optimize.least_squares`, `curve_fit`, `scipy.special`, " +
        "`scipy.interpolate`) and any library the verified list below names. Prefer a model whose structure " +
        "explains the data (a law, a mechanism, a closed form) over a generic fit or a lookup of the " +
        "training examples.",
    "",
    "MIND THE EVAL BUDGET: the program is stopped if it exceeds the wall cap (default about 1 h, " +
    "`AUTOSIM_EVAL_WALL_SECONDS`), and then scores nothing.",
  ];
}

/** The ranked fitting tools of a `predict` problem. */
export function predictCalibrationTools(language: string | undefined, fitOn: boolean): string {
  const where = fitOn ? "in `fit`" : "from the description";
  return lang(language) === "julia"
    ? `Fitting tools ${where}, ranked:
- \`LinearAlgebra\` least squares (left division, \`qr\`, \`pinv\`) for constants that enter linearly. It
  needs no package beyond the standard library, so it cannot fail at \`using\`.
- A small Gauss-Newton or Levenberg-Marquardt loop written by hand for constants that enter
  nonlinearly, started from values the model's structure suggests.
- An optimisation package (Optim, LsqFit, ...) ONLY if the probed list above names it.`
    : `Fitting tools ${where}, ranked:
- \`numpy.linalg.lstsq\` for constants that enter linearly.
- \`scipy.optimize.least_squares\` or \`curve_fit\` for constants that enter nonlinearly, started from
  values the model's structure suggests.
- A small search over model variants inside \`fit\` when two structures are plausible; report which won.`;
}

/** The refit table of one program version: its fitted parameters and validation RMSE on each declared
 *  refit split, and the problem's comparison values (`valRefit*`). Read from the version's flat KB
 *  metrics (`refit::<split>::param::<name>`, `refit::<split>::valRmse`). Empty when it has none. */
export function refitTableLines(
  sim: { id: string; metrics?: Record<string, number> | null },
  refitSplits: readonly string[],
  heading: string,
): string[] {
  const m = sim.metrics ?? {};
  const params = new Set<string>();
  for (const key of Object.keys(m)) {
    const parts = key.split("::");
    if (parts.length === 4 && parts[0] === "refit" && parts[2] === "param" && refitSplits.includes(parts[1]!)) {
      params.add(parts[3]!);
    }
  }
  const scored = refitSplits.some((s) => typeof m[`refit::${s}::valRmse`] === "number");
  if (!scored && params.size === 0) return [];
  const fmt = (v: number | undefined): string => (typeof v === "number" ? Number(v.toPrecision(4)).toString() : "n/a");
  const out: string[] = [heading];
  out.push(`| | ${refitSplits.join(" | ")} |`);
  out.push(`|---|${refitSplits.map(() => "---").join("|")}|`);
  for (const p of [...params].sort()) {
    out.push(`| ${p} | ${refitSplits.map((s) => fmt(m[`refit::${s}::param::${p}`])).join(" | ")} |`);
  }
  out.push(`| val RMSE | ${refitSplits.map((s) => fmt(m[`refit::${s}::valRmse`])).join(" | ")} |`);
  // Cross-period scoring: the fits' RMSE on each declared held-out split (all metrics are in the KB).
  const heldOut = new Set<string>();
  for (const key of Object.keys(m)) {
    const parts = key.split("::");
    if (parts.length === 5 && parts[0] === "refit" && parts[2] === "on" && parts[4] === "rmse"
        && refitSplits.includes(parts[1]!)) heldOut.add(parts[3]!);
  }
  for (const h of [...heldOut].sort()) {
    out.push(`| RMSE on ${h} | ${refitSplits.map((s) => fmt(m[`refit::${s}::on::${h}::rmse`])).join(" | ")} |`);
  }
  const comparison = Object.entries(m).filter(([k]) => /^valRefit[A-Z_]/.test(k));
  if (comparison.length) out.push(`Comparison of the fits (problem-defined): ${comparison.map(([k, v]) => `${k} = ${fmt(v)}`).join(", ")}`);
  return out;
}
