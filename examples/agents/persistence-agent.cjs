#!/usr/bin/env node
// A scripted agent for runs without a coding agent: it answers every call of an AutoSim iteration
// with a fixed reply and writes the persistence program (each step repeats the last input frame).
// A run with it exercises the evaluator, the admission gate and the run bundle on a real problem
// without a model; every version it writes scores as the persistence control does.
//
//   autosim run --app autosim --datasets <id> --agent ./agents/persistence-agent.cjs --iterations 2 --kb ../runs/check/kb.sqlite
//
// AutoSim gives the prompt on stdin and reads the reply from stdout or from the files the agent
// writes in its working directory: `simulation.py`, and, when the prompt asks for them, the
// declaration `candidate.json` and the evidence `proposal.json` of the modification call; `reply.md`
// for the write-up call.
const fs = require("fs");

const prompt = fs.readFileSync(0, "utf8");
const first = prompt.trim().split("\n")[0] || "";
// Version ids are `<dataset>-v<n>` (`<dataset>-s<nnn>` in runs made before that form), in numeric order.
const versionNumber = (id) => Number(/-[sv](\d+)$/.exec(id)[1]);
const ids = [...new Set(prompt.match(/\b[a-z0-9_]+-[sv]\d+\b/g) || [])].sort((a, b) => versionNumber(a) - versionNumber(b));

function mappingJson(text) {
  const m = /\((\d+) lines, numbered from 1\)/.exec(text);
  const end = Math.max(1, m ? parseInt(m[1], 10) : 4);
  return JSON.stringify({
    overview: "Repeats the final frame of the input window across every forecast step.",
    symbols: [{ symbol: "u_n", meaning: "state at forecast step n", unit: "1" }],
    entries: [{
      term: "persistence update",
      category: "numerical scheme",
      equation: "u_{n+1} = u_0",
      description: "Copies the last observed input frame without modifying the state.",
      lines: [[1, end]],
    }],
    parameters: [],
  }, null, 2);
}

function discoveriesBody(text) {
  const bestMatch = /Best versions? by the run's selection:\s*`([^`]+)`/.exec(text);
  const best = bestMatch ? bestMatch[1] : "V1";
  return (
    `The best admitted version so far is **${best}**, which repeats the final input frame across the forecast horizon. ` +
    `Every evaluated attempt from this scripted persistence agent applies the same constant-state update rule without fitting free parameters. ` +
    `No candidate improved over the persistence baseline because the scripted agent does not modify the dynamical model across iterations. ` +
    `Scores are validation metrics observed during selection; no held-out test result is reported here.`
  );
}

const PLAIN_SUMMARY = "The search looks for a short program that reproduces how the recorded fields change over time. " +
  "This scripted agent always proposes the same program, which keeps the last observed state unchanged, " +
  "so the search has found only that simple rule and no description of the underlying process. " +
  "A coding agent in its place would propose and refine models of the mechanism behind the data.";

if (first.startsWith("# Review the work so far")) {
  // Selection call: keep the description, build on the newest version.
  process.stdout.write("### DESCRIPTION\nThe dataset as described.\n\n### SELECTION\nBuild on the newest version.\n\n" +
    "### CHANGE\nreplace_mechanism: hold the last frame.\n\n### PARENT\n" + (ids[ids.length - 1] || "none") + "\n");
} else if (first.startsWith("# Math-to-code mapping of program version")) {
  fs.writeFileSync("reply.md", mappingJson(prompt) + "\n");
} else if (first.startsWith("# What the run has found so far")) {
  fs.writeFileSync("reply.md", `### What the run found\n\n${discoveriesBody(prompt)}\n\n### PLAIN SUMMARY OF THE SEARCH\n\n${PLAIN_SUMMARY}\n`);
} else if (first.startsWith("# Write the summary for") || first.startsWith("# Record what was tried")) {
  // Write-up call (plus optional analysis-content sections when requested).
  const parts = [
    "The program holds the last input frame for every step.\n\n" +
    "STRUCTURE: family=persistence; scheme=copy; state=all fields; terms=last frame; mechanistic=no\n" +
    "MODEL-KIND: replace_mechanism\nDECLARATION: accurate - the block names the copy",
  ];
  if (prompt.includes("### MATH-TO-CODE MAPPING")) {
    parts.push("### MATH-TO-CODE MAPPING\n```json\n" + mappingJson(prompt) + "\n```");
  }
  if (prompt.includes("### DISCOVERIES OF THE RUN")) {
    parts.push("### DISCOVERIES OF THE RUN\n\n" + discoveriesBody(prompt));
  }
  if (prompt.includes("### PLAIN SUMMARY OF THE SEARCH")) {
    parts.push("### PLAIN SUMMARY OF THE SEARCH\n\n" + PLAIN_SUMMARY);
  }
  fs.writeFileSync("reply.md", parts.join("\n\n") + "\n");
} else {
  // Modification call: the program, the candidate declaration and the proposal the prompt asks for.
  const parent = ids.length ? ids[ids.length - 1] : null;
  const observations = [...new Set(prompt.match(/\b[a-z0-9_]+-o-[0-9a-f]{8,}\b/g) || [])].sort().slice(0, 2);
  if (prompt.includes("candidate.json")) {
    fs.writeFileSync("candidate.json", JSON.stringify({ schema: "autosim.candidate-choice/v1", kind: "inline" }) + "\n");
  }
  if (prompt.includes("proposal.json")) {
    fs.writeFileSync("proposal.json", JSON.stringify({
      parentSimulationIds: parent ? [parent] : [],
      observationIds: observations.length ? observations : ["none"],
      hypothesis: "The field changes slowly, so the last input frame predicts the next frames.",
      change: "Repeat the last input frame for every step.",
      expectedChanges: { valRmse: "decrease" },
    }, null, 1) + "\n");
  }
  const header = parent && prompt.includes("proposal.json") ? `# PARENT: ${parent}\n` : "";
  fs.writeFileSync("simulation.py", header + "# MODEL-FAMILY: persistence\n# MODEL-SCHEME: copy\n# MODEL-STATE: all fields\n" +
    "# MODEL-TERMS: last frame\nimport numpy as np\n\n\ndef rollout(initial_window, scalars, dt, n_steps, static_fields=None):\n" +
    "    last = np.asarray(initial_window, dtype=np.float64)[-1]\n    return np.stack([last] * int(n_steps), axis=0)\n");
}
