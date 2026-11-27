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
const ids = [...new Set(prompt.match(/\b[a-z0-9_]+-s\d{3}\b/g) || [])].sort();

if (first.startsWith("# Review the work so far")) {
  // Selection call: keep the description, build on the newest version.
  process.stdout.write("### DESCRIPTION\nThe dataset as described.\n\n### SELECTION\nBuild on the newest version.\n\n" +
    "### CHANGE\nreplace_mechanism: hold the last frame.\n\n### PARENT\n" + (ids[ids.length - 1] || "none") + "\n");
} else if (first.startsWith("# Write the summary for") || first.startsWith("# Record what was tried")) {
  // Write-up call.
  fs.writeFileSync("reply.md", "The program holds the last input frame for every step.\n\n" +
    "STRUCTURE: family=persistence; scheme=copy; state=all fields; terms=last frame; mechanistic=no\n" +
    "MODEL-KIND: replace_mechanism\nDECLARATION: accurate - the block names the copy\n");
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
