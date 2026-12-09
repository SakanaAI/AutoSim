/**
 * Snapshot of what the agent receives in a run with the release defaults: the prompts of the three
 * calls of three iterations on the hermetic `rotation` dataset, and the skill tree of the run, as
 * the run bundle stores them. A change to a default, a prompt builder or the skill text shows up
 * here as a diff of readable text.
 *
 * The run uses every default except two test seams: the stub evaluator (`--eval stub`, so the
 * numbers in the prompts need no data plane) and a fixed agent on PATH. The library probes are
 * pinned (`AUTOSIM_TEST_PROBE_ANSWERS`) and the agent sandbox is off, so the text does not depend on the
 * machine.
 *
 * After an intended change, record the new text and review the diff:
 *   AUTOSIM_TEST_UPDATE_PROMPT_SNAPSHOT=1 npx vitest run src/loop/releasePrompts.test.ts
 */
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, describe, expect, it, vi } from "vitest";

import { runCommand } from "../cli/commands/run.js";
import { WRITE_PROPOSAL_SH, rotationSeed } from "../fixtures/workbenchRun.js";

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
const SNAPSHOT = join(REPO, "src", "fixtures", "release-prompts");
const UPDATE = process.env.AUTOSIM_TEST_UPDATE_PROMPT_SNAPSHOT === "1";

const PROBE_ANSWERS = {
  libraries: JSON.stringify({ available: ["numpy", "scipy"] }) + "\n",
  "julia-libraries": JSON.stringify({ julia: { available: [], unavailable: [], symbols: {}, error: "not probed in the prompt snapshot" } }) + "\n",
};

const root = mkdtempSync(join(tmpdir(), "release-prompts-"));
const saved = { path: process.env.PATH, sandbox: process.env.AUTOSIM_AGENT_SANDBOX, answers: process.env.AUTOSIM_TEST_PROBE_ANSWERS };

afterAll(() => {
  for (const [k, v] of [["PATH", saved.path], ["AUTOSIM_AGENT_SANDBOX", saved.sandbox], ["AUTOSIM_TEST_PROBE_ANSWERS", saved.answers]] as const) {
    if (v === undefined) delete process.env[k]; else process.env[k] = v;
  }
  vi.restoreAllMocks();
  rmSync(root, { recursive: true, force: true });
});

/** A fixed agent: the modification call writes a proposal and a program that repeats the last
 *  frame; the selection call builds on the newest version; the write-up states one sentence. */
function installAgent(bin: string): void {
  mkdirSync(bin, { recursive: true });
  writeFileSync(join(bin, "release-agent"), [
    "#!/bin/sh",
    'kind="${AUTOSIM_INTERNAL_AGENT_CALL:-generation}"',
    'case "$kind" in',
    "  selection)",
    '    parent=$(grep -oE "[a-z0-9_]+-[sv][0-9]+" PROMPT.md | sort -V -u | tail -n 1)',
    "    printf '### DESCRIPTION\\nA field rotated by a fixed angle per step.\\n\\n### SELECTION\\nBuild on the newest version.\\n\\n### PARENT\\n%s\\n' \"${parent:-none}\" > reply.md; cat reply.md ;;",
    "  summary) printf 'The program repeats the last frame.\\n' > reply.md; cat reply.md ;;",
    "  *)",
    ...WRITE_PROPOSAL_SH.map((l) => `    ${l}`),
    "    printf 'import numpy as np\\n\\ndef rollout(w, s, dt, n):\\n    return np.repeat(np.asarray(w)[-1:], n, axis=0)\\n' > simulation.py ;;",
    "esac",
  ].join("\n") + "\n");
  chmodSync(join(bin, "release-agent"), 0o755);
}

// The observation profile in the modification prompt comes from the real data plane: its spectral
// numbers differ between platforms in the last digits (FFT rounding), and its image digest and size
// with the plotting library, which also changes the content-addressed observation id. Floats are
// compared at 12 significant digits; the image digest, size and the id are placeholders.
const OBSERVATION_ID = /\b([a-z0-9_]+)-o-[0-9a-f]{16}\b/g;
const IMAGE_DIGEST = /"sha256":"[0-9a-f]{64}","bytes":\d+/g;
const LONG_FLOAT = /-?\d+\.\d{13,}(?:e-?\d+)?|-?\d\.\d+e-\d+/g;
const roundFloat = (x: string): string => String(Number(Number(x).toPrecision(12)));
const UUID = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/g;
const TIMESTAMP = /\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?/g;
const MKDTEMP = /\/(sa|autosim-[A-Za-z0-9_]+)-[A-Za-z0-9]{6}(?=\/)/g;

function normalize(text: string): string {
  let t = text.split(root).join("<tmp>").split(REPO).join("<repo>");
  const py = process.env.AUTOSIM_EVAL_PYTHON;
  if (py) t = t.split(py).join("<python>");
  return t.replace(UUID, "<uuid>").replace(TIMESTAMP, "<ts>").replace(MKDTEMP, "/$1-<rand>")
    .replace(OBSERVATION_ID, "$1-o-<id>").replace(IMAGE_DIGEST, '"sha256":"<sha256>","bytes":<bytes>')
    .replace(LONG_FLOAT, roundFloat);
}

function filesUnder(dir: string): string[] {
  if (!existsSync(dir)) return [];
  return readdirSync(dir, { withFileTypes: true }).flatMap((e) =>
    e.isDirectory() ? filesUnder(join(dir, e.name)) : [join(dir, e.name)]).sort();
}

/** The snapshot files of one run: per attempt in trace order, the selection, modification and
 *  write-up prompts; then every file of the skill tree. */
function collect(bundle: string): Map<string, string> {
  const out = new Map<string, string>();
  const trace = readFileSync(join(bundle, "trace.jsonl"), "utf8").trim().split("\n")
    .map((l) => JSON.parse(l) as { iteration: number; attemptId: string });
  for (const ev of trace) {
    const dir = join(bundle, "attempts", ev.attemptId);
    const it = String(ev.iteration).padStart(2, "0");
    for (const [file, name] of [["prompt_selection.md", "1-selection"], ["prompt.md", "2-modification"], ["prompt_summary.md", "3-writeup"]]) {
      if (existsSync(join(dir, file))) out.set(`iteration-${it}-${name}.md`, normalize(readFileSync(join(dir, file), "utf8")));
    }
  }
  for (const f of filesUnder(join(bundle, "skill"))) {
    out.set(join("skill", relative(join(bundle, "skill"), f)), normalize(readFileSync(f, "utf8")));
  }
  return out;
}

describe("prompts of a run with the release defaults", () => {
  it("match the recorded snapshot", async () => {
    const bin = join(root, "bin");
    installAgent(bin);
    const answers = join(root, "probe-answers.json");
    writeFileSync(answers, JSON.stringify(PROBE_ANSWERS));
    process.env.PATH = `${bin}:${saved.path ?? ""}`;
    process.env.AUTOSIM_AGENT_SANDBOX = "none";
    process.env.AUTOSIM_TEST_PROBE_ANSWERS = answers;
    vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    const seed = rotationSeed(root);
    const kb = join(root, "run", "kb.sqlite");
    mkdirSync(dirname(kb), { recursive: true });
    await runCommand({
      kb, datasets: "rotation", seed, agent: "release-agent", iterations: 3,
      eval: "stub", analysis: "agent", quiet: true,
    });
    const got = collect(dirname(kb));
    expect(got.size).toBeGreaterThan(6);
    if (UPDATE) {
      rmSync(SNAPSHOT, { recursive: true, force: true });
      for (const [name, text] of got) {
        mkdirSync(dirname(join(SNAPSHOT, name)), { recursive: true });
        writeFileSync(join(SNAPSHOT, name), text);
      }
    }
    const recorded = new Map(filesUnder(SNAPSHOT).map((f) => [relative(SNAPSHOT, f), readFileSync(f, "utf8")]));
    expect([...got.keys()].sort()).toEqual([...recorded.keys()].sort());
    for (const [name, text] of got) expect(text, name).toBe(recorded.get(name));
  }, 240_000);
});
