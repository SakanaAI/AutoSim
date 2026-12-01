// Human-readable output of `simulation best`, `simulation show` and `analysis ls`.
//
// The three commands print JSON with `--json`, and always inside an agent call (the shim marks the
// environment with `AUTOSIM_INTERNAL_AGENT_SHIM=1`): the agent tools keep the record format the
// prompts describe. A person at a terminal gets the text below: the main fields as aligned lines, the
// program as code, the values its `fit()` found, and the paths of the attempt's program and write-up in
// the run bundle beside the KB.

import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";

import { fittedOf, perChannel, perChannelText, type Fitted } from "../../loop/runSummary.js";
import { formatHeldOutTest, readRecordedHeldOutTest } from "../../loop/heldOutTest.js";
import type { Analysis, Simulation } from "../../protocol/records.js";

/** True when the command prints JSON: `--json`, or an agent call. */
export function wantsJson(json: boolean | undefined): boolean {
  return json === true || process.env.AUTOSIM_INTERNAL_AGENT_SHIM === "1";
}

/** What the run bundle beside a KB records about a dataset and its simulations, read from
 *  `trace.jsonl`. Empty when the KB has no bundle (a KB outside a run directory). */
interface BundleFacts {
  /** The persistence control's validation RMSE of the dataset (the last one the trace records). */
  persistenceValRmse?: number;
  /** The same per scored channel, keyed by field name. */
  persistenceValRmsePerChannel?: Record<string, number>;
  /** The attempt directory that stored each admitted simulation. */
  attemptOf: Map<string, string>;
  /** The values each admitted simulation's `fit()` found (`parameters()`, else the `fit()` return). */
  fittedOf: Map<string, Fitted>;
}

/** Read the facts of `datasetId` from the `trace.jsonl` next to `kbPath`. Unreadable lines are
 *  skipped: the text output is a view, and the JSON output stays the record. */
export function bundleFacts(kbPath: string, datasetId: string): BundleFacts {
  const facts: BundleFacts = { attemptOf: new Map(), fittedOf: new Map() };
  const trace = join(dirname(kbPath), "trace.jsonl");
  if (!existsSync(trace)) return facts;
  let text: string;
  try { text = readFileSync(trace, "utf8"); } catch { return facts; }
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    let e: {
      datasetId?: unknown; simulationId?: unknown; attemptId?: unknown;
      eval?: {
        controlPersistenceValRmse?: unknown; controlPersistenceValRmsePerChannel?: unknown;
        fitParameters?: unknown; fitReturn?: unknown;
      };
      decision?: { admitted?: unknown };
    };
    try { e = JSON.parse(line); } catch { continue; }
    if (e.datasetId !== datasetId) continue;
    const p = e.eval?.controlPersistenceValRmse;
    if (typeof p === "number" && Number.isFinite(p)) facts.persistenceValRmse = p;
    const pc = e.eval?.controlPersistenceValRmsePerChannel;
    if (pc && typeof pc === "object") facts.persistenceValRmsePerChannel = pc as Record<string, number>;
    if (e.decision?.admitted === true && typeof e.simulationId === "string" && typeof e.attemptId === "string") {
      facts.attemptOf.set(e.simulationId, e.attemptId);
      const fitted = fittedOf(e.eval);
      if (fitted) facts.fittedOf.set(e.simulationId, fitted);
    }
  }
  return facts;
}

/** A metric value with four significant digits, exponent form below 1e-3 and from 1e4. */
export function formatNumber(v: unknown): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "n/a";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e4)) return v.toExponential(3);
  return String(Number(v.toPrecision(4)));
}

const EXTENSION: Record<string, string> = { python: "py", julia: "jl" };

/** Aligned `label  value` lines; rows without a value are left out. */
function rows(entries: Array<[string, string | undefined]>): string[] {
  const kept = entries.filter((e): e is [string, string] => e[1] !== undefined && e[1] !== "");
  const width = Math.max(0, ...kept.map(([label]) => label.length));
  return kept.map(([label, value]) => `${label.padEnd(width)}  ${value}`);
}

/** The text of one simulation: the main fields, the bundle paths when the KB has a bundle, the
 *  write-up and, with `code`, the program. */
export function simulationText(
  kbPath: string,
  sim: Simulation,
  o: { parents?: string[]; children?: string[]; code?: boolean } = {},
): string {
  const facts = bundleFacts(kbPath, sim.datasetId);
  const m = sim.metrics;
  const attempt = facts.attemptOf.get(sim.id);
  const attemptDir = attempt ? join(dirname(kbPath), "attempts", attempt) : undefined;
  const program = attemptDir ? join(attemptDir, `candidate.${EXTENSION[sim.language] ?? sim.language}`) : undefined;
  const writeUp = attemptDir && existsSync(join(attemptDir, "reply_summary.md"))
    ? join(attemptDir, "reply_summary.md") : undefined;
  const persistence = facts.persistenceValRmse !== undefined
    ? ` (persistence ${formatNumber(facts.persistenceValRmse)})` : "";
  const channels = perChannel(Object.fromEntries(Object.entries(m)
    .filter((e): e is [string, number] => e[0].startsWith("valRmsePerChannel::") && typeof e[1] === "number")
    .map(([k, v]) => [k.slice("valRmsePerChannel::".length), v])), facts.persistenceValRmsePerChannel);
  const fitted = facts.fittedOf.get(sim.id);
  const heldOut = readRecordedHeldOutTest(sim);
  const testLine = heldOut
    ? formatHeldOutTest(heldOut, formatNumber)
    : (m.testRmse !== undefined ? formatNumber(m.testRmse) : undefined);
  const lines = rows([
    ["simulation", sim.id],
    ["dataset", sim.datasetId],
    ["tier", sim.mcTier],
    ["val RMSE", m.valRmse !== undefined ? `${formatNumber(m.valRmse)}${persistence}` : undefined],
    ["per channel", channels.length ? perChannelText(channels) : undefined],
    ["train RMSE", m.trainRmse !== undefined ? formatNumber(m.trainRmse) : undefined],
    ["test RMSE", testLine],
    ["tags", sim.tags.length ? sim.tags.join(", ") : undefined],
    ["parents", o.parents?.length ? o.parents.join(", ") : o.parents ? "none" : undefined],
    ["children", o.children?.length ? o.children.join(", ") : o.children ? "none" : undefined],
    ["fitted", fitted ? `${fitted.source}: ${fitted.text}` : undefined],
    ["program", program],
    ["write-up", writeUp],
  ]);
  const out = [...lines];
  if (sim.notes.trim()) out.push("", sim.notes.trim());
  if (o.code) out.push("", `--- program (${sim.language}) ---`, sim.runCode.replace(/\s+$/, ""), "---");
  out.push("", "All metrics: add --json.");
  return out.join("\n") + "\n";
}

/** The text of `simulation best` when the dataset has no simulation. */
export function noBestText(datasetId: string): string {
  return `no simulation for dataset ${datasetId}\n`;
}

/** The informative text of an analysis: the agent's hypothesis, else the evaluator's diagnostics,
 *  else the findings line. */
function analysisSummary(a: Analysis): string {
  const text = a.hypothesis.trim() || a.diagnostics.trim() || a.findings.trim();
  const flat = text.replace(/\s+/g, " ");
  return flat.length > 160 ? `${flat.slice(0, 157)}...` : flat;
}

/** One line per analysis: id, simulation it produced (or `rejected`), failure mode, summary text. */
export function analysesText(analyses: readonly Analysis[]): string {
  if (analyses.length === 0) return "no analyses\n";
  const cols = analyses.map((a) => [
    a.id, a.producedSimulationId ?? "rejected", a.failureMode, analysisSummary(a),
  ] as const);
  const width = (i: 0 | 1 | 2) => Math.max(...cols.map((c) => c[i].length));
  const [w0, w1, w2] = [width(0), width(1), width(2)];
  const lines = cols.map((c) => `${c[0].padEnd(w0)}  ${c[1].padEnd(w1)}  ${c[2].padEnd(w2)}  ${c[3]}`.trimEnd());
  return [...lines, "", "Full records: add --json."].join("\n") + "\n";
}
