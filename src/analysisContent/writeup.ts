// The analysis content written by the write-up call: the math-to-code mapping of an admitted
// attempt and the discoveries text of the run when it is due.
//
// The write-up call already reads the candidate's source; when analysis content is enabled, its
// prompt also carries the problem, the parent's mapping and the mapping format
// (`writeupMappingLines` in `prompts.ts`), and its reply ends with a `### MATH-TO-CODE MAPPING`
// section. The section is taken off the reply before the write-up is parsed
// (`splitMappingSection`), so the write-up's own checks and its repair round are unchanged. The
// loop hands the section to a `WriteupMappings` store; the after-iteration content pass checks it
// like a reply of the separate mapping call and stores it in the same files. In merged mode (the
// default in-run path), the run makes no separate content call: a version whose section is missing
// or invalid is recorded as failed and `autosim analyze` can backfill it later.
//
// In merged mode the same call also writes the discoveries text of the run when the schedule says
// it is due (`discoveriesTask`): its prompt holds the facts of the run with this attempt added,
// and its reply has a `### DISCOVERIES OF THE RUN` section and a `### PLAIN SUMMARY OF THE SEARCH`
// section, taken off the reply like the mapping section and checked by the content pass like a
// reply of the separate call.

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

import type { KB } from "../kb/store.js";
import { hasFiniteRollout } from "../selection/finiteRollout.js";
import { CONTENT_DIR, DISCOVERIES_FILE, MAPPINGS_DIR, checkStoredMapping, type DiscoveriesWhen, type Mapping } from "./format.js";
import {
  collectRunFacts, flattenFitParameters, agentVisibleMetric, shortLabel, type RunFacts, type VersionFacts,
} from "./facts.js";
import { WRITEUP_DISCOVERIES_HEADING, WRITEUP_MAPPING_HEADING, type DiscoveriesInput } from "./prompts.js";

/** A heading line of the mapping section: `### MATH-TO-CODE MAPPING`, up to four `#`, any case,
 *  spaces, `_` or `-` between the words, an optional colon. */
const HEADING = /^[ \t]*#{0,4}[ \t]*MATH[\s_-]*TO[\s_-]*CODE[\s_-]*MAPPING[ \t]*:?[ \t]*$/im;
/** A line that ends the section when it has no code fence: another heading, or a closing line the
 *  write-up asks for (the behavior line, the direction verdict). */
const SECTION_END = /^[ \t]*(?:#{1,4}[ \t]*\S|[>*`]*(?:BEHAVIOR|DIRECTION|TARGET)[ \t*`]*:)/im;

/** Take the mapping section off a write-up reply. `mapping` is the section's body (the fenced JSON
 *  object as written), null when the reply has no such heading. `rest` is the reply without the
 *  section, which the write-up parser reads as it reads a reply without the option. */
export function splitMappingSection(text: string): { rest: string; mapping: string | null } {
  const heading = HEADING.exec(text);
  if (!heading) return { rest: text, mapping: null };
  const start = heading.index;
  const bodyStart = start + heading[0].length;
  const after = text.slice(bodyStart);
  let bodyEnd: number;
  // A fenced body ends with its closing fence; anything after it is the rest of the reply.
  const open = /^\s*(`{3,}|~{3,})[^\n]*\n/.exec(after);
  if (open) {
    const fence = open[1]!;
    const close = new RegExp(`^[ \\t]*${fence[0] === "`" ? "`" : "~"}{${fence.length},}[ \\t]*$`, "m");
    const tail = after.slice(open[0].length);
    const closing = close.exec(tail);
    bodyEnd = closing ? bodyStart + open[0].length + closing.index + closing[0].length : text.length;
  } else {
    const end = SECTION_END.exec(after);
    bodyEnd = end ? bodyStart + end.index : text.length;
  }
  const mapping = text.slice(bodyStart, bodyEnd).trim();
  const rest = `${text.slice(0, start).trimEnd()}\n\n${text.slice(bodyEnd).trimStart()}`.trim();
  return { rest, mapping: mapping.length > 0 ? mapping : null };
}

/** A heading line of the discoveries section: `### DISCOVERIES OF THE RUN`, up to four `#`, any
 *  case, an optional colon. */
const DISCOVERIES_HEADING = /^[ \t]*#{0,4}[ \t]*DISCOVERIES[ \t]+OF[ \t]+THE[ \t]+RUN[ \t]*:?[ \t]*$/im;

/** Take the discoveries section off an analysis-call reply. The section has no heading inside it:
 *  it ends at the next heading, at a closing line (BEHAVIOR, DIRECTION), or at the end of the
 *  reply. `discoveries` is null when the reply has no such heading or the section is empty. */
export function splitDiscoveriesSection(text: string): { rest: string; discoveries: string | null } {
  const heading = DISCOVERIES_HEADING.exec(text);
  if (!heading) return { rest: text, discoveries: null };
  const start = heading.index;
  const bodyStart = start + heading[0].length;
  const after = text.slice(bodyStart);
  const end = SECTION_END.exec(after);
  const bodyEnd = end ? bodyStart + end.index : text.length;
  const body = text.slice(bodyStart, bodyEnd).trim();
  const rest = `${text.slice(0, start).trimEnd()}\n\n${text.slice(bodyEnd).trimStart()}`.trim();
  return { rest, discoveries: body.length > 0 ? body : null };
}

/** A heading line of the plain summary section: `### PLAIN SUMMARY OF THE SEARCH`, up to four `#`,
 *  any case, `OF THE SEARCH` optional, an optional colon. */
const PLAIN_SUMMARY_HEADING_LINE = /^[ \t]*#{0,4}[ \t]*PLAIN[ \t]+SUMMARY(?:[ \t]+OF[ \t]+THE[ \t]+SEARCH)?[ \t]*:?[ \t]*$/im;

/** Take the plain summary section off a reply (the write-up reply, or the reply of the separate
 *  discoveries call). The section ends at the next heading, at a closing line (BEHAVIOR,
 *  DIRECTION), or at the end of the reply. `plainSummary` is null when the reply has no such
 *  heading or the section is empty. */
export function splitPlainSummarySection(text: string): { rest: string; plainSummary: string | null } {
  const heading = PLAIN_SUMMARY_HEADING_LINE.exec(text);
  if (!heading) return { rest: text, plainSummary: null };
  const start = heading.index;
  const bodyStart = start + heading[0].length;
  const after = text.slice(bodyStart);
  const end = SECTION_END.exec(after);
  const bodyEnd = end ? bodyStart + end.index : text.length;
  const body = text.slice(bodyStart, bodyEnd).trim();
  const rest = `${text.slice(0, start).trimEnd()}\n\n${text.slice(bodyEnd).trimStart()}`.trim();
  return { rest, plainSummary: body.length > 0 ? body : null };
}

/** The reply without its content sections (mapping, discoveries and plain summary), as the
 *  write-up parser reads it, and the three sections. */
export function splitContentSections(text: string): {
  rest: string; mapping: string | null; discoveries: string | null; plainSummary: string | null;
} {
  const p = splitPlainSummarySection(text);
  const d = splitDiscoveriesSection(p.rest);
  const m = splitMappingSection(d.rest);
  return { rest: m.rest, mapping: m.mapping, discoveries: d.discoveries, plainSummary: p.plainSummary };
}

/** The attempt whose analysis call is about to run, as the discoveries facts need it. Ids and text
 *  are real (not aliased); metrics are the evaluation's. */
export interface CurrentAttempt {
  simulationId: string;
  attemptId: string;
  datasetId: string;
  iteration: number;
  admitted: boolean;
  tier: string;
  message: string;
  /** The lineage parent of the attempt (its declared parent on a rejection). */
  parentId: string | null;
  language: string;
  source: string;
  metrics: Record<string, unknown>;
  /** The evaluation's `finite`: false when a validation case went non-finite and was scored on its
   *  finite leading steps. Absent reads as finite. Used only to rank the attempt against the stored
   *  best version by the rule of `kb.bestSimulation`. */
  finite?: boolean;
  change: string;
  hypothesis: string;
  fitParameters: unknown;
  fitText: string;
}

/** The discoveries task of an analysis call: the facts with this attempt, and the best versions. */
export type WriteupDiscoveriesTask = Omit<DiscoveriesInput, "withMapping">;

/** What the loop hands over after an analysis call that was given the discoveries task. */
export interface WriteupDiscoveriesOutcome {
  attemptId: string;
  iteration: number;
  /** The section's body, de-aliased; null when the reply had none or the call failed. */
  text: string | null;
  /** The body of the reply's plain summary section; null or absent when the reply had none. */
  plainSummary?: string | null;
  failure?: string;
  prompt: string;
  attempts: number;
}

const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

/** The facts of the run with the current attempt added: an admitted attempt as a version (it is not
 *  in the KB yet when its analysis call runs), a rejected one as a rejected attempt (not in the
 *  trace yet). */
export function factsWithAttempt(facts: RunFacts, a: CurrentAttempt): RunFacts {
  const single = new Set([...facts.versions.map((v) => v.datasetId), ...facts.rejected.map((r) => r.datasetId), a.datasetId]).size <= 1;
  const label = shortLabel(a.simulationId, single);
  if (!a.admitted) {
    return {
      ...facts,
      rejected: [...facts.rejected, {
        simulationId: a.simulationId, label, datasetId: a.datasetId, iteration: a.iteration,
        parentIds: a.parentId ? [a.parentId] : [], tier: a.tier, message: a.message, summary: "",
      }],
    };
  }
  const metrics = Object.fromEntries(
    Object.entries(a.metrics).filter(([k, v]) => finite(v) && agentVisibleMetric(k)),
  ) as Record<string, number>;
  const objective = finite(metrics.objectiveScore) ? metrics.objectiveScore : finite(metrics.valRmse) ? metrics.valRmse : null;
  const version: VersionFacts = {
    id: a.simulationId, label, datasetId: a.datasetId, language: a.language, source: a.source,
    parentId: a.parentId,
    parentLabel: a.parentId ? (facts.versions.find((v) => v.id === a.parentId)?.label ?? shortLabel(a.parentId, single)) : null,
    createdAt: new Date().toISOString(), status: "active", iteration: a.iteration, attemptId: a.attemptId,
    metrics, objective, summary: "", change: a.change, hypothesis: a.hypothesis,
    fit: { parameters: flattenFitParameters(a.fitParameters), text: a.fitText },
  };
  const objectiveKey = facts.objectiveKey === "objectiveScore" || finite(metrics.objectiveScore) ? "objectiveScore" : "valRmse";
  return { ...facts, versions: [...facts.versions, version], objectiveKey };
}

/** What the loop hands over for one admitted version. Text is de-aliased (real ids). */
export interface WriteupMappingOutcome {
  simulationId: string;
  attemptId: string;
  iteration: number;
  /** The mapping section of the reply, null when the reply had none or the call failed. */
  text: string | null;
  /** Why there is no text (the write-up call failed, or its reply had no mapping section). */
  failure?: string;
  /** The write-up prompt as sent (alias space), kept with the mapping's call record. */
  prompt: string;
  /** Provider attempts of the write-up call (2 when its repair round fired). */
  attempts: number;
}

/** The parts of the write-up mapping task that come from the knowledge base and the bundle. */
export interface WriteupMappingInputs {
  /** The problem statement (null when absent) and the predicted channels. */
  dataset: { description: string | null; fieldNames: string[] };
  /** The parent's stored mapping when it is valid for the parent's current source, else null. */
  parentMapping: Mapping | null;
  /** The version's label as the separate mapping call names it. */
  versionLabel: string;
}

/** The loop's side of the write-up content hand-over: the inputs of a write-up's mapping task,
 *  and the hand-over of the reply's sections. */
export interface WriteupMappingPort {
  inputs(request: { simulationId: string; datasetId: string; parentId: string | null }): WriteupMappingInputs;
  accept(outcome: WriteupMappingOutcome): void;
  /** The discoveries task of this attempt's analysis call when the text is due, else null. `final`:
   *  the attempt is the last iteration of its dataset. Absent: the call is never asked for the
   *  discoveries text. */
  discoveriesTask?(attempt: CurrentAttempt, o: { final: boolean }): WriteupDiscoveriesTask | null;
  acceptDiscoveries?(outcome: WriteupDiscoveriesOutcome): void;
}

/** What the store needs to decide when the discoveries text is due and to build its facts. */
export interface MergedContentConfig {
  runKey: string;
  discoveriesWhen: DiscoveriesWhen;
  /** The content state's record of the last written text (`generate.ts`). */
  readState: () => { discoveriesAt?: { versions: string[]; best: string[] } };
  /** The limits the discoveries text states (`discoveriesLimits` in `generate.ts`). */
  limits: (facts: RunFacts) => string[];
  /** New admitted versions after which the `best-change` schedule rewrites the text. */
  everyAdmitted: number;
}

/** The sections handed over since the last content pass, keyed by version id. */
export class WriteupMappings implements WriteupMappingPort {
  private readonly pending = new Map<string, WriteupMappingOutcome>();
  private pendingDiscoveries: WriteupDiscoveriesOutcome | null = null;
  /** Present in merged write-up mode: the store then also gives the discoveries task. */
  readonly discoveriesTask?: (attempt: CurrentAttempt, o: { final: boolean }) => WriteupDiscoveriesTask | null;

  /** `singleDataset`: the run searches one dataset, so labels drop the dataset name (`V4`).
   *  `merged`: when present, also emits discoveries tasks into the write-up call. */
  constructor(
    private readonly kb: KB, private readonly bundleDir: string, private readonly singleDataset: boolean,
    private readonly merged?: MergedContentConfig,
  ) {
    if (merged) this.discoveriesTask = (attempt, o) => this.dueTask(attempt, o.final);
  }

  acceptDiscoveries(outcome: WriteupDiscoveriesOutcome): void {
    this.pendingDiscoveries = outcome;
  }

  /** The discoveries section handed over since the last call, null when none; cleared afterwards. */
  takeDiscoveries(): WriteupDiscoveriesOutcome | null {
    const out = this.pendingDiscoveries;
    this.pendingDiscoveries = null;
    return out;
  }

  /** The discoveries task when the text is due: every attempt under `every` (each attempt changes
   *  the facts); under `best-change` the first time, when the best version changes, after
   *  `everyAdmitted` new versions, and at the last iteration of a dataset. */
  private dueTask(attempt: CurrentAttempt, final: boolean): WriteupDiscoveriesTask | null {
    const m = this.merged!;
    const facts = factsWithAttempt(collectRunFacts(this.kb, this.bundleDir, { runKey: m.runKey }), attempt);
    if (facts.versions.length === 0) return null;
    const bestIds = facts.datasets.map((d) => d.id).flatMap((datasetId) => {
      const stored = this.kb.bestSimulation(datasetId);
      if (datasetId !== attempt.datasetId || !attempt.admitted) return stored ? [stored.id] : [];
      const mine = facts.versions.find((v) => v.id === attempt.simulationId)?.objective ?? null;
      const theirs = stored ? (facts.versions.find((v) => v.id === stored.id)?.objective ?? null) : null;
      // As in `kb.bestSimulation`: a version whose validation rollout stayed finite ranks before one
      // that went non-finite, whatever their objectives.
      if (stored && attempt.finite !== false && !hasFiniteRollout(stored.metrics)) return [attempt.simulationId];
      if (stored && attempt.finite === false && hasFiniteRollout(stored.metrics)) return [stored.id];
      if (!stored || (mine !== null && (theirs === null || mine < theirs))) return [attempt.simulationId];
      return [stored.id];
    }).filter((id) => facts.versions.some((v) => v.id === id));
    if (m.discoveriesWhen === "best-change" && !final) {
      const at = m.readState().discoveriesAt;
      const written = existsSync(join(this.bundleDir, CONTENT_DIR, DISCOVERIES_FILE));
      if (written && at) {
        const described = new Set(at.versions);
        const changed = JSON.stringify(at.best) !== JSON.stringify(bestIds)
          || facts.versions.filter((v) => !described.has(v.id)).length >= m.everyAdmitted;
        if (!changed) return null;
      }
    }
    const mappings = new Map<string, Mapping>();
    for (const id of bestIds.flatMap((id) => [id, facts.versions.find((v) => v.id === id)?.parentId ?? null])) {
      if (!id || mappings.has(id)) continue;
      const stored = this.storedMapping(id);
      if (stored) mappings.set(id, stored);
    }
    return {
      facts, bestIds, mappings, limits: m.limits(facts),
      ...(m.discoveriesWhen === "best-change" ? { schedule: "best-change" as const } : {}),
    };
  }

  inputs(request: { simulationId: string; datasetId: string; parentId: string | null }): WriteupMappingInputs {
    const dataset = this.kb.getDataset(request.datasetId);
    return {
      dataset: { description: dataset?.description ?? null, fieldNames: dataset?.fieldNames ?? [] },
      parentMapping: request.parentId ? this.storedMapping(request.parentId) : null,
      versionLabel: shortLabel(request.simulationId, this.singleDataset),
    };
  }

  accept(outcome: WriteupMappingOutcome): void {
    this.pending.set(outcome.simulationId, outcome);
  }

  /** The sections handed over since the last call; the store is empty afterwards. */
  take(): Map<string, WriteupMappingOutcome> {
    const out = new Map(this.pending);
    this.pending.clear();
    return out;
  }

  private storedMapping(versionId: string): Mapping | null {
    const path = join(this.bundleDir, CONTENT_DIR, MAPPINGS_DIR, `${versionId}.json`);
    const source = this.kb.getSimulation(versionId)?.runCode;
    if (!existsSync(path) || source === undefined) return null;
    try {
      const stored = JSON.parse(readFileSync(path, "utf8")) as Mapping;
      return checkStoredMapping(stored, source).length === 0 ? stored : null;
    } catch {
      return null;
    }
  }
}

export { WRITEUP_DISCOVERIES_HEADING, WRITEUP_MAPPING_HEADING };
