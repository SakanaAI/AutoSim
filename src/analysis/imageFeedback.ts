// Image-feedback observability: what the framework STAGED for the agent, and whether the agent's own
// working log shows any sign of reading it.
//
// The framework renders per-channel PNGs into the agent's workdir and the prompt tells the agent to
// open them. That hand-off is one step removed from the model: delivery is a file plus an
// instruction, and completion depends on the provider having an image-capable read tool and choosing
// to use it. Nothing recorded whether that ever happened — so "vision feedback works" and "vision
// feedback is ignored" were equally unfalsifiable from a run's own artifacts.
//
// This module records both halves per attempt. `staged` is a fact the framework owns and knows
// exactly. The mention counts are a WEAK, best-effort witness over the agent's own log, and the
// naming here is deliberate: they are counts of the filename APPEARING, not proof of ingestion. A
// provider that echoes the prompt, lists its workdir, or reasons about the file in prose produces a
// mention without ever decoding a pixel.
//
// Two null-vs-zero distinctions carry the whole value of the record, and both are made explicit
// rather than left to the reader:
//   · `logAvailable: false` ⇒ the counts are UNKNOWABLE, not zero. A provider that writes no working
//     log (or whose log this build does not know the name of) must not read as "never opened".
//   · `logTruncated: true`  ⇒ a zero is a LOWER BOUND. Retained logs are head+tail capped, so a
//     mention in the omitted middle is invisible. Counting runs on the FULL file for exactly this
//     reason, but the flag records when the retained copy a reader is looking at is not the text the
//     counts were taken over.
//
// Purely observational: nothing here is a metric, reaches `Simulation.metrics`, or is read by the
// gate, selection, or any objective.

import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

/** The provider log of each attempt of the adapter (`adapters/headless.sh`):
 *  `<stem>.retry-NNN.log`, stem `codex`, `claude` or `headless`. The bundle keeps the same files
 *  under the attempt's `provider/` directory. */
const ATTEMPT_LOG = /^(codex|claude|headless)\.retry-(\d{3})\.log$/;

/** The provider logs of the workdir, the last attempt first (the attempt whose output the call used). */
function attemptLogs(workdir: string): string[] {
  let names: string[];
  try { names = readdirSync(workdir); } catch { return []; }
  return names.filter((n) => ATTEMPT_LOG.test(n))
    .sort((a, b) => Number(ATTEMPT_LOG.exec(b)![2]) - Number(ATTEMPT_LOG.exec(a)![2]));
}

/** Lines that mention a staged image AND look like a read/view/open of it. Still a heuristic — a
 *  provider is free to name its tools anything — so it is reported BESIDE the raw mention count,
 *  never instead of it. */
const READ_LIKE = /\b(view_image|read_image|image_read|video_understanding|video_view|get_metadata|sediment|view|read|open|cat|display|show|load|attach|imshow)\b/i;

export interface ImageFeedback {
  /** Image files the framework wrote into this attempt's workdir. Framework-owned fact, exact. */
  staged: string[];
  /** The subset the prompt explicitly instructed the agent to open. Framework-owned fact, exact. */
  instructed: string[];
  /** Was an agent working log found at all? FALSE means every count below is unknowable, not zero. */
  logAvailable: boolean;
  /** Was that log longer than the retained cap? TRUE means a zero count is a lower bound. */
  logTruncated: boolean;
  /** Per staged file: lines in the agent's own log that NAME it. A mention, not an ingestion. */
  logMentions: Record<string, number>;
  /** The subset of those lines that also look like a read/view/open call. Stronger, still a guess. */
  readLikeMentions: Record<string, number>;
}

/** Count, over the FULL (uncapped) log text, the lines naming each staged image. Reading the whole
 *  file rather than the retained copy is the point: the retained copy drops its middle, and a count
 *  taken over it would silently under-report. The text is counted and discarded, never returned. */
export function collectImageFeedback(
  workdir: string,
  staged: string[],
  instructed: string[],
  transform: (text: string) => string = (text) => text,
  retainedCap = Number.POSITIVE_INFINITY,
): ImageFeedback {
  const base: ImageFeedback = {
    staged: [...staged],
    instructed: [...instructed],
    logAvailable: false,
    logTruncated: false,
    logMentions: {},
    readLikeMentions: {},
  };
  for (const name of staged) {
    base.logMentions[name] = 0;
    base.readLikeMentions[name] = 0;
  }
  if (staged.length === 0) return base;

  let text: string | null = null;
  for (const name of attemptLogs(workdir)) {
    const path = join(workdir, name);
    try {
      text = transform(readFileSync(path, "utf8"));
      break;
    } catch {
      // Unreadable is not empty. Keep looking; if nothing reads, logAvailable stays false and the
      // zeros above are correctly labelled unknowable.
    }
  }
  if (text === null) return base;

  base.logAvailable = true;
  base.logTruncated = text.length > retainedCap;
  for (const line of text.split("\n")) {
    for (const name of staged) {
      if (!line.includes(name)) continue;
      base.logMentions[name] = (base.logMentions[name] ?? 0) + 1;
      if (READ_LIKE.test(line)) {
        base.readLikeMentions[name] = (base.readLikeMentions[name] ?? 0) + 1;
      }
    }
  }
  return base;
}
