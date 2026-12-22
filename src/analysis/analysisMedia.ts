// Rollout video staging and prompt rendering for visual diagnosis (`--analysis-media video`).
//
// Each rendered comparison video places the original ground-truth data (`Data`), the candidate's
// `Simulation`, and `|error|` side by side over rollout steps. Staging them under `<workdir>/media/`
// with `media.txt` and `AUTOSIM_INTERNAL_AGENT_MEDIA` lets video-capable coding agents (such as
// Codex with `video_understanding`) inspect the trajectories directly.

import { copyFileSync, mkdirSync, writeFileSync } from "node:fs";
import { basename, extname, join } from "node:path";

/** Subdirectory inside a call's working directory holding staged comparison videos. */
export const MEDIA_DIR = "media";
/** Newline-separated list of staged absolute media paths inside the working directory. */
export const MEDIA_LIST_FILE = "media.txt";
/** Environment variable exported to the agent adapter naming `MEDIA_LIST_FILE`. */
export const MEDIA_ENV = "AUTOSIM_INTERNAL_AGENT_MEDIA";

export interface AnalysisMediaInput {
  kind: "video";
  files: string[];
  fps?: number;
}

/** Stable workdir-relative filenames for staged media files (`media/case-0.mp4`, ...). */
export function analysisMediaNames(files: readonly string[]): string[] {
  const seen = new Set<string>();
  return files.map((file, index) => {
    const ext = extname(file).toLowerCase() || ".mp4";
    const stem = basename(file, extname(file)) || `case-${index}`;
    const candidate = `${MEDIA_DIR}/${stem}${ext}`;
    const chosen = seen.has(candidate) ? `${MEDIA_DIR}/${stem}-${index}${ext}` : candidate;
    seen.add(chosen);
    return chosen;
  });
}

/** Copy rendered media files into `<workdir>/media/`, write `media.txt`, and return `{ listPath, names }`. */
export function stageAnalysisMedia(workdir: string, files: readonly string[]): { listPath: string; names: string[] } {
  mkdirSync(join(workdir, MEDIA_DIR), { recursive: true });
  const names = analysisMediaNames(files);
  files.forEach((src, index) => copyFileSync(src, join(workdir, names[index]!)));
  const listPath = join(workdir, MEDIA_LIST_FILE);
  writeFileSync(listPath, names.map((name) => join(workdir, name)).join("\n") + "\n");
  return { listPath, names };
}

/** Prompt section instructing the evaluation/write-up agent to watch the original-vs-simulation videos. */
export function analysisMediaLines(
  input: AnalysisMediaInput,
  opts: { minimalMetrics?: boolean } = {},
): string[] {
  if (!input.files.length) return [];
  const names = analysisMediaNames(input.files);
  const fpsNote = input.fps ? ` (rendered at ${input.fps} fps; request fps=${input.fps} and resolution>=768 when inspecting so no frame or fine spatial structure is lost)` : " (request the source fps and resolution>=768 when inspecting so fine spatial structure is legible)";
  const lines = [
    "## Video comparison of original data vs simulation",
    "",
    `The comparison video(s) below show the original \`Data\`, your candidate's \`Simulation\`, and \`|error|\` side by side over time${fpsNote}:`,
    "",
    ...names.map((name) => `- \`${name}\``),
    "",
    "Open and watch each video NOW with your video tool (for example `video_understanding` via `get_metadata` and `video_view`, or an equivalent media-reading tool; if your environment lacks a video tool, extract frames with python/ffmpeg and inspect them).",
    "Diagnose directly from the visual dynamics across frames and channels: compare advection speed, vortex shedding phase and frequency, wake structure, boundary behavior, obstacle interaction, dissipation or blurring, amplitude drift, and any localized artifacts or instabilities.",
  ];
  if (opts.minimalMetrics) {
    lines.push(
      "Do not rely on specialized fluid-dynamics summary numbers; treat the video comparison between the original data and the simulation as your primary diagnostic evidence.",
    );
  }
  lines.push("");
  return lines;
}
