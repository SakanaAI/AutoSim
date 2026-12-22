import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import {
  MEDIA_DIR,
  MEDIA_LIST_FILE,
  analysisMediaLines,
  analysisMediaNames,
  stageAnalysisMedia,
} from "./analysisMedia.js";
import { collectImageFeedback } from "./imageFeedback.js";
import { buildRunSpec } from "../cli/commands/run.js";
import { buildAgentPromptDetailed } from "./prompt.js";
import { buildSummaryPrompt } from "./summaryPrompt.js";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe("analysisMedia", () => {
  it("stages video files uniquely under media/ and writes media.txt", () => {
    const srcA = makeTempDir("autosim-media-src-a-");
    const srcB = makeTempDir("autosim-media-src-b-");
    const workdir = makeTempDir("autosim-media-work-");
    const fileA = join(srcA, "case.mp4");
    const fileB = join(srcB, "case.mp4");
    writeFileSync(fileA, "video-a");
    writeFileSync(fileB, "video-b");

    const expected = analysisMediaNames([fileA, fileB]);
    expect(expected).toEqual([`${MEDIA_DIR}/case.mp4`, `${MEDIA_DIR}/case-1.mp4`]);

    const staged = stageAnalysisMedia(workdir, [fileA, fileB]);
    expect(staged.names).toEqual(expected);
    expect(staged.listPath).toBe(join(workdir, MEDIA_LIST_FILE));
    expect(existsSync(join(workdir, staged.names[0]!))).toBe(true);
    expect(readFileSync(join(workdir, staged.names[1]!), "utf8")).toBe("video-b");
    expect(readFileSync(staged.listPath, "utf8")).toBe(
      `${join(workdir, `${MEDIA_DIR}/case.mp4`)}\n${join(workdir, `${MEDIA_DIR}/case-1.mp4`)}\n`,
    );
  });

  it("renders summary prompt instructions for video comparison", () => {
    const lines = analysisMediaLines(
      { kind: "video", files: ["/tmp/candidate_comparison.mp4"], fps: 4 },
      { minimalMetrics: true },
    ).join("\n");
    expect(lines).toContain("## Video comparison of original data vs simulation");
    expect(lines).toContain("fps=4");
    expect(lines).toContain("resolution>=768");
    expect(lines).toContain("`media/candidate_comparison.mp4`");

    const prompt = buildSummaryPrompt({
      datasetId: "cylinder_real",
      admitted: true,
      tier: "A",
      runCode: "def rollout(x, n): return x\n",
      language: "python",
      parentId: null,
      intent: "test model",
      diagnostics: "amplitude collapsed",
      metrics: [
        { label: "val RMSE", value: 0.42 },
        { label: "temporal amplitude ratio (1.0 = matches the truth)", value: 0.25 },
      ],
      analysisMedia: { kind: "video", files: ["/tmp/candidate_comparison.mp4"], fps: 4 },
      metricsFeedback: "minimal",
    });
    expect(prompt).toContain("## Video comparison of original data vs simulation");
    expect(prompt).toContain("Lead with concrete observations from watching the original-data vs simulation video(s)");
    expect(prompt).not.toContain("temporal amplitude ratio");
    expect(prompt).not.toContain("amplitude collapsed");
  });

  it("renders generation prompts referencing dataset_observation.mp4 and candidate_rollout.mp4", () => {
    const baseCtx = {
      datasetId: "cylinder_real",
      description: null,
      agent: "codex:gpt-6.3-astra",
      bestSimulation: null,
      relatedSimulations: [],
      crossDatasetSimulations: [],
      deadEnds: [],
      iteration: 0,
      language: "python",
    };
    const v0Prompt = buildAgentPromptDetailed(
      {
        ...baseCtx,
        stepMode: "v0",
      },
      {
        observationImage: "dataset_observation.png",
        observationVideo: "dataset_observation.mp4",
      },
    ).text;
    expect(v0Prompt).toContain("`dataset_observation.mp4`");
    expect(v0Prompt).toContain("video_understanding");
    expect(v0Prompt).toContain("resolution>=768");

    const modPrompt = buildAgentPromptDetailed(
      {
        ...baseCtx,
        stepMode: "build",
        iteration: 1,
        bestSimulation: {
          id: "cylinder_real-v1",
          datasetId: "cylinder_real",
          runCode: "def rollout(x, n): return x\n",
          metrics: { valRmse: 0.5 },
          tags: [],
          notes: "baseline",
          createdAt: "2026-12-15T00:00:00Z",
        } as never,
      },
      {
        observationImage: "dataset_observation.png",
        candidateResidualImage: "candidate_residual.png",
        observationVideo: "dataset_observation.mp4",
        candidateRolloutVideo: "candidate_rollout.mp4",
      },
    ).text;
    expect(modPrompt).toContain("`dataset_observation.mp4`");
    expect(modPrompt).toContain("`candidate_rollout.mp4`");
    expect(modPrompt).toContain("resolution>=768");
  });

  it("tracks video_understanding tool reads in imageFeedback", () => {
    const workdir = makeTempDir("autosim-media-log-");
    const transcript = JSON.stringify({
      type: "item.completed",
      item: {
        type: "mcp_tool_call",
        server: "codex_apps",
        tool: "video_understanding.video_view",
        arguments: { source_ref: "sediment://abc", path: "media/candidate_comparison.mp4", resolution: 768 },
      },
    });
    writeFileSync(join(workdir, "codex.retry-001.log"), `${transcript}\n`);

    const staged = ["media/candidate_comparison.mp4", "dataset_observation.mp4"];
    const fb = collectImageFeedback(workdir, staged, staged);
    expect(fb.staged).toEqual(staged);
    expect(fb.instructed).toEqual(staged);
    expect(fb.logAvailable).toBe(true);
    expect(fb.readLikeMentions["media/candidate_comparison.mp4"]).toBeGreaterThanOrEqual(1);
  });

  it("defaults buildRunSpec to video mode off and enables it only when requested", () => {
    const def = buildRunSpec({ datasets: "rotation", agent: "codex", iterations: 1 });
    expect(def.analysisMedia).toBe("none");
    expect(def.analysisMediaFps).toBe(4);
    expect(def.analysisMediaCases).toBe(2);
    expect(def.metricsFeedback).toBe("full");

    const vid = buildRunSpec({
      datasets: "rotation",
      agent: "codex",
      iterations: 1,
      analysisMedia: "video",
      analysisMediaFps: 8,
      analysisMediaCases: 1,
      metricsFeedback: "minimal",
    });
    expect(vid.analysisMedia).toBe("video");
    expect(vid.analysisMediaFps).toBe(8);
    expect(vid.analysisMediaCases).toBe(1);
    expect(vid.metricsFeedback).toBe("minimal");
  });
});
