import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import { packCapabilityDirectory } from "../analysis/capabilityBundle.js";
import { RunBundle } from "./bundle.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
const FIXTURE = resolve(ROOT, "src", "fixtures", "capabilities", "rotation_python");

describe("capability attempt artifacts", () => {
  it("stores the full bundle once while trace and manifest retain compact hashes", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-capability-attempt-"));
    const writer = new RunBundle(join(dir, "kb.sqlite"));
    const capabilityBundle = packCapabilityDirectory(FIXTURE);
    const attemptId = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
    writer.appendTrace({
      attemptId,
      simulationId: "rotation-s001",
      iteration: 0,
      language: "python",
      candidateCode: "def rollout(): pass",
      capabilityBundle,
      candidate: {
        codeHash: "0".repeat(64),
        codeBytes: 19,
        tags: ["capability"],
        notes: "",
        capabilityHash: capabilityBundle.capabilityHash,
        capabilityInstanceHash: capabilityBundle.instanceHash,
      },
      decision: { admitted: true, tier: "execution", superseded: [], analysisId: null },
    } as unknown as Parameters<RunBundle["appendTrace"]>[0]);

    const attempt = resolve(dir, "attempts", attemptId);
    const stored = JSON.parse(readFileSync(resolve(attempt, "capability_bundle.json"), "utf8"));
    expect(stored).toEqual(capabilityBundle);
    const manifest = JSON.parse(readFileSync(resolve(attempt, "manifest.json"), "utf8"));
    expect(manifest.capability).toEqual({
      capabilityHash: capabilityBundle.capabilityHash,
      instanceHash: capabilityBundle.instanceHash,
      operation: "inline",
      baseCapabilityHash: null,
    });
    const trace = JSON.parse(readFileSync(resolve(dir, "trace.jsonl"), "utf8"));
    expect(trace).not.toHaveProperty("capabilityBundle");
    expect(trace.candidate.capabilityHash).toBe(capabilityBundle.capabilityHash);
    expect(manifest.capabilityUses).toEqual([]);
  });

  it("records imported capability hashes at attempt level, even for an inline candidate", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-capability-uses-attempt-"));
    const writer = new RunBundle(join(dir, "kb.sqlite"));
    const used = packCapabilityDirectory(FIXTURE);
    const attemptId = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb";
    writer.appendTrace({
      attemptId,
      simulationId: "rotation-s002",
      iteration: 1,
      language: "python",
      candidateCode: "import source.simulation",
      candidate: {
        codeHash: "0".repeat(64),
        codeBytes: 24,
        tags: ["inline"],
        notes: "",
        implementationKind: "inline",
        capabilityUses: [used.capabilityHash],
      },
      decision: { admitted: true, tier: "execution", superseded: [], analysisId: null },
    } as unknown as Parameters<RunBundle["appendTrace"]>[0]);

    const manifest = JSON.parse(
      readFileSync(resolve(dir, "attempts", attemptId, "manifest.json"), "utf8"),
    );
    // `uses` is orthogonal to the whole-bundle operation, so it is recorded even though this
    // attempt has no `capability` block at all. Hashes only — the bytes live in the KB.
    expect(manifest.capability).toBeNull();
    expect(manifest.capabilityUses).toEqual([used.capabilityHash]);
    const trace = JSON.parse(readFileSync(resolve(dir, "trace.jsonl"), "utf8"));
    expect(trace.candidate.capabilityUses).toEqual([used.capabilityHash]);
  });
});
