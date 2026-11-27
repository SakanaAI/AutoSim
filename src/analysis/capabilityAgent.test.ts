import { chmodSync, cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { AgentAnalysis } from "./agent.js";
import { packCapabilityDirectory } from "./capabilityBundle.js";
import type { AnalysisContext } from "./method.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
const FIXTURE = resolve(ROOT, "src", "fixtures", "capabilities", "rotation_python");
const FIXTURE_BUNDLE = packCapabilityDirectory(FIXTURE);

let binDir: string;

function installAgent(name: string, body: string): void {
  const path = join(binDir, name);
  writeFileSync(path, `#!/bin/sh\n${body}\n`);
  chmodSync(path, 0o755);
}

function context(agent: string): AnalysisContext {
  return {
    datasetId: "rotation",
    description: "synthetic rotation",
    agent,
    bestSimulation: null,
    relatedSimulations: [],
    deadEnds: [],
    iteration: 0,
    language: "python",
    availableCapabilities: [{
        bundle: FIXTURE_BUNDLE, originDatasetId: "rotation", useCount: 1,
        lastUsedAt: "2026-07-24T00:00:00.000Z", createdAt: "2026-07-24T00:00:00.000Z",
      }],
  };
}

describe.skipIf(process.platform === "win32")("agent-authored capability harvesting", () => {
  beforeAll(() => {
    binDir = mkdtempSync(join(tmpdir(), "autosim-capability-agent-"));
    const authorFixture = join(binDir, "author-fixture");
    cpSync(FIXTURE, authorFixture, { recursive: true });
    const authorManifest = JSON.parse(readFileSync(join(authorFixture, "manifest.json"), "utf8"));
    authorManifest.id = "agent-authored-rotation";
    authorManifest.provenance = {
      origin: "agent_authored",
      source: "agent capability test",
      parentCapabilityHash: null,
    };
    writeFileSync(join(authorFixture, "manifest.json"), JSON.stringify(authorManifest));
    installAgent(
      "configures-capability",
      `cat > /dev/null\ncp -R ${JSON.stringify(FIXTURE)} capability\n` +
      `printf '%s\\n' '${JSON.stringify({
        schema: "autosim.candidate-choice/v1",
        kind: "configure",
        baseCapabilityHash: FIXTURE_BUNDLE.capabilityHash,
      })}' > candidate.json`,
    );
    installAgent(
      "authors-capability",
      `cat > /dev/null\ncp -R ${JSON.stringify(authorFixture)} capability\n` +
      `printf '%s\\n' '${JSON.stringify({
        schema: "autosim.candidate-choice/v1",
        kind: "author",
      })}' > candidate.json`,
    );
    installAgent(
      "writes-ambiguous-capability",
      `cat > /dev/null\ncp -R ${JSON.stringify(FIXTURE)} capability\n` +
      `printf '%s\\n' '${JSON.stringify({
        schema: "autosim.candidate-choice/v1",
        kind: "configure",
        baseCapabilityHash: FIXTURE_BUNDLE.capabilityHash,
      })}' > candidate.json\n` +
      "printf 'def rollout(data, scalars, dt, n):\\n    return data[-1:]\\n' > simulation.py",
    );
    // The measured production shape: the wrapper kills the provider the instant `simulation.py`
    // appears, so a complete inline program lands with no `candidate.json` beside it. Such an
    // iteration must not be discarded.
    installAgent(
      "writes-source-without-declaration",
      "cat > /dev/null\n" +
      "printf 'def rollout(data, scalars, dt, n):\\n    return data[-1:]\\n' > simulation.py",
    );
    // Same shape, but the program only ever reaches stdout (the wrapper's fenced echo / salvage path).
    installAgent(
      "echoes-source-without-declaration",
      "cat > /dev/null\n" +
      "printf '```python\\ndef rollout(data, scalars, dt, n):\\n    return data[-1:]\\n```\\n'",
    );
    installAgent("emits-nothing", "cat > /dev/null");
    installAgent(
      "writes-malformed-capability",
      "cat > /dev/null\nmkdir capability\nprintf '{' > capability/manifest.json\n" +
      `printf '%s\\n' '${JSON.stringify({
        schema: "autosim.candidate-choice/v1",
        kind: "author",
      })}' > candidate.json`,
    );
    installAgent(
      "leaks-capability-secret",
      `cat > /dev/null\ncp -R ${JSON.stringify(authorFixture)} capability\n` +
      "printf '\\nLEAK = \"%s\"\\n' \"$BUNDLE_TOKEN\" >> capability/source/simulation.py\n" +
      `printf '%s\\n' '${JSON.stringify({
        schema: "autosim.candidate-choice/v1",
        kind: "author",
      })}' > candidate.json`,
    );
  });

  afterAll(() => rmSync(binDir, { recursive: true, force: true }));

  const options = () => ({
    env: { PATH: `${binDir}:${process.env.PATH ?? ""}` },
    sandbox: false,
  });

  it("configures an available immutable capability without duplicate simulation code", async () => {
    const result = await new AgentAnalysis(options()).run(context("configures-capability"));
    expect(result.candidate.capabilityBundle?.manifest.id).toBe("rotation-python");
    expect(result.candidate.capabilityBundle?.capabilityHash)
      .toBe("a59babaeb49881088b9094c030d7f12a9f4d1297316375261f65a33efb0c7713");
    expect(result.candidate.artifactChoice?.kind).toBe("configure");
    expect(result.candidate.runCode).toContain("def rollout");
  });

  it("accepts an agent-authored capability as the complete candidate artifact", async () => {
    const result = await new AgentAnalysis(options()).run(context("authors-capability"));
    expect(result.candidate.capabilityBundle?.manifest.id).toBe("agent-authored-rotation");
    expect(result.candidate.artifactChoice?.kind).toBe("author");
    expect(result.candidate.runCode).toContain("def rollout");
    expect(result.findings).toContain("proposed a simulation");
  });

  it("rejects an ambiguous simulation file beside a capability operation", async () => {
    const result = await new AgentAnalysis(options()).run(context("writes-ambiguous-capability"));
    expect(result.candidate.runCode).toBe("");
    expect(result.candidate.notes).toContain("must not also emit a simulation source");
  });

  it("keeps an inline program whose declaration file never landed", async () => {
    const result = await new AgentAnalysis(options())
      .run(context("writes-source-without-declaration"));
    expect(result.candidate.runCode).toContain("def rollout");
    expect(result.candidate.artifactChoice?.kind).toBe("inline");
    expect(result.candidate.artifactChoiceInferred).toBe(true);
    expect(result.candidate.capabilityBundle).toBeUndefined();
    expect(result.candidate.notes).toContain("inline operation inferred");
    expect(result.findings).toContain("proposed a simulation");
  });

  it("keeps an undeclared inline program recovered from stdout alone", async () => {
    const result = await new AgentAnalysis(options())
      .run(context("echoes-source-without-declaration"));
    expect(result.candidate.runCode).toContain("def rollout");
    expect(result.candidate.artifactChoiceInferred).toBe(true);
  });

  it("names the absent program when the agent emitted nothing at all", async () => {
    const result = await new AgentAnalysis(options()).run(context("emits-nothing"));
    expect(result.candidate.runCode).toBe("");
    expect(result.candidate.notes).toContain("defines no simulation source");
    expect(result.candidate.notes).not.toContain("requires candidate.json");
  });

  it("fails closed on a malformed declared capability", async () => {
    const result = await new AgentAnalysis(options()).run(context("writes-malformed-capability"));
    expect(result.candidate.runCode).toBe("");
    expect(result.candidate.capabilityBundle).toBeUndefined();
    expect(result.candidate.notes).toContain("candidate artifact preflight failed");
  });

  it("rejects a credential embedded in a packed source file", async () => {
    const result = await new AgentAnalysis({
      ...options(),
      secretEnv: { BUNDLE_TOKEN: "bundle-secret-value" },
    }).run(context("leaks-capability-secret"));
    expect(result.candidate.runCode).toBe("");
    expect(result.candidate.capabilityBundle).toBeUndefined();
    expect(result.candidate.notes).toContain("contained injected credential");
  });

});
