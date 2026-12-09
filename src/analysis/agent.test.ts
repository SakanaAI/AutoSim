// Validates the agent-invocation contract with a FAKE agent script on PATH —
// no real LLM. The script is a bare command invoked with no args (the
// convention), reads the prompt, and writes a simulation file or prints a fenced
// block. Confirms the framework spawns it, reads back the candidate, and
// degrades gracefully when no candidate is produced.

import { describe, it, expect, beforeAll, afterAll } from "vitest";
import { mkdtempSync, writeFileSync, chmodSync, rmSync, readFileSync, mkdirSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import {
  AgentAnalysis, capRetainedText, digest, EXEC_FAILED_MARKER, parseCredentialPrecheck,
  parseExecFailed, PRECHECK_MARKER, RETAINED_TEXT_CAP,
} from "./agent.js";
import { buildAgentPromptDetailed } from "./prompt.js";
import { AgentFailureError } from "../agents/failure.js";
import { renderAgentSkill } from "./skill.js";
import type { AnalysisContext } from "./method.js";
import { KB } from "../kb/store.js";
import { spawnSync } from "node:child_process";
import { computeObservationProfile } from "../observation/profile.js";
import { SubprocessObservationClient } from "../observation/subprocess.js";
import { WRITE_PROPOSAL_SH } from "../fixtures/workbenchRun.js";

const ctx = (agent: string): AnalysisContext => ({
  datasetId: "rotation",
  description: "synthetic rotation",
  agent,
  bestSimulation: null,
  relatedSimulations: [],
  deadEnds: [],
  iteration: 0,
  language: "python",
});

let binDir: string;
function installAgent(name: string, body: string): void {
  const p = join(binDir, name);
  writeFileSync(p, `#!/bin/sh\n${body}\n`);
  chmodSync(p, 0o755);
}

describe.skipIf(process.platform === "win32")("AgentAnalysis (fake agent on PATH)", () => {
  beforeAll(() => {
    binDir = mkdtempSync(join(tmpdir(), "autosim-fakebin-"));
    installAgent("writes-file", "cat > /dev/null\ncat > simulation.py <<'EOF'\nimport numpy as np\ndef rollout(data, scalars, dt):\n    return data[-1][None]\nEOF");
    installAgent("writes-fence", "cat > /dev/null\nprintf '```python\\nimport numpy as np\\ndef rollout(data, scalars, dt):\\n    return data[-1][None]\\n```\\n'");
    installAgent("writes-nothing", "cat > /dev/null\necho 'no idea'");
    // Reports what the framework actually put in its cwd, so the workdir contract is asserted from
    // the AGENT's side (the workdir is deleted before the test could look at it).
    installAgent("lists-workdir", "cat > /dev/null\nfind . -type f | sort\nls -l AGENTS.md 2>/dev/null\ncat AGENTS.md 2>/dev/null");
  });
  afterAll(() => rmSync(binDir, { recursive: true, force: true }));

  // sandbox:false keeps these fake-agent tests independent of bwrap/userns.
  const opts = () => ({ env: { PATH: `${binDir}:${process.env.PATH ?? ""}` }, sandbox: false });

  const visualFixture = (sha256: string, bytes: number, width = 1) => ({
    artifact: "dataset_observation.png" as const,
    mediaType: "image/png" as const,
    toolVersion: "observation-visual/1",
    sha256, bytes, width, height: 1,
    fields: ["velocity_x"], fieldIndices: [1], frameIndices: [0, 1],
    sampleIndex: 0, inputFrameCount: 1, outputFrameCount: 1,
    selection: "fixture",
    normalization: [{
      field: "velocity_x", kind: "per-field robust p02-p98" as const,
      min: -1, max: 1, differenceMin: -1, differenceMax: 1,
    }],
    differencePanel: "fixture",
  });

  it("reads the candidate from the solution file", async () => {
    const r = await new AgentAnalysis(opts()).run(ctx("writes-file"));
    expect(r.candidate.runCode).toContain("def rollout");
    expect(r.candidate.tags).toEqual(["agent", "writes-file"]);
  });

  it("falls back to a fenced block in stdout", async () => {
    const r = await new AgentAnalysis(opts()).run(ctx("writes-fence"));
    expect(r.candidate.runCode).toContain("def rollout");
  });

  it("degrades to an empty candidate when the agent produces nothing", async () => {
    const r = await new AgentAnalysis(opts()).run(ctx("writes-nothing"));
    expect(r.candidate.runCode).toBe("");
    expect(r.findings).toContain("failed to produce");
  });

  describe("in-run skill delivery", () => {
    const bundle = renderAgentSkill({
      language: "python", staticFields: false,
      observe: false, mc: "execution",
      pythonLibs: ["numpy"],
    });

    it("writes the router + tree read-only into the agent's cwd and records what landed", async () => {
      const r = await new AgentAnalysis({ ...opts(), agentSkill: bundle }).run(ctx("lists-workdir"));
      const seen = r.candidate.transcript ?? "";
      for (const file of bundle.files) expect(seen).toContain(`./${file.name}`);
      expect(seen).toMatch(/^-r--r--r--/m);                       // 0444, per the inventory pattern
      expect(seen).toContain("reference, not prerequisites");      // the router really is readable
      const skill = r.candidate.promptProvenance?.skill;
      expect(skill?.contentSha256).toBe(bundle.contentSha256);
      expect(skill?.bytes).toBe(bundle.bytes);
      expect(skill?.files.map((f) => f.name)).toEqual(bundle.files.map((f) => f.name));
    });

  });

  it("stops the run with an agent CLI failure when the agent is not on PATH", async () => {
    const stop = await new AgentAnalysis(opts()).run(ctx("no-such-agent")).catch((e: unknown) => e);
    expect(stop).toBeInstanceOf(AgentFailureError);
    expect((stop as AgentFailureError).failure).toMatchObject({ kind: "agentCli" });
    expect((stop as AgentFailureError).failure.message).toContain("spawn no-such-agent ENOENT");
    expect((stop as AgentFailureError).failure.fix).toContain("check that the agent command 'no-such-agent' exists");
  });

  it("never admits code or stdout from a nonzero agent process", async () => {
    installAgent("fails-after-code", "cat > /dev/null\n" +
      "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py\n" +
      "printf '```python\\ndef rollout(data, scalars, dt):\\n    return data[-1:]\\n```\\n'\nexit 7");
    const r = await new AgentAnalysis(opts()).run(ctx("fails-after-code"));
    expect(r.candidate.runCode).toBe("");
    expect(r.candidate.notes).toContain("exited 7");
    expect(r.candidate.executionProvenance).toMatchObject({ exitCode: 7, timedOut: false });
  });

  it("never admits a file written before the framework timeout", async () => {
    installAgent("times-out-after-code", "cat > /dev/null\n" +
      "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py\nsleep 5");
    const r = await new AgentAnalysis({ ...opts(), timeoutMs: 30 }).run(ctx("times-out-after-code"));
    expect(r.candidate.runCode).toBe("");
    expect(r.candidate.executionProvenance?.timedOut).toBe(true);
  });

  it("computes the automatic observation profile once per dataset and injects it every turn", async () => {
    installAgent(
      "reads-observation-profile",
        "cat > prompt.txt\n" +
        "grep -q 'automatic-profile-fixture' prompt.txt || exit 9\n" +
        "grep -q 'All 11 named fields are scored' prompt.txt || exit 10\n" +
        "if [ \"${AUTOSIM_INTERNAL_PREFLIGHT_REPAIR:-}\" != 1 ]; then\n" +
        "  printf '# first output deliberately omits proposal\\ndef rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py\n" +
        "  exit 0\n" +
        "fi\n" +
        "obs=$(grep -o 'tensor_ds-o-[0-9a-f]*' prompt.txt | head -1)\n" +
        "test -n \"$obs\" || exit 11\n" +
        "printf '{\"parentSimulationIds\":[],\"observationIds\":[\"%s\"],\"hypothesis\":\"Measured motion needs a dynamic update.\",\"change\":\"Add one bounded dynamic update.\",\"expectedChanges\":{\"valRmse\":\"decrease\"}}\\n' \"$obs\" > proposal.json\n" +
        "printf '# automatic-profile-fixture seen\\ndef rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py",
    );
    let calls = 0;
    const fixturePng = Buffer.from(
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
      "base64",
    );
    const analysis = new AgentAnalysis({
      ...opts(),
      observationTools: true,
      loadObservationProfile: async (datasetId, visualOutPath) => {
        calls++;
        writeFileSync(visualOutPath!, fixturePng);
        return {
          protocol: "autosim.observation/v1",
          status: "complete",
          datasetId,
          toolName: "profile",
          toolVersion: "observation-profile/2",
          scope: "train",
          parameters: {},
          measurements: {
            marker: "automatic-profile-fixture", dimensions: { fieldCount: 11 },
            visual: visualFixture(digest(fixturePng), fixturePng.length),
          },
          summary: "automatic-profile-fixture",
          applicability: { status: "valid", reason: "fixture" },
          artifactRefs: ["dataset_observation.png"],
          provenance: { split: "train" },
        };
      },
    });
    const fieldNames = Array.from({ length: 11 }, (_, index) => `field_${index}`);
    const first = await analysis.run({ ...ctx("reads-observation-profile"), datasetId: "tensor_ds", visionFieldNames: fieldNames });
    const second = await analysis.run({ ...ctx("reads-observation-profile"), datasetId: "tensor_ds", visionFieldNames: fieldNames, iteration: 1 });
    expect(first.candidate.runCode).toContain("automatic-profile-fixture seen");
    expect(second.candidate.runCode).toContain("automatic-profile-fixture seen");
    expect(first.candidate.proposal?.observationIds).toHaveLength(1);
    expect(first.candidate.preflightRepairs).toEqual([
      expect.objectContaining({ reason: expect.stringContaining("missing proposal.json") }),
    ]);
    expect(calls).toBe(1);
  });

  it("observe=on fails closed before agent invocation on a structured failed profile", async () => {
    const marker = join(binDir, "structured-failure-agent-ran");
    installAgent("must-not-run-after-observe-failure", `touch ${JSON.stringify(marker)}\nexit 0`);
    let calls = 0;
    const analysis = new AgentAnalysis({
      ...opts(),
      observationTools: true,
      loadObservationProfile: async (datasetId) => {
        calls++;
        return {
          protocol: "autosim.observation/v1",
          status: "failed",
          datasetId,
          toolName: "profile",
          toolVersion: "observation-profile/1",
          scope: "train",
          parameters: {},
          measurements: {},
          summary: "training data unavailable",
          applicability: { status: "invalid", reason: "training data unavailable" },
          artifactRefs: [],
          provenance: { split: "train", sampleCount: 0 },
        };
      },
    });
    const context = ctx("must-not-run-after-observe-failure");
    await expect(analysis.run(context)).rejects.toThrow(/refused agent call.*failed\/invalid/i);
    await expect(analysis.run({ ...context, iteration: 1 })).rejects.toThrow(/training data unavailable/i);
    expect(calls).toBe(1); // structured failure is cached; unlike a thrown transport failure, it does not retry
    expect(existsSync(marker)).toBe(false);
  });

  it("observe=on fails closed when visual bytes do not match their bounded metadata", async () => {
    const marker = join(binDir, "invalid-visual-agent-ran");
    installAgent("must-not-run-after-invalid-visual", `touch ${JSON.stringify(marker)}\nexit 0`);
    const png = Buffer.from(
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
      "base64",
    );
    const analysis = new AgentAnalysis({
      ...opts(), observationTools: true,
      loadObservationProfile: async (datasetId, visualOutPath) => {
        writeFileSync(visualOutPath!, png);
        return {
          protocol: "autosim.observation/v1" as const, status: "complete" as const, datasetId,
          toolName: "profile" as const, toolVersion: "observation-profile/2", scope: "train" as const,
          parameters: {}, measurements: { visual: visualFixture(digest(png), png.length, 2) },
          summary: "fixture", applicability: { status: "valid" as const, reason: "fixture" },
          artifactRefs: ["dataset_observation.png"], provenance: { split: "train" },
        };
      },
    });
    await expect(analysis.run({ ...ctx("must-not-run-after-invalid-visual"), datasetId: "tensor_ds" }))
      .rejects.toThrow(/invalid visual artifact metadata or bounds/);
    expect(existsSync(marker)).toBe(false);
  });

  it("harvests the agent's working log (codex.log) AND the rollout (codex.rollout.jsonl) before cleanup", async () => {
    // The wrapper writes its event log (tool calls) to codex.log AND the token-usage rollout to
    // codex.rollout.jsonl in the workdir; the framework must capture both before deleting it.
    installAgent(
      "writes-log",
      "cat > /dev/null\n" +
        "printf 'tool shell: ls\\ntool apply_patch: simulation.py\\n' > codex.log\n" +
        'printf \'{"type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"input_tokens":10,"cached_input_tokens":6,"output_tokens":4,"reasoning_output_tokens":0,"total_tokens":14}}}}\\n\' > codex.rollout.jsonl\n' +
        "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py",
    );
    const r = await new AgentAnalysis(opts()).run(ctx("writes-log"));
    expect(r.candidate.runCode).toContain("rollout");
    expect(r.candidate.agentLog).toContain("tool shell: ls");
    expect(r.candidate.agentLog).toContain("apply_patch");
    expect(r.candidate.agentRolloutLog).toContain("token_count"); // rollout harvested too
    expect(r.candidate.agentRolloutLog).toContain('"total_tokens":14');
    expect(r.candidate.attemptId).toMatch(/^[0-9a-f-]{36}$/);
    expect(r.candidate.promptProvenance?.sha256).toMatch(/^[0-9a-f]{64}$/);
    expect(r.candidate.promptProvenance?.providerPrefixSha256).toMatch(/^[0-9a-f]{64}$/);
    expect(r.candidate.executionProvenance).toMatchObject({
      logicalCommand: "writes-log", sandbox: { requested: false, actual: false, reason: "disabled" },
      exitCode: 0, timedOut: false, failure: null,
    });
    expect(r.candidate.executionProvenance?.resolvedCommand).toContain("writes-log");
    expect(r.candidate.executionProvenance?.resolvedCommandSha256).toMatch(/^[0-9a-f]{64}$/);
    expect(r.candidate.executionProvenance?.components[0]).toMatchObject({ kind: "wrapper" });
  });

  it("harvests every numbered provider retry with session and cache metrics", async () => {
    const token = (id: string, input: number, cached: number) =>
      `{"type":"session_meta","payload":{"id":"${id}","model":"gpt-test"}}\n` +
      `{"type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"input_tokens":${input},"cached_input_tokens":${cached},"output_tokens":2,"total_tokens":${input + 2}}}}}\n`;
    installAgent("writes-retries", "cat > /dev/null\n" +
      "printf '{\"type\":\"thread.started\",\"thread_id\":\"11111111-1111-1111-1111-111111111111\"}\\n' > codex.retry-001.log\n" +
      `printf '${token("11111111-1111-1111-1111-111111111111", 10, 4)}' > codex.retry-001.rollout.jsonl\n` +
      "printf '{\"attemptId\":\"%s\",\"retry\":1,\"startedAtEpoch\":10,\"endedAtEpoch\":12,\"durationSeconds\":2,\"timeoutSeconds\":30,\"timedOut\":false,\"stalled\":false,\"exitCode\":1,\"outcome\":\"exit_nonzero\"}\\n' \"$AUTOSIM_INTERNAL_ATTEMPT_ID\" > codex.retry-001.meta.json\n" +
      "printf '{\"type\":\"thread.started\",\"thread_id\":\"22222222-2222-2222-2222-222222222222\"}\\n' > codex.retry-002.log\n" +
      `printf '${token("22222222-2222-2222-2222-222222222222", 20, 12)}' > codex.retry-002.rollout.jsonl\n` +
      "printf '{\"attemptId\":\"%s\",\"retry\":2,\"startedAtEpoch\":20,\"endedAtEpoch\":23,\"durationSeconds\":3,\"timeoutSeconds\":30,\"timedOut\":false,\"stalled\":false,\"exitCode\":0,\"outcome\":\"solution\"}\\n' \"$AUTOSIM_INTERNAL_ATTEMPT_ID\" > codex.retry-002.meta.json\n" +
      "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py");
    const r = await new AgentAnalysis(opts()).run(ctx("writes-retries"));
    expect(r.candidate.providerAttempts).toHaveLength(2);
    expect(r.candidate.providerAttempts?.map((a) => a.retry)).toEqual([1, 2]);
    expect(r.candidate.providerAttempts?.map((a) => a.sessionId)).toEqual([
      "11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222",
    ]);
    expect(r.candidate.providerAttempts?.map((a) => a.tokens?.cachedInputTokens)).toEqual([4, 12]);
    expect(r.candidate.providerAttempts?.map((a) => a.wrapper?.outcome)).toEqual(["exit_nonzero", "solution"]);
    expect(r.candidate.tokens).toEqual({ inputTokens: 30, outputTokens: 4, totalTokens: 34 });
  });

  it("fingerprints the adapter, the headless CLI and the harness binary with their versions, and the harness config", async () => {
    const home = mkdtempSync(join(tmpdir(), "autosim-home-"));
    const adapters = mkdtempSync(join(tmpdir(), "autosim-adapters-"));
    mkdirSync(join(home, ".codex"));
    writeFileSync(join(home, ".codex", "config.toml"), "model = 'fixture'\n");
    installAgent("codex", "[ \"${1:-}\" = --version ] && { echo 'codex fixture 1.2.3'; exit 0; }\nexit 1");
    installAgent("headless", "[ \"${1:-}\" = --version ] && { echo '0.6.1'; exit 0; }\nexit 1");
    writeFileSync(join(adapters, "headless.sh"), "#!/bin/sh\n" +
      "[ \"$AUTOSIM_INTERNAL_AGENT_HARNESS:$AUTOSIM_INTERNAL_AGENT_MODEL\" = codex:m1 ] || exit 3\n" +
      "cat > /dev/null\nprintf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py\n");
    chmodSync(join(adapters, "headless.sh"), 0o755);
    try {
      const r = await new AgentAnalysis({ ...opts(), env: {
        PATH: `${binDir}:${process.env.PATH ?? ""}`, HOME: home, AUTOSIM_TEST_ADAPTER_DIR: adapters,
        AUTOSIM_HEADLESS_BIN: join(binDir, "headless"),
      } }).run(ctx("codex:m1"));
      const p = r.candidate.executionProvenance!;
      expect(p.components.map((c) => c.kind)).toEqual(["wrapper", "wrapper_dependency", "provider_cli"]);
      expect(p.resolvedCommand).toBe(join(adapters, "headless.sh"));
      expect(p.components.find((c) => c.kind === "wrapper_dependency")?.version).toBe("0.6.1");
      expect(p.components.find((c) => c.kind === "provider_cli")?.version).toBe("codex fixture 1.2.3");
      expect(p.configFingerprints[0]).toMatchObject({ kind: "codex" });
      expect(p.environment.forwardedNames).toEqual(expect.arrayContaining(["AUTOSIM_INTERNAL_AGENT_HARNESS", "AUTOSIM_INTERNAL_AGENT_MODEL", "AUTOSIM_HEADLESS_BIN"]));
    } finally {
      rmSync(home, { recursive: true, force: true });
      rmSync(adapters, { recursive: true, force: true });
    }
  });

  it("uses a verified wrapper runtime manifest and probes the actual provider under the sanitized env", async () => {
    const home = mkdtempSync(join(tmpdir(), "autosim-runtime-home-"));
    const providerHome = join(home, ".codex-alt");
    const provider = join(home, "private-codex");
    const common = join(home, "override-common.sh");
    mkdirSync(providerHome);
    writeFileSync(join(providerHome, "config.toml"), "model = 'private'\n");
    writeFileSync(common, "runtime_helper=1\n");
    writeFileSync(provider, "#!/bin/sh\n" +
      "if [ -n \"${PARENT_ONLY_PROBE:-}\" ]; then printf '%s\\n' \"$PARENT_ONLY_PROBE\"; else echo clean-version; fi\n");
    chmodSync(provider, 0o755);
    const saved = process.env.PARENT_ONLY_PROBE;
    process.env.PARENT_ONLY_PROBE = "parent-secret-not-forwarded-987654";
    try {
      installAgent("runtime-wrapper", "cat > /dev/null\n" +
        "printf '{\"thread_id\":\"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa\"}\\n' > codex.retry-001.log\n" +
        `printf '{"attemptId":"%s","retry":1,"startedAtEpoch":1,"endedAtEpoch":2,"durationSeconds":1,"timeoutSeconds":10,"timedOut":false,"stalled":false,"exitCode":0,"outcome":"solution","resumeRequested":false,"resumed":false,"accountNamespace":"unknown","runtime":{"providerBinary":"${provider}","providerHome":"${providerHome}","configPath":"${join(providerHome, "config.toml")}","commonScriptPath":"${common}"}}\\n' "$AUTOSIM_INTERNAL_ATTEMPT_ID" > codex.retry-001.meta.json\n` +
        "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py");
      const r = await new AgentAnalysis({ ...opts(), env: { PATH: `${binDir}:${process.env.PATH ?? ""}`, HOME: home } })
        .run(ctx("runtime-wrapper"));
      const provenance = r.candidate.executionProvenance!;
      expect(provenance.components.find((c) => c.kind === "provider_cli")).toMatchObject({
        path: provider, version: "clean-version",
      });
      expect(provenance.components.find((c) => c.kind === "wrapper_dependency")?.path).toBe(common);
      expect(provenance.configFingerprints.map((c) => c.path)).toContain(join(providerHome, "config.toml"));
      expect(JSON.stringify(r.candidate)).not.toContain("parent-secret-not-forwarded-987654");
      expect(r.candidate.providerAttempts?.[0]).toMatchObject({
        manifestStatus: "verified", resumeRequested: false, resumed: false, accountNamespace: "unknown",
      });
    } finally {
      if (saved === undefined) delete process.env.PARENT_ONLY_PROBE;
      else process.env.PARENT_ONLY_PROBE = saved;
      rmSync(home, { recursive: true, force: true });
    }
  });

  it("removes inventoried secrets from probes and redacts complete version/metadata before caps", async () => {
    const home = mkdtempSync(join(tmpdir(), "autosim-probe-redact-"));
    const provider = join(home, "provider");
    const probeSeen = join(home, "probe-seen");
    const credential = "credential-prefix-" + "x".repeat(382); // exactly 400 characters
    expect(credential).toHaveLength(400);
    writeFileSync(provider, "#!/bin/sh\n" +
      `printf '%s' "\${LONG_VERSION_CREDENTIAL:-missing}" > ${JSON.stringify(probeSeen)}\n` +
      `printf '%s' ${JSON.stringify(credential)}\n`);
    chmodSync(provider, 0o755);
    installAgent("long-version-wrapper", "cat > /dev/null\n" +
      `printf '{"provider_name":"${credential}","model":"${credential}"}\\n' > codex.retry-001.log\n` +
      `printf '{"attemptId":"%s","retry":1,"startedAtEpoch":1,"endedAtEpoch":2,"durationSeconds":1,"timeoutSeconds":10,"timedOut":false,"stalled":false,"exitCode":0,"outcome":"solution","runtime":{"providerBinary":"${provider}","model":"${credential}"}}\\n' "$AUTOSIM_INTERNAL_ATTEMPT_ID" > codex.retry-001.meta.json\n` +
      "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py");
    try {
      const r = await new AgentAnalysis({ ...opts(), env: { PATH: `${binDir}:${process.env.PATH ?? ""}`, HOME: home },
        secretEnv: { LONG_VERSION_CREDENTIAL: credential } }).run(ctx("long-version-wrapper"));
      const durable = JSON.stringify(r.candidate);
      expect(readFileSync(probeSeen, "utf8")).toBe("missing");
      expect(durable).not.toContain(credential);
      expect(durable).not.toContain(credential.slice(0, 300));
      expect(r.candidate.executionProvenance?.components.find((c) => c.kind === "provider_cli")?.version)
        .toBe("[REDACTED:LONG_VERSION_CREDENTIAL]");
      expect(r.candidate.providerAttempts?.[0]).toMatchObject({
        model: "[REDACTED:LONG_VERSION_CREDENTIAL]",
        providerName: "[REDACTED:LONG_VERSION_CREDENTIAL]",
        runtime: { model: "[REDACTED:LONG_VERSION_CREDENTIAL]" },
      });
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  it("keeps the documented retained-text cap inclusive of the omission marker", () => {
    const retained = capRetainedText("h".repeat(RETAINED_TEXT_CAP + 100));
    expect(retained).toHaveLength(RETAINED_TEXT_CAP);
    expect(retained).toContain("middle omitted");
  });

  it("rejects mismatched wrapper attempt/retry identities and leaves resume/account facts honest", async () => {
    installAgent("bad-manifest", "cat > /dev/null\n" +
      "printf '{\"thread_id\":\"bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb\"}\\n' > codex.retry-001.log\n" +
      "printf '{\"attemptId\":\"00000000-0000-4000-8000-000000000000\",\"retry\":9,\"startedAtEpoch\":1,\"endedAtEpoch\":2,\"durationSeconds\":1,\"timeoutSeconds\":10,\"timedOut\":false,\"stalled\":false,\"exitCode\":0,\"outcome\":\"solution\",\"resumeRequested\":true,\"resumed\":true}\\n' > codex.retry-001.meta.json\n" +
      "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py");
    const r = await new AgentAnalysis(opts()).run(ctx("bad-manifest"));
    expect(r.candidate.providerAttempts?.[0]).toMatchObject({
      manifestStatus: "invalid", accountNamespace: "unknown",
    });
    expect(r.candidate.providerAttempts?.[0]?.resumeRequested).toBeUndefined();
    expect(r.candidate.providerAttempts?.[0]?.resumed).toBeUndefined();
  });

  it("allow-lists inherited environment names and redacts forwarded credentials from logs", async () => {
    const oldUnsafe = process.env.UNSAFE_PARENT_ONLY;
    const oldKey = process.env.OPENAI_API_KEY;
    process.env.UNSAFE_PARENT_ONLY = "must-not-cross";
    process.env.OPENAI_API_KEY = "sk-test-secret-123456";
    try {
      installAgent("checks-env", "cat > /dev/null\n" +
        "printf 'key=%s unsafe=%s\\n' \"${OPENAI_API_KEY:-missing}\" \"${UNSAFE_PARENT_ONLY:-missing}\"\n" +
        "printf 'provider echoed %s\\n' \"${OPENAI_API_KEY:-missing}\" > codex.log\n" +
        "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py");
      const r = await new AgentAnalysis(opts()).run(ctx("checks-env"));
      expect(r.candidate.transcript).toContain("key=[REDACTED:OPENAI_API_KEY]");
      expect(r.candidate.transcript).toContain("unsafe=missing");
      expect(r.candidate.agentLog).not.toContain("sk-test-secret-123456");
      expect(r.candidate.executionProvenance?.environment.secretNames).toContain("OPENAI_API_KEY");
      expect(r.candidate.executionProvenance?.environment.forwardedNames).not.toContain("UNSAFE_PARENT_ONLY");
    } finally {
      if (oldUnsafe === undefined) delete process.env.UNSAFE_PARENT_ONLY; else process.env.UNSAFE_PARENT_ONLY = oldUnsafe;
      if (oldKey === undefined) delete process.env.OPENAI_API_KEY; else process.env.OPENAI_API_KEY = oldKey;
    }
  });

  // The harnesses authenticate from standard credential variables when no login is cached. The
  // adapters never read a credential file, so a standard name missing from SECRET_ENV would reach
  // the agent as unset. Forwarding must carry the redaction and inventory guarantees of a named secret.
  it("forwards the standard provider credentials with identical redaction and inventory", async () => {
    const names = ["GEMINI_API_KEY", "CODEX_API_KEY", "GOOGLE_API_KEY", "UNSAFE_PARENT_ONLY"] as const;
    const saved = Object.fromEntries(names.map((name) => [name, process.env[name]]));
    process.env.GEMINI_API_KEY = "gemini-value-111111";
    process.env.CODEX_API_KEY = "codex-value-222222";
    process.env.GOOGLE_API_KEY = "google-value-333333";
    process.env.UNSAFE_PARENT_ONLY = "must-not-cross";
    try {
      installAgent("checks-credential-env", "cat > /dev/null\n" +
        "printf 'gemini=%s codex=%s google=%s unsafe=%s\\n' \"${GEMINI_API_KEY:-missing}\" " +
        "\"${CODEX_API_KEY:-missing}\" \"${GOOGLE_API_KEY:-missing}\" \"${UNSAFE_PARENT_ONLY:-missing}\"\n" +
        "printf 'provider echoed %s\\n' \"${GEMINI_API_KEY:-missing}\" > codex.log\n" +
        "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py");
      const r = await new AgentAnalysis(opts()).run(ctx("checks-credential-env"));
      // (a) the credentials reach the child.
      expect(r.candidate.transcript).toContain(
        "gemini=[REDACTED:GEMINI_API_KEY] codex=[REDACTED:CODEX_API_KEY] google=[REDACTED:GOOGLE_API_KEY]");
      // (b) the redaction and inventory guarantees of a named secret hold.
      expect(r.candidate.agentLog).toContain("[REDACTED:GEMINI_API_KEY]");
      for (const v of ["gemini-value-111111", "codex-value-222222", "google-value-333333"]) {
        expect(JSON.stringify(r.candidate)).not.toContain(v);
      }
      expect(r.candidate.executionProvenance?.environment.secretNames).toEqual(
        expect.arrayContaining(["GEMINI_API_KEY", "CODEX_API_KEY", "GOOGLE_API_KEY"]));
      // (c) the allow-list is not blunted: an unrelated parent-only name still does not cross.
      expect(r.candidate.transcript).toContain("unsafe=missing");
      expect(r.candidate.executionProvenance?.environment.forwardedNames)
        .not.toContain("UNSAFE_PARENT_ONLY");
    } finally {
      for (const [name, value] of Object.entries(saved)) {
        if (value === undefined) delete process.env[name]; else process.env[name] = value;
      }
    }
  });

  // Fail-fast credential preflight. The wrapper detects (only it knows its provider/profile); the
  // framework enforces (only it owns the run). Without this, a credential the parent never forwarded
  // produced 30 empty iterations and a burned allocation instead of one legible error.
  it("aborts the run when a wrapper reports a credential variable the environment does not carry", async () => {
    installAgent("no-credential", "cat > /dev/null\n" +
      `printf '${PRECHECK_MARKER} missing_env=EXAMPLE_API_KEY provider=example profile=large\\n'\n` +
      "printf 'wrapper stopped before spending any budget\\n' >&2");
    // Rejects — it must NOT come back as a polite empty candidate, which is what the loop would
    // shrug off and repeat for the rest of the run.
    await expect(new AgentAnalysis(opts()).run(ctx("no-credential"))).rejects.toThrow(
      /agent authentication failed.*EXAMPLE_API_KEY.*not set/s);
    // The error is actionable: it names the provider, the profile, and where to fix the forwarding.
    const stop = await new AgentAnalysis(opts()).run(ctx("no-credential")).catch((e: unknown) => e);
    expect(stop).toBeInstanceOf(AgentFailureError);
    expect((stop as AgentFailureError).failure.message).toMatch(/provider 'example' \(profile 'large'\)/);
    expect((stop as AgentFailureError).failure.fix).toMatch(/export EXAMPLE_API_KEY.*secret_env/s);
  });

  it("leaves a wrapper that reports no precheck failure completely unaffected", async () => {
    // A wrapper that prints no marker changes nothing. A prose
    // mention of the marker word is not the contract line and must not abort a healthy run.
    installAgent("mentions-precheck", "cat > /dev/null\n" +
      `printf 'note: this wrapper has no ${PRECHECK_MARKER} logic and needs no env var\\n'\n` +
      "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py");
    const r = await new AgentAnalysis(opts()).run(ctx("mentions-precheck"));
    expect(r.candidate.runCode).toContain("def rollout");
  });

  it("parses only the wrapper's precheck contract line", () => {
    expect(parseCredentialPrecheck(
      `${PRECHECK_MARKER} missing_env=EXAMPLE_API_KEY provider=example profile=large`,
    )).toEqual({ variable: "EXAMPLE_API_KEY", provider: "example", profile: "large" });
    // provider/profile are optional detail; the variable name is the load-bearing field.
    expect(parseCredentialPrecheck(`prelude\n${PRECHECK_MARKER} missing_env=SOME_KEY\ntail`))
      .toEqual({ variable: "SOME_KEY", provider: undefined, profile: undefined });
    // Unrelated output never trips it.
    expect(parseCredentialPrecheck("```python\ndef rollout(a, b, c):\n    return a\n```")).toBeNull();
    expect(parseCredentialPrecheck(`the agent discussed ${PRECHECK_MARKER} in prose`)).toBeNull();
    expect(parseCredentialPrecheck(`${PRECHECK_MARKER} missing_env=9bad name`)).toBeNull();
    expect(parseCredentialPrecheck("")).toBeNull();
  });

  // "The provider was never reached" is a different fact from "the agent produced nothing", and
  // conflating them makes a run repeat a deterministic exec failure on every iteration (for example, a
  // prompt over Linux's 131,072-byte per-argument exec limit kills every spawn instantly, and the
  // empty workbench would be reported as an ordinary candidate rejection). Three channels carry it: the
  // wrapper's stdout marker, a verified attempt manifest with outcome exec_failed, and — from a
  // wrapper predating both — attempts that are all manifest-missing with zero log bytes.
  it("stops the run with an agent CLI failure when the wrapper prints the exec-failed marker", async () => {
    installAgent("exec-fails", "cat > /dev/null\n" +
      `printf '${EXEC_FAILED_MARKER} provider=codex attempt=1 prompt_bytes=10 spawn codex ENOENT\\n'`);
    const stop = await new AgentAnalysis(opts()).run(ctx("exec-fails")).catch((e: unknown) => e);
    expect(stop).toBeInstanceOf(AgentFailureError);
    expect((stop as AgentFailureError).failure).toMatchObject({ kind: "agentCli", message: "spawn codex ENOENT" });
  });

  it("names it from a verified attempt manifest whose outcome is exec_failed", async () => {
    installAgent("exec-failed-meta", "cat > /dev/null\n" +
      ": > codex.retry-001.log\n" +
      "printf '{\"schemaVersion\":1,\"attemptId\":\"%s\",\"retry\":1,\"startedAtEpoch\":100," +
      "\"endedAtEpoch\":101,\"durationSeconds\":1,\"timeoutSeconds\":60,\"timedOut\":false," +
      "\"stalled\":false,\"exitCode\":126,\"outcome\":\"exec_failed\",\"resumeRequested\":false," +
      "\"resumed\":false,\"accountNamespace\":\"unknown\"}\\n' \"$AUTOSIM_INTERNAL_ATTEMPT_ID\" " +
      "> codex.retry-001.meta.json");
    const r = await new AgentAnalysis(opts()).run(ctx("exec-failed-meta"));
    expect(r.candidate.providerAttempts?.[0]?.wrapper?.outcome).toBe("exec_failed");
    expect(r.candidate.notes).toContain("provider CLI was never executed");
  });

  it("names it from the attempt artifacts alone when an adapter without the marker leaves a dangling log symlink", async () => {
    // The trace signature: one harvested attempt keyed on the dangling codex.log
    // symlink, manifestStatus "missing", zero log bytes, and no marker anywhere.
    installAgent("dangling-log", "cat > /dev/null\nln -s codex.retry-001.log codex.log\necho done");
    const r = await new AgentAnalysis(opts()).run(ctx("dangling-log"));
    expect(r.candidate.providerAttempts?.length).toBe(1);
    expect(r.candidate.providerAttempts?.[0]?.manifestStatus).toBe("missing");
    expect(r.candidate.notes).toContain("provider CLI was never executed");
  });

  it("does not add the never-reached note to an ordinary empty emission", async () => {
    // The provider ran and wrote bytes; the agent just produced no code. The discriminator must
    // not fire, or every ordinary empty emission would be blamed on the environment.
    installAgent("empty-emission", "cat > /dev/null\n" +
      "printf 'thinking, no code today\\n' > codex.retry-001.log\necho 'no code'");
    const r = await new AgentAnalysis(opts()).run(ctx("empty-emission"));
    expect(r.candidate.runCode).toBe("");
    expect(r.candidate.notes).not.toContain("provider CLI was never executed");
  });

  it("parses only the wrapper's exec-failed contract line", () => {
    expect(parseExecFailed(`${EXEC_FAILED_MARKER} provider=codex attempt=1`))
      .toEqual({ provider: "codex" });
    // The marker also carries the effective prompt's byte count; trailing fields never break the parse.
    expect(parseExecFailed(`${EXEC_FAILED_MARKER} provider=codex attempt=1 prompt_bytes=149574`))
      .toEqual({ provider: "codex" });
    expect(parseExecFailed(`prelude\n${EXEC_FAILED_MARKER} provider=claude\ntail`))
      .toEqual({ provider: "claude" });
    expect(parseExecFailed(`the agent discussed ${EXEC_FAILED_MARKER} in prose`)).toBeNull();
    expect(parseExecFailed("")).toBeNull();
  });

  it("redacts arbitrary explicitly injected secret names and rejects leaked candidate source", async () => {
    installAgent("leaks-custom-secret", "cat > /dev/null\n" +
      "printf 'custom=%s\\n' \"$MY_UNUSUAL_CREDENTIAL\"\n" +
      "printf '{\"model\":\"%s\"}\\n' \"$MY_UNUSUAL_CREDENTIAL\" > codex.retry-001.log\n" +
      "printf '# %s\\ndef rollout(data, scalars, dt):\\n    return data[-1:]\\n' \"$MY_UNUSUAL_CREDENTIAL\" > simulation.py");
    const r = await new AgentAnalysis({ ...opts(), secretEnv: {
      MY_UNUSUAL_CREDENTIAL: "custom-secret-value-987654",
    } }).run(ctx("leaks-custom-secret"));
    expect(r.candidate.transcript).toContain("[REDACTED:MY_UNUSUAL_CREDENTIAL]");
    expect(r.candidate.runCode).toBe("");
    expect(JSON.stringify(r.candidate)).not.toContain("custom-secret-value-987654");
    expect(r.candidate.executionProvenance?.environment.secretNames).toContain("MY_UNUSUAL_CREDENTIAL");
  });

  it("gives the agent the autosim READ tools via the shim, and logs every call", async () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-kbtool-"));
    const kbPath = join(dir, "kb.sqlite");
    const kb = new KB(kbPath);
    kb.addDataset({ id: "ds" });
    kb.addSimulation({ id: "m_target", datasetId: "ds", mcTier: "mc1_finite", metrics: { valRmse: 1 } });
    kb.close();

    installAgent(
      "reader",
      "cat > /dev/null\nautosim simulation show m_target > /dev/null 2>&1 || true\n" +
        "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py",
    );
    const cliEntry = resolve(process.cwd(), "dist", "cli", "index.js");
    const r = await new AgentAnalysis({
      kbPath, cliEntry, env: { PATH: `${binDir}:${process.env.PATH ?? ""}` }, sandbox: false,
    }).run(ctx("reader"));

    expect(r.candidate.runCode).toContain("rollout");
    // tool-use audit (meta-analysis): the shim logged the call to tool_calls.log
    const toolLog = readFileSync(join(dir, "tool_calls.log"), "utf8");
    expect(toolLog).toContain("simulation show m_target");
    expect(toolLog).toContain("reader"); // tagged with the agent name
  });

  // 🔴 The shim's guard is an ALLOWLIST: under `read_write` a denylist would let through any verb
  // the CLI has, including `kb seed` and `init`, which write datasets into a KB. These tests run the
  // real shim against a real KB and assert the KB is UNCHANGED.
  const destructive: [string, string][] = [
    ["kb seed", "autosim kb seed --from seed.json"],
    ["init", "autosim init --datasets smuggled"],
    ["run", "autosim run --datasets smuggled --iterations 1"],
  ];

  it.each(destructive)("read_write REFUSES `%s` — the KB is untouched", async (name, command) => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-kbguard-"));
    const kbPath = join(dir, "kb.sqlite");
    const kb = new KB(kbPath);
    kb.addDataset({ id: "ds" });
    kb.addSimulation({ id: "m_target", datasetId: "ds", mcTier: "mc1_finite", metrics: { valRmse: 1 } });
    kb.addSimulation({ id: "m_other", datasetId: "ds", mcTier: "mc1_finite", metrics: { valRmse: 2 } });
    kb.close();

    installAgent(
      "destroyer",
      `cat > /dev/null\n${command} >/dev/null 2>&1 || true\n` +
        "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py",
    );
    const cliEntry = resolve(process.cwd(), "dist", "cli", "index.js");
    await new AgentAnalysis({
      kbPath, cliEntry, env: { PATH: `${binDir}:${process.env.PATH ?? ""}` }, sandbox: false,
    }).run(ctx("destroyer"));

    const kb2 = new KB(kbPath);
    try {
      expect(kb2.getDataset("ds"), `${name} deleted the dataset`).not.toBeNull();
      expect(kb2.getSimulation("m_target"), name).not.toBeNull();
      expect(kb2.getSimulation("m_other"), name).not.toBeNull();
      expect(kb2.getDataset("smuggled")).toBeNull();
    } finally {
      kb2.close();
    }
    // …and the refusal is RECORDED, so a run can be audited for what the agent tried to do.
    expect(readFileSync(join(dir, "tool_calls.log"), "utf8")).toContain(command.replace("autosim ", ""));
  });

  it("read_write STILL PERMITS the one additive write the design keeps: `simulation note`", async () => {
    // Guard the guard. Every assertion above would pass on a shim that refused everything, which
    // would collapse read_write into read_only.
    const dir = mkdtempSync(join(tmpdir(), "autosim-kbnote-"));
    const kbPath = join(dir, "kb.sqlite");
    const kb = new KB(kbPath);
    kb.addDataset({ id: "ds" });
    kb.addSimulation({ id: "m_target", datasetId: "ds", mcTier: "mc1_finite", metrics: { valRmse: 1 } });
    kb.close();

    installAgent(
      "annotator",
      'cat > /dev/null\nautosim simulation note m_target --text "reviewed" >/dev/null 2>&1 || true\n' +
        "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py",
    );
    const cliEntry = resolve(process.cwd(), "dist", "cli", "index.js");
    await new AgentAnalysis({
      kbPath, cliEntry, env: { PATH: `${binDir}:${process.env.PATH ?? ""}` }, sandbox: false,
    }).run(ctx("annotator"));

    const kb2 = new KB(kbPath);
    const note = kb2.getSimulation("m_target")?.notes;
    kb2.close();
    expect(note).toContain("reviewed");
  });

});

describe("buildAgentPromptDetailed", () => {
  it("includes the contract, description, and solution instruction", () => {
    const p = buildAgentPromptDetailed(ctx("x")).text;
    expect(p).toContain("rollout");
    expect(p).toContain("synthetic rotation");
    expect(p).toContain("simulation.py");
  });

  it("notes when the description is withheld", () => {
    const p = buildAgentPromptDetailed({ ...ctx("x"), description: null }).text;
    expect(p).toContain("withheld");
  });

  it("advertises the KB tools only when enabled", () => {
    expect(buildAgentPromptDetailed(ctx("x")).text).not.toContain("## Knowledge base tools");
    const p = buildAgentPromptDetailed(ctx("x"), { kbTools: true }).text;
    expect(p).toContain("## Knowledge base tools");
    expect(p).toContain("`autosim/references/kb.md`");
    expect(p).toContain("you do **not** set metrics");
  });

  it("advertises observation tools only for workbench runs", () => {
    const legacy = buildAgentPromptDetailed(ctx("x"), { kbTools: true }).text;
    expect(legacy).not.toContain("autosim observe profile");
    expect(legacy).toContain("plus `simulation.py`");

    const workbench = buildAgentPromptDetailed(ctx("x"), { kbTools: true, observationTools: true }).text;
    expect(workbench).toContain("autosim observe profile");

    const scored = buildAgentPromptDetailed(ctx("x"), {
      observationTools: true,
      scoredFieldNames: ["concentration", "velocity_x", "velocity_y"],
      observationProfile: {
        protocol: "autosim.observation/v1", status: "complete", datasetId: "tensor_ds",
        toolName: "profile", toolVersion: "observation-profile/1", scope: "train",
        parameters: {}, measurements: { dimensions: { fieldCount: 3 } }, summary: "fixture",
        applicability: { status: "valid", reason: "fixture" }, artifactRefs: [], provenance: {},
      },
    }).text;
    expect(scored).toContain("All 3 named fields are scored");

    const visual = buildAgentPromptDetailed(ctx("x"), {
      observationTools: true,
      observationImage: "dataset_observation.png",
    }).text;
    expect(visual).toContain("STEP 1 — inspect the train-only visual dataset observation");
    expect(visual).toContain("view_image");
    expect(visual).toContain("Each row uses its own robust color scale");
  });

});

// A time series has no spatial axis: its training windows are arrays [time, field]. The profile and
// its visual card must be computed for it, so the first agent call of such a run is reached.
const PROFILE_PY = process.env.AUTOSIM_EVAL_PYTHON ?? "python3";
const profileDepsPresent = (() => {
  try {
    return spawnSync(PROFILE_PY, ["-c", "import numpy, matplotlib"], { cwd: resolve(process.cwd(), "py") }).status === 0;
  } catch {
    return false;
  }
})();
const SERIES_ACCESS = `
import numpy as np
def load_samples():
    samples = []
    for k in range(3):
        t = np.arange(60, dtype=float) + 7 * k
        seq = np.sin(2 * np.pi * t / 12.0)[:, None]
        samples.append({"data_in": seq[:12], "data_out": seq[12:], "scalars": np.array([]), "dt": 1.0})
    return {"train": samples, "test": ["must not cross the boundary"]}
`;

describe.skipIf(process.platform === "win32" || !profileDepsPresent)(
  "AgentAnalysis on a time series without spatial axes (real profile)", () => {
    it("profiles [time, field] training data, draws the card and reaches the agent call", async () => {
      const dir = mkdtempSync(join(tmpdir(), "autosim-series-"));
      try {
        const bin = join(dir, "bin");
        mkdirSync(bin);
        const seenPrompt = join(dir, "prompt.txt");
        writeFileSync(join(bin, "series-agent"), [
          "#!/bin/sh", "cat > /dev/null", `cp PROMPT.md ${JSON.stringify(seenPrompt)}`,
          "test -s dataset_observation.png || exit 9",
          ...WRITE_PROPOSAL_SH,
          "printf 'import numpy as np\\ndef rollout(initial_window, scalars, dt, n_steps):\\n" +
            "    return np.repeat(np.asarray(initial_window)[-1:], n_steps, axis=0)\\n' > simulation.py",
        ].join("\n") + "\n");
        chmodSync(join(bin, "series-agent"), 0o755);
        const client = new SubprocessObservationClient({ python: PROFILE_PY, timeoutMs: 60_000 });
        const analysis = new AgentAnalysis({
          env: { PATH: `${bin}:${process.env.PATH ?? ""}` }, sandbox: false, observationTools: true,
          loadObservationProfile: (datasetId, visualOutPath) => computeObservationProfile(
            client, { id: datasetId, accessCode: SERIES_ACCESS, fieldNames: ["eta"] }, { visualOutPath },
          ),
        });

        const r = await analysis.run({ ...ctx("series-agent"), datasetId: "series_ds" });

        expect(r.candidate.runCode).toContain("def rollout");
        expect(r.candidate.proposal).toBeDefined();
        expect(r.candidate.observationArtifact?.mediaType).toBe("image/png");
        const observation = r.candidate.exposedObservations?.[0];
        const measurements = observation?.measurements as {
          dimensions: { spatialRank: number; layout: string[] };
          fields: Array<{ temporalSpectral: { applicability: string; dominantPeriods: Array<{ periodFrames: number }> } }>;
          visual: { layout: string };
        };
        expect(measurements.dimensions).toMatchObject({ spatialRank: 0, layout: ["time", "field"] });
        expect(measurements.fields[0]!.temporalSpectral.applicability).toBe("valid");
        expect(measurements.fields[0]!.temporalSpectral.dominantPeriods[0]!.periodFrames).toBeCloseTo(12, 0);
        expect(measurements.visual.layout).toBe("time series");
        const prompt = readFileSync(seenPrompt, "utf8");
        expect(prompt).toContain("time series without spatial axes");
        expect(prompt).not.toContain("must not cross");
        // STEP 1 describes the line card, not the spatial card.
        expect(prompt).toContain("over all its stored frames");
        expect(prompt).toContain("x[t+1] - x[t]");
        expect(prompt).not.toContain("last-minus-first difference panel");
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });
  });
