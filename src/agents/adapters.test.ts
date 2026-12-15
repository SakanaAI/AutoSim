// The shipped adapter (`adapters/headless.sh`) against a fake headless CLI: the command line each
// attempt runs, the explicit model, the stdout contract (fenced program or reply, then the token
// line), the attempt files, salvage from the final message, the usage-limit refusal, the run's
// effort in every call, the settle rule for declaration files, a stalled attempt retried with the nudge,
// and the refusals before any call. A last group runs the real headless CLI (the package's
// dependency, or AUTOSIM_TEST_HEADLESS) against fake Claude Code and Codex CLI binaries. No agent is
// called.

import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import { runAuxCall } from "../analysis/auxCall.js";
import { headlessBinary } from "./spec.js";

const ADAPTER = join(process.cwd(), "adapters", "headless.sh");
/** A copy of the adapter in `dir` with some of its attempt limits (`POLL=6`, `IDLEMAX=420`, ...)
 *  replaced, so that a test does not wait for the shipped values. Polls every second by default. */
function adapterCopy(dir: string, limits: Record<string, string> = {}): string {
  let text = readFileSync(ADAPTER, "utf8");
  for (const [name, value] of Object.entries({ POLL: "1", ...limits })) {
    const line = new RegExp(`^${name}=\\d+$`, "m");
    expect(text).toMatch(line);
    text = text.replace(line, `${name}=${value}`);
  }
  const path = join(dir, "headless.sh");
  writeFileSync(path, text);
  chmodSync(path, 0o755);
  return path;
}
/** The shell that runs the adapter: `sh`, or another POSIX shell (`AUTOSIM_TEST_SH=dash`). */
const SH = process.env.AUTOSIM_TEST_SH ?? "sh";
const roots: string[] = [];
afterEach(() => { for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true }); });

interface Fixture { root: string; bin: string; wd: string; log: string }

function fixture(fakes: Record<string, string>): Fixture {
  const root = realpathSync(mkdtempSync(join(tmpdir(), "autosim-adapter-")));
  roots.push(root);
  const bin = join(root, "bin");
  const wd = join(root, "wd");
  mkdirSync(bin);
  mkdirSync(wd);
  for (const [name, body] of Object.entries(fakes)) {
    writeFileSync(join(bin, name), `#!/bin/sh\n${body}\n`);
    chmodSync(join(bin, name), 0o755);
  }
  return { root, bin, wd, log: join(root, "fake") };
}

function run(f: Fixture, env: Record<string, string> = {}, prompt = "Write `simulation.py`.\n",
  limits: Record<string, string> = {}) {
  writeFileSync(join(f.wd, "PROMPT.md"), prompt);
  const r = spawnSync(SH, [adapterCopy(f.root, limits)], {
    cwd: f.wd, input: prompt, encoding: "utf8", timeout: 60_000,
    env: {
      PATH: `${f.bin}:/usr/bin:/bin:${process.env.PATH ?? ""}`, HOME: f.root, FAKE: f.log,
      AUTOSIM_HEADLESS_BIN: join(f.bin, "headless"), AUTOSIM_INTERNAL_AGENT_HARNESS: "claude", AUTOSIM_INTERNAL_AGENT_MODEL: "m-fixture",
      ...env,
    },
  });
  return { status: r.status, stdout: r.stdout, stderr: r.stderr };
}

const read = (p: string): string => readFileSync(p, "utf8");
const AUTH_TEXT = "Failed to authenticate. API Error: 401 OAuth access token has expired. Re-authenticate to continue";
const PROSE_403 = "The reference page returned HTTP 403 Forbidden, so I did not re-authenticate and wrote no program.";
const PROGRAM = "printf 'def rollout(initial_window, scalars, dt, n_steps):\\n    return initial_window\\n' > simulation.py";

/** A fake `headless <agent> --debug --usage`: records its arguments and prompt file, then acts by
 *  FAKE_MODE, printing native events, `--- final message ---`, the message and the usage JSON. Mode
 *  `sample` prints the recorded log FAKE_SAMPLE and exits 1; `samplefile` prints it, then acts as `file`. */
const FAKE_HEADLESS = [
  '[ "${1:-}" = --version ] && { echo "9.9.9"; exit 0; }',
  'printf \'%s\\n\' "$*" >> "$FAKE.argv"',
  'n=$(wc -l < "$FAKE.argv" | tr -d " ")',
  'pf=""; prev=""',
  'for a in "$@"; do [ "$prev" = "--prompt-file" ] && pf="$a"; prev="$a"; done',
  '[ -n "$pf" ] && cp "$pf" "$FAKE.prompt.$n"',
  'mode="${FAKE_MODE:-file}"',
  'if [ "$mode" = stallonce ]; then if [ "$n" -eq 1 ]; then sleep 30; exit 1; fi; mode=file; fi',
  'if [ "$mode" = slow ]; then sleep 4; mode=file; fi',
  'if [ "$mode" = sample ]; then cat "$FAKE_SAMPLE"; exit 1; fi',
  'if [ "$mode" = samplefile ]; then cat "$FAKE_SAMPLE"; mode=file; fi',
  'printf \'{"type":"system","subtype":"init","model":"m-fixture"}\\n\'',
  'msg="done"',
  'case "$mode" in',
  `  file) if [ -n "\${AUTOSIM_INTERNAL_AGENT_REPLY_FILE:-}" ]; then printf 'the reply\\n' > "$AUTOSIM_INTERNAL_AGENT_REPLY_FILE"; else ${PROGRAM}; fi ;;`,
  "  message) msg='Here it is.\n```python\ndef rollout(initial_window, scalars, dt, n_steps):\n    return initial_window\n```' ;;",
  "  predictmessage) msg='Here it is.\n```python\ndef predict(x):\n    return x\n```' ;;",
  "  replymessage) msg='PARENT: s002' ;;",
  `  limit) printf '{"type":"result","is_error":true,"result":"Claude AI usage limit reached|1794733231"}\\n'; exit 1 ;;`,
  // Claude Code on an expired login: an API-error message, an error result, the final message, exit 1.
  `  auth) printf '{"type":"assistant","message":{"content":[{"type":"text","text":"${AUTH_TEXT}"}]},"error":"authentication_failed"}\\n'; ` +
    `printf '{"type":"result","is_error":true,"api_error_status":401,"result":"${AUTH_TEXT}"}\\n'; ` +
    `printf -- "--- final message ---\\n${AUTH_TEXT}\\n"; exit 1 ;;`,
  // The agent read a file that mentions a 401 (a tool result), then wrote the program or nothing.
  `  readsauth) printf '{"type":"user","message":{"content":[{"type":"tool_result","content":"${AUTH_TEXT}"}]}}\\n'; ${PROGRAM} ;;`,
  `  readsauthonly) printf '{"type":"user","message":{"content":[{"type":"tool_result","content":"${AUTH_TEXT}"}]}}\\n' ;;`,
  `  crash) printf '{"type":"result","is_error":true,"result":"API Error: 529 Overloaded"}\\n'; exit 1 ;;`,
  // The agent's own text mentions a 403 (a reference page it fetched), with no provider error.
  `  prose403) msg="\${PROSE_403}"; printf '{"type":"assistant","message":{"content":[{"type":"text","text":"%s"}]}}\\n' "$msg"; ` +
    `printf '{"type":"result","subtype":"success","is_error":false,"result":"%s"}\\n' "$msg" ;;`,
  // Codex CLI on a refused bearer token: a turn.failed event, exit 1.
  `  codexauth) printf '{"type":"turn.failed","error":{"message":"unexpected status 401 Unauthorized: Missing bearer authentication in header"}}\\n'; exit 1 ;;`,
  // An agent CLI that prints the provider's refusal as a plain line, exit 1.
  `  plainauth) printf '%s\\n' 'API Error: 401 {"type":"error","error":{"type":"authentication_error","message":"OAuth token has expired."}} · Please run /login'; exit 1 ;;`,
  "esac",
  'printf \'{"type":"result","num_turns":2,"usage":{"input_tokens":10,"cache_creation_input_tokens":5,"cache_read_input_tokens":100,"output_tokens":7}}\\n\'',
  'printf -- "--- final message ---\\n%s\\n" "$msg"',
  'printf \'{"usage":{"agent":"claude","inputTokens":10,"cacheReadTokens":100,"cacheWriteTokens":5,"outputTokens":7,"reasoningOutputTokens":0,"totalTokens":122,"modelBreakdowns":[{"inputTokens":1}]}}\\n\'',
].join("\n");

describe("adapters/headless.sh", () => {
  it("runs the agent through headless with the explicit model and effort, and prints the program and tokens", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const big = `Write \`simulation.py\`.\n${"x".repeat(140_000)}\n`;
    const r = run(f, { AUTOSIM_INTERNAL_AGENT_EFFORT: "xhigh" }, big);
    expect(r.status).toBe(0);
    expect(read(`${f.log}.argv`).trim()).toBe(
      `claude --debug --usage --model m-fixture --reasoning-effort xhigh --work-dir ${f.wd} --prompt-file claude.retry-001.prompt.md`);
    // A prompt over Linux's 131072-byte argument limit travels in the prompt file (the shell drops
    // trailing newlines when it reads the prompt).
    expect(read(`${f.log}.prompt.1`)).toBe(big.replace(/\n+$/, ""));
    expect(r.stdout).toBe("```python\ndef rollout(initial_window, scalars, dt, n_steps):\n    return initial_window\n\n```\n" +
      '{"input_tokens": 115, "output_tokens": 7}\n');
    const meta = JSON.parse(read(join(f.wd, "claude.retry-001.meta.json")));
    expect(meta).toMatchObject({ retry: 1, outcome: "solution", timedOut: false, stalled: false, exitCode: 0 });
    expect(meta.runtime).toMatchObject({ providerBinary: join(f.bin, "headless"), model: "m-fixture" });
    expect(read(join(f.wd, "claude.retry-001.log"))).toContain('{"type":"adapter","reasoning_effort":"xhigh"}');
  });

  it("names the attempt files after the agent: claude and codex, else headless", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    expect(run(f, { AUTOSIM_INTERNAL_AGENT_HARNESS: "opencode" }).status).toBe(0);
    expect(existsSync(join(f.wd, "headless.retry-001.meta.json"))).toBe(true);
    expect(read(`${f.log}.argv`)).toContain("opencode --debug --usage --model m-fixture --work-dir");
  });

  it("prints the reply file unfenced in a call that writes text, with the run's effort", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const r = run(f, {
      AUTOSIM_INTERNAL_AGENT_REPLY_FILE: "reply.md", AUTOSIM_INTERNAL_AGENT_CALL: "selection", AUTOSIM_INTERNAL_AGENT_EFFORT: "xhigh",
    });
    expect(r.status).toBe(0);
    expect(r.stdout).toBe('the reply\n{"input_tokens": 115, "output_tokens": 7}\n');
    expect(read(`${f.log}.argv`)).toContain("--reasoning-effort xhigh");
  });

  it("salvages a program or a reply that came only in the final message", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    expect(run(f, { FAKE_MODE: "message" }).status).toBe(0);
    expect(read(join(f.wd, "simulation.py"))).toBe("def rollout(initial_window, scalars, dt, n_steps):\n    return initial_window\n");
    const g = fixture({ headless: FAKE_HEADLESS });
    const r = run(g, { FAKE_MODE: "replymessage", AUTOSIM_INTERNAL_AGENT_REPLY_FILE: "reply.md" });
    expect(read(join(g.wd, "reply.md"))).toBe("PARENT: s002\n");
    expect(r.stdout.startsWith("PARENT: s002")).toBe(true);
    const p = fixture({ headless: FAKE_HEADLESS });
    expect(run(p, { FAKE_MODE: "predictmessage", AUTOSIM_INTERNAL_ENTRY_FUNCTION: "predict" }).status).toBe(0);
    expect(read(join(p.wd, "simulation.py"))).toBe("def predict(x):\n    return x\n");
  });

  it("ends the call at a usage-limit refusal: exit 75, the marker last on stdout, usage_limit.txt", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const r = run(f, { FAKE_MODE: "limit" });
    expect(r.status).toBe(75);
    const last = r.stdout.trim().split("\n").at(-1)!;
    expect(last).toMatch(/^AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT \d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ Claude AI usage limit reached/);
    expect(read(join(f.wd, "usage_limit.txt")).trim()).toBe(last);
    expect(read(`${f.log}.argv`).trim().split("\n")).toHaveLength(1);
  });

  it("reads a usage-limit refusal from Codex's error events and from a plain error line", () => {
    const codex = fixture({ headless: FAKE_HEADLESS });
    writeFileSync(join(codex.root, "sample.log"), [
      '{"type":"turn.started"}',
      '{"type":"error","message":"You\'ve hit your usage limit. Try again at Nov 16th, 2026 12:00 AM."}',
      '{"type":"turn.failed","error":{"message":"You\'ve hit your usage limit. Try again at Nov 16th, 2026 12:00 AM."}}',
    ].join("\n") + "\n");
    const r = run(codex, { FAKE_MODE: "sample", FAKE_SAMPLE: join(codex.root, "sample.log"), AUTOSIM_INTERNAL_AGENT_HARNESS: "codex" });
    expect(r.status).toBe(75);
    expect(r.stdout.trim().split("\n").at(-1)).toMatch(/^AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT \S+ You've hit your usage limit\. Try again at Nov 16th, 2026 12:00 AM\.$/);
    const plain = fixture({ headless: FAKE_HEADLESS });
    writeFileSync(join(plain.root, "sample.log"), "ERROR: usage limit reached, try again at Nov 16 12:00 AM\n");
    const s = run(plain, { FAKE_MODE: "sample", FAKE_SAMPLE: join(plain.root, "sample.log"), AUTOSIM_INTERNAL_AGENT_HARNESS: "pi" });
    expect(s.status).toBe(75);
    expect(s.stdout.trim().split("\n").at(-1)).toMatch(/^AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT \S+ ERROR: usage limit reached, try again at Nov 16 12:00 AM$/);
  });

  it("does not read the agent's own text as a usage-limit refusal", () => {
    // A generation call that ends without simulation.py, whose text mentions a usage limit: retried as empty.
    const f = fixture({ headless: FAKE_HEADLESS });
    const prose = "The data portal enforces a usage limit of 100 requests per hour, so I wrote no program.";
    const r = run(f, { FAKE_MODE: "prose403", PROSE_403: prose, AUTOSIM_AGENT_BUDGET_SECONDS: "15" });
    expect(r.status).toBe(0);
    expect(r.stdout).not.toContain("AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT");
    expect(existsSync(join(f.wd, "usage_limit.txt"))).toBe(false);
    expect(JSON.parse(read(join(f.wd, "claude.retry-001.meta.json"))).outcome).toBe("no_candidate");
  });

  it("stops a stalled attempt and retries it once with the nudge first in the prompt", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const r = run(f, { FAKE_MODE: "stallonce", AUTOSIM_AGENT_BUDGET_SECONDS: "40" }, undefined, { IDLEMAX: "2", HARDMAX: "20" });
    expect(r.status).toBe(0);
    expect(JSON.parse(read(join(f.wd, "claude.retry-001.meta.json")))).toMatchObject({ outcome: "stalled", stalled: true });
    expect(JSON.parse(read(join(f.wd, "claude.retry-002.meta.json")))).toMatchObject({ outcome: "solution" });
    expect(read(`${f.log}.prompt.2`).startsWith("URGENT: your previous attempt produced NO runnable simulation")).toBe(true);
  }, 60_000);

  it("waits for the declaration files the prompt names, and stops the turn once they settle", () => {
    const f = fixture({ headless: ["[ \"${1:-}\" = --version ] && exit 0", PROGRAM, "sleep 2", "printf '{}' > proposal.json", "sleep 30"].join("\n") });
    const r = run(f, {}, "Write `simulation.py` and `proposal.json`.\n", { DECLGRACE: "2" });
    expect(r.status).toBe(0);
    expect(existsSync(join(f.wd, "proposal.json"))).toBe(true);
    const meta = JSON.parse(read(join(f.wd, "claude.retry-001.meta.json")));
    expect(meta.outcome).toBe("solution");
    expect(meta.durationSeconds).toBeLessThan(20);
  }, 60_000);

  it("watches and keeps the codex session file, found by the thread id", () => {
    const f = fixture({
      headless: [
        'tid=01990000-aaaa-7bbb-8ccc-0123456789ab',
        'mkdir -p "$CODEX_HOME/sessions/2026/11/26"',
        'printf \'{"type":"session_meta"}\\n\' > "$CODEX_HOME/sessions/2026/11/26/rollout-x-$tid.jsonl"',
        'printf \'{"type":"thread.started","thread_id":"%s"}\\n\' "$tid"',
        PROGRAM,
        'printf -- "--- final message ---\\ndone\\n"',
        'printf \'{"usage":{"inputTokens":200,"cacheReadTokens":800,"cacheWriteTokens":0,"outputTokens":50,"reasoningOutputTokens":20,"totalTokens":1050}}\\n\'',
      ].join("\n"),
    });
    const r = run(f, { AUTOSIM_INTERNAL_AGENT_HARNESS: "codex", CODEX_HOME: join(f.root, "codexhome") });
    expect(r.status).toBe(0);
    expect(read(join(f.wd, "codex.retry-001.rollout.jsonl"))).toContain("session_meta");
    expect(r.stdout.trim().split("\n").at(-1)).toBe('{"input_tokens": 1000, "output_tokens": 50}');
  });

  it("counts the tokens of every assistant message of a Pi attempt, not only the last", () => {
    const end = (role: string, usage: string) =>
      `printf '%s\\n' '{"type":"message_end","message":{"role":"${role}","content":[]${usage}}}'`;
    const f = fixture({
      headless: [
        '[ "${1:-}" = --version ] && exit 0',
        end("user", ""),
        end("assistant", ',"usage":{"input":100,"output":10,"cacheRead":1000,"cacheWrite":0,"totalTokens":1110}'),
        end("toolResult", ""),
        end("assistant", ',"usage":{"input":50,"output":5,"cacheRead":1200,"cacheWrite":0,"totalTokens":1255}'),
        PROGRAM,
        'printf -- "--- final message ---\\ndone\\n"',
        'printf \'{"usage":{"agent":"pi","inputTokens":50,"cacheReadTokens":1200,"cacheWriteTokens":0,"outputTokens":5,"totalTokens":1255}}\\n\'',
      ].join("\n"),
    });
    const r = run(f, { AUTOSIM_INTERNAL_AGENT_HARNESS: "pi" });
    expect(r.status).toBe(0);
    expect(r.stdout.trim().split("\n").at(-1)).toBe('{"input_tokens": 2350, "output_tokens": 15}');
    expect(JSON.parse(read(join(f.wd, "headless.retry-001.usage.json"))).usage).toMatchObject({ messages: 2, inputTokens: 150 });
  });

  it("passes no effort to Gemini CLI and harvests headless.retry-* logs", async () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const r = run(f, { AUTOSIM_INTERNAL_AGENT_HARNESS: "gemini", AUTOSIM_INTERNAL_AGENT_EFFORT: "high" });
    expect(r.status).toBe(0);
    expect(read(`${f.log}.argv`).trim()).toBe(
      `gemini --debug --usage --model m-fixture --work-dir ${f.wd} --prompt-file headless.retry-001.prompt.md`);
    const adapter = adapterCopy(f.root);
    const out = await runAuxCall({
      agent: "gemini:m-fixture", prompt: "# task\nWrite reply.md.\n", label: "summary", sandbox: false,
      env: { PATH: `${f.bin}:${process.env.PATH ?? ""}`, HOME: f.root, FAKE: f.log, AUTOSIM_HEADLESS_BIN: join(f.bin, "headless"),
        AUTOSIM_TEST_ADAPTER_DIR: dirname(adapter) },
    });
    const attempt = out.providerRounds.flatMap((rd) => rd.attempts)[0];
    expect(attempt).toMatchObject({ provider: "headless", manifestStatus: "verified" });
  });

  it("passes no effort to Antigravity and runs antigravity through headless", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const r = run(f, { AUTOSIM_INTERNAL_AGENT_HARNESS: "antigravity", AUTOSIM_INTERNAL_AGENT_EFFORT: "high" });
    expect(r.status).toBe(0);
    expect(existsSync(join(f.wd, "headless.retry-001.meta.json"))).toBe(true);
    expect(read(`${f.log}.argv`).trim()).toBe(
      `antigravity --debug --usage --model m-fixture --work-dir ${f.wd} --prompt-file headless.retry-001.prompt.md`);
  });

  it("passes model and effort to Sakana Code, accepts large prompts via stdin, and detects auth and usage-limit failures", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const big = `Write \`simulation.py\`.\n${"z".repeat(130_000)}\n`;
    const r = run(f, { AUTOSIM_INTERNAL_AGENT_HARNESS: "sakana", AUTOSIM_INTERNAL_AGENT_EFFORT: "high" }, big);
    expect(r.status).toBe(0);
    expect(existsSync(join(f.wd, "headless.retry-001.meta.json"))).toBe(true);
    expect(read(`${f.log}.argv`).trim()).toBe(
      `sakana --debug --usage --model m-fixture --reasoning-effort high --work-dir ${f.wd} --prompt-file headless.retry-001.prompt.md`);
    expect(read(`${f.log}.prompt.1`)).toBe(big.replace(/\n+$/, ""));

    const limitFixture = fixture({ headless: FAKE_HEADLESS });
    writeFileSync(join(limitFixture.root, "sample.log"),
      `${JSON.stringify({ type: "turn.failed", error: { message: "429 usage_limit_reached: quota exhausted" } })}\n`);
    const limitRes = run(limitFixture, {
      FAKE_MODE: "sample", FAKE_SAMPLE: join(limitFixture.root, "sample.log"), AUTOSIM_INTERNAL_AGENT_HARNESS: "sakana",
    });
    expect(limitRes.status).toBe(75);
    expect(limitRes.stdout.trim().split("\n").at(-1)).toMatch(/^AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT \S+ 429 usage_limit_reached: quota exhausted$/);

    const authFixture = fixture({ headless: FAKE_HEADLESS });
    writeFileSync(join(authFixture.root, "sample.log"),
      `${JSON.stringify({ type: "turn.failed", error: { message: "no API key configured" } })}\n`);
    const authRes = run(authFixture, {
      FAKE_MODE: "sample", FAKE_SAMPLE: join(authFixture.root, "sample.log"), AUTOSIM_INTERNAL_AGENT_HARNESS: "sakana",
    });
    expect(authRes.status).toBe(77);
    expect(authRes.stdout.trim().split("\n").at(-1)).toMatch(/^AUTOSIM_INTERNAL_AGENT_AUTH_FAILED \S+ no API key configured$/);
  });

  it("still runs attempt 1 when AUTOSIM_AGENT_BUDGET_SECONDS is at or below 420", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const r = run(f, { AUTOSIM_AGENT_BUDGET_SECONDS: "60" });
    expect(r.status).toBe(0);
    expect(existsSync(join(f.wd, "claude.retry-001.meta.json"))).toBe(true);
  });

  it("refuses before any call: no model, an unknown agent, an effort headless does not accept", () => {
    for (const [env, message] of [
      [{ AUTOSIM_INTERNAL_AGENT_MODEL: "" }, /no model \(AUTOSIM_INTERNAL_AGENT_MODEL\); name one with --agent claude:<model>/],
      [{ AUTOSIM_INTERNAL_AGENT_HARNESS: "nope" }, /unknown agent 'nope'/],
      [{ AUTOSIM_INTERNAL_AGENT_EFFORT: "max" }, /reasoning effort 'max' is not one the headless CLI accepts/],
    ] as const) {
      const f = fixture({ headless: FAKE_HEADLESS });
      const r = run(f, env as Record<string, string>);
      expect(r.status, JSON.stringify(env)).toBe(78);
      expect(r.stderr).toMatch(message);
      expect(existsSync(`${f.log}.argv`)).toBe(false);
    }
  });

  it("passes Pi a prompt over the argument limit as an @file argument, the attempt's prompt file", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const big = `Write \`simulation.py\`.\n${"y".repeat(130_000)}\n`;
    const r = run(f, { AUTOSIM_INTERNAL_AGENT_HARNESS: "pi" }, big);
    expect(r.status).toBe(0);
    expect(read(`${f.log}.argv`).trim()).toBe(
      `pi --debug --usage --model m-fixture --work-dir ${f.wd} --prompt @headless.retry-001.prompt.md`);
    expect(read(join(f.wd, "headless.retry-001.prompt.md"))).toBe(big.replace(/\n+$/, ""));
    const g = fixture({ headless: FAKE_HEADLESS });
    expect(run(g, { AUTOSIM_INTERNAL_AGENT_HARNESS: "pi" }).status).toBe(0);
    expect(read(`${g.log}.argv`)).toContain("--prompt-file headless.retry-001.prompt.md");
  });

  it("refuses when the headless CLI is missing, and a prompt over the argument limit for opencode, cursor, and antigravity", () => {
    const f = fixture({});
    const nodeOnly = join(f.root, "node-only");
    mkdirSync(nodeOnly);
    symlinkSync(process.execPath, join(nodeOnly, "node"));
    const r = run(f, { PATH: `${nodeOnly}:/usr/bin:/bin`, AUTOSIM_HEADLESS_BIN: join(f.root, "none") });
    expect(r.status).toBe(78);
    expect(r.stderr).toMatch(/headless CLI not found/);
    for (const harness of ["opencode", "antigravity"] as const) {
      const g = fixture({ headless: FAKE_HEADLESS });
      const big = run(g, { AUTOSIM_INTERNAL_AGENT_HARNESS: harness }, "y".repeat(130_000));
      expect(big.status, harness).toBe(78);
      expect(big.stderr, harness).toMatch(/one exec argument, which Linux caps at 131072 bytes/);
    }
  });

  it("ends the call at an authentication refusal: exit 77, the provider's message last on stdout, no retry", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const r = run(f, { FAKE_MODE: "auth" });
    expect(r.status).toBe(77);
    const last = r.stdout.trim().split("\n").at(-1)!;
    expect(last).toMatch(new RegExp(`^AUTOSIM_INTERNAL_AGENT_AUTH_FAILED \\d{4}-\\d\\d-\\d\\dT\\d\\d:\\d\\d:\\d\\dZ ${AUTH_TEXT.replace(/[.]/g, "\\.")}$`));
    expect(r.stderr).toContain(`headless-claude: authentication failed: ${AUTH_TEXT}`);
    expect(read(`${f.log}.argv`).trim().split("\n")).toHaveLength(1);
    expect(JSON.parse(read(join(f.wd, "claude.retry-001.meta.json")))).toMatchObject({ outcome: "auth_failed", exitCode: 1 });
  });

  it("does not read a 401 in a file the agent read as a refusal", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const r = run(f, { FAKE_MODE: "readsauth" });
    expect(r.status).toBe(0);
    expect(r.stdout).toContain("def rollout");
    const g = fixture({ headless: FAKE_HEADLESS });
    const s = run(g, { FAKE_MODE: "readsauthonly", AUTOSIM_AGENT_BUDGET_SECONDS: "15" });
    expect(s.status).toBe(0);
    expect(s.stdout).not.toContain("AUTOSIM_INTERNAL_AGENT_AUTH_FAILED");
    expect(JSON.parse(read(join(g.wd, "claude.retry-001.meta.json"))).outcome).toBe("no_candidate");
  });

  it("does not read the agent's own text as an authentication refusal", () => {
    // A generation call that ends without simulation.py, whose text mentions a 403: no refusal, retried as empty.
    const f = fixture({ headless: FAKE_HEADLESS });
    const r = run(f, { FAKE_MODE: "prose403", PROSE_403, AUTOSIM_AGENT_BUDGET_SECONDS: "15" });
    expect(r.status).toBe(0);
    expect(r.stdout).not.toContain("AUTOSIM_INTERNAL_AGENT_AUTH_FAILED");
    expect(JSON.parse(read(join(f.wd, "claude.retry-001.meta.json"))).outcome).toBe("no_candidate");
    // A call that writes text, whose reply came only in the final message and mentions a 403: salvaged.
    const g = fixture({ headless: FAKE_HEADLESS });
    const s = run(g, { FAKE_MODE: "prose403", PROSE_403, AUTOSIM_INTERNAL_AGENT_REPLY_FILE: "reply.md" });
    expect(s.status).toBe(0);
    expect(read(join(g.wd, "reply.md"))).toBe(`${PROSE_403}\n`);
    expect(s.stdout.startsWith(PROSE_403)).toBe(true);
    expect(JSON.parse(read(join(g.wd, "claude.retry-001.meta.json"))).outcome).toBe("solution");
  });

  it("reads a refusal from a provider error event or a plain error line of the agent CLI, also in a call that writes text", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const r = run(f, { FAKE_MODE: "codexauth", AUTOSIM_INTERNAL_AGENT_HARNESS: "codex" });
    expect(r.status).toBe(77);
    expect(r.stdout.trim().split("\n").at(-1)).toMatch(/^AUTOSIM_INTERNAL_AGENT_AUTH_FAILED \S+ unexpected status 401 Unauthorized: Missing bearer authentication in header$/);
    const g = fixture({ headless: FAKE_HEADLESS });
    const s = run(g, { FAKE_MODE: "plainauth" });
    expect(s.status).toBe(77);
    expect(s.stdout.trim().split("\n").at(-1)).toMatch(/^AUTOSIM_INTERNAL_AGENT_AUTH_FAILED \S+ API Error: 401 .*Please run \/login$/);
    // The final message of a refused call holds the provider's text: it is not salvaged as the reply.
    const h = fixture({ headless: FAKE_HEADLESS });
    const t = run(h, { FAKE_MODE: "auth", AUTOSIM_INTERNAL_AGENT_REPLY_FILE: "reply.md" });
    expect(t.status).toBe(77);
    expect(t.stdout.trim().split("\n").at(-1)).toContain(`Z ${AUTH_TEXT}`);
    expect(existsSync(join(h.wd, "reply.md"))).toBe(false);
  });

  it("names an agent CLI that exited non-zero on every attempt, with its last error", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const r = run(f, { FAKE_MODE: "crash", AUTOSIM_AGENT_BUDGET_SECONDS: "15" }, undefined, { BACKOFF0: "1" });
    expect(r.status).toBe(0);
    const attempts = read(`${f.log}.argv`).trim().split("\n").length;
    expect(r.stdout.trim().split("\n").at(-1)).toBe(
      `AUTOSIM_INTERNAL_AGENT_CRASHED provider=headless-claude attempts=${attempts} exit=1 API Error: 529 Overloaded`);
  });

  it("gives one attempt the larger cap and idle limit of a larger budget", () => {
    const cap = (budget: string): number => {
      const f = fixture({ headless: FAKE_HEADLESS });
      expect(run(f, { AUTOSIM_AGENT_BUDGET_SECONDS: budget }).status).toBe(0);
      return JSON.parse(read(join(f.wd, "claude.retry-001.meta.json"))).timeoutSeconds as number;
    };
    expect(cap("900")).toBe(720);
    expect(cap("1200")).toBe(1020);
    expect(cap("300")).toBe(300);
    // An attempt silent for 4 s: stopped at the idle limit of 3 s, kept at twice the default budget (6 s).
    const slow = (budget: string): string => {
      const f = fixture({ headless: FAKE_HEADLESS });
      run(f, { FAKE_MODE: "slow", AUTOSIM_AGENT_BUDGET_SECONDS: budget }, undefined, { IDLEMAX: "3" });
      return JSON.parse(read(join(f.wd, "claude.retry-001.meta.json"))).outcome as string;
    };
    expect(slow("12")).toBe("stalled");
    expect(slow("1800")).toBe("solution");
  }, 60_000);

  it("reports a headless CLI that could not be executed and does not retry it", () => {
    const f = fixture({ headless: "echo 'spawn claude ENOENT' >&2; exit 127" });
    const r = run(f);
    expect(r.stdout).toMatch(/^AUTOSIM_INTERNAL_AGENT_EXEC_FAILED provider=headless-claude attempt=1 prompt_bytes=\d+ spawn claude ENOENT$/m);
    expect(JSON.parse(read(join(f.wd, "claude.retry-001.meta.json"))).outcome).toBe("exec_failed");
    expect(existsSync(join(f.wd, "claude.retry-002.meta.json"))).toBe(false);
  });
});

// Logs of the headless CLI (`headless <agent> --debug --usage`, stdout and stderr) recorded with the
// model name `autosim-no-such-model`; the Claude Code events are shortened to the fields that matter.
const MODEL_404 = {
  claude: [
    '[claude-code:unrecognized_model] {"model":"autosim-no-such-model","query_source":"sdk"}',
    '{"type":"assistant","message":{"id":"1148ba78-6748-4884-a161-48ce9e25b8cb","container":null,"model":"<synthetic>","role":"assistant","stop_reason":"stop_sequence","type":"message","usage":{"input_tokens":0,"output_tokens":0},"content":[{"type":"text","text":"There\'s an issue with the selected model (autosim-no-such-model). It may not exist or you may not have access to it. Run --model to pick a different model."}]},"parent_tool_use_id":null,"session_id":"71e15c0c-a558-4fe6-8e8f-dea9cf76f774","error":"model_not_found","request_id":"req_011ChkCHpMmiM1CzCZ5YekNC","is_api_error_message":true,"api_error_status":404,"api_error_type":"not_found_error"}',
    '{"total_cost_usd":0,"usage":{"input_tokens":0,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":0},"terminal_reason":"api_error","is_error":true,"num_turns":1,"subtype":"success","api_error_status":404,"api_error_type":"not_found_error","result":"There\'s an issue with the selected model (autosim-no-such-model). It may not exist or you may not have access to it. Run --model to pick a different model.","type":"result","duration_ms":1811}',
    "--- final message ---",
    "There's an issue with the selected model (autosim-no-such-model). It may not exist or you may not have access to it. Run --model to pick a different model.",
    '{"usage":{"agent":"claude","provider":"anthropic","model":"autosim-no-such-model","inputTokens":0,"cacheReadTokens":0,"cacheWriteTokens":0,"outputTokens":0,"reasoningOutputTokens":0,"totalTokens":0}}',
  ],
  codex: [
    '{"type":"thread.started","thread_id":"01a24a92-f7c1-7733-9ce4-783b9590025d"}',
    '{"type":"item.completed","item":{"id":"item_0","type":"error","message":"Model metadata for `autosim-no-such-model` not found. Defaulting to fallback metadata; this can degrade performance and cause issues."}}',
    '{"type":"turn.started"}',
    '{"type":"error","message":"The \'autosim-no-such-model\' model is not supported when using Codex with a ChatGPT account."}',
    '{"type":"turn.failed","error":{"message":"The \'autosim-no-such-model\' model is not supported when using Codex with a ChatGPT account."}}',
    "headless: codex error: error: The 'autosim-no-such-model' model is not supported when using Codex with a ChatGPT account.",
  ],
  opencode: [
    '{"type":"error","timestamp":1796547478507,"sessionID":"ses_db56cfc6dffe4UmE3Qeo59zL7N","error":{"name":"UnknownError","data":{"message":"Model not found: autosim-no-such-model/."}}}',
    '{"type":"error","timestamp":1796547478507,"sessionID":"ses_db56cfc6dffe4UmE3Qeo59zL7N","error":{"name":"UnknownError","data":{"message":"Unexpected server error. Check server logs for details.","ref":"err_d1711ebe"}}}',
    "headless: opencode error: UnknownError: Model not found: autosim-no-such-model/.",
  ],
  pi: ['Error: Model "autosim-no-such-model" not found. Use --list-models to see available models.'],
} as const;

describe("adapters/headless.sh on a model the agent does not know", () => {
  const sample = (f: Fixture, lines: readonly string[]): string => {
    const path = join(f.root, "sample.log");
    writeFileSync(path, lines.join("\n") + "\n");
    return path;
  };
  const expected = {
    claude: "There's an issue with the selected model (autosim-no-such-model). It may not exist or you may not have access to it. Run --model to pick a different model.",
    codex: "The 'autosim-no-such-model' model is not supported when using Codex with a ChatGPT account.",
    opencode: "Model not found: autosim-no-such-model/.",
    pi: 'Error: Model "autosim-no-such-model" not found. Use --list-models to see available models.',
  } as const;

  for (const harness of ["claude", "codex", "opencode", "pi"] as const) {
    it(`ends the call at the recorded ${harness} refusal: exit 78, the message last on stdout, no retry`, () => {
      const f = fixture({ headless: FAKE_HEADLESS });
      const r = run(f, { FAKE_MODE: "sample", FAKE_SAMPLE: sample(f, MODEL_404[harness]), AUTOSIM_INTERNAL_AGENT_HARNESS: harness });
      expect(r.status).toBe(78);
      expect(r.stdout.trim().split("\n").at(-1)).toBe(
        `AUTOSIM_INTERNAL_AGENT_MODEL_NOT_FOUND ${/\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ/.exec(r.stdout)![0]} ${expected[harness]}`);
      expect(r.stderr).toContain(`headless-${harness}: model not found: ${expected[harness]}`);
      expect(read(`${f.log}.argv`).trim().split("\n")).toHaveLength(1);
      const stem = harness === "claude" || harness === "codex" ? harness : "headless";
      expect(JSON.parse(read(join(f.wd, `${stem}.retry-001.meta.json`))).outcome).toBe("model_not_found");
    });
  }

  it("does not salvage the refusal of a call that writes text as its reply", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const r = run(f, { FAKE_MODE: "sample", FAKE_SAMPLE: sample(f, MODEL_404.claude), AUTOSIM_INTERNAL_AGENT_REPLY_FILE: "reply.md" });
    expect(r.status).toBe(78);
    expect(existsSync(join(f.wd, "reply.md"))).toBe(false);
  });

  it("goes on after Codex's metadata warning for a model it can still use", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const r = run(f, { FAKE_MODE: "samplefile", FAKE_SAMPLE: sample(f, MODEL_404.codex.slice(0, 3)), AUTOSIM_INTERNAL_AGENT_HARNESS: "codex" });
    expect(r.status).toBe(0);
    expect(r.stdout).toContain("def rollout");
    expect(r.stdout).not.toContain("AUTOSIM_INTERNAL_AGENT_MODEL_NOT_FOUND");
  });

  it("does not read the agent's own text as a missing model", () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const prose = "Model not found in the reference paper, and the model is not supported by the data, so I wrote no program.";
    const r = run(f, { FAKE_MODE: "prose403", PROSE_403: prose, AUTOSIM_AGENT_BUDGET_SECONDS: "15" });
    expect(r.status).toBe(0);
    expect(r.stdout).not.toContain("AUTOSIM_INTERNAL_AGENT_MODEL_NOT_FOUND");
    expect(JSON.parse(read(join(f.wd, "claude.retry-001.meta.json"))).outcome).toBe("no_candidate");
  });
});

describe("an agent spec through a call", () => {
  it("spawns the adapter for `claude:<model>@high` and records model, effort, cached input and turns", async () => {
    const f = fixture({ headless: FAKE_HEADLESS });
    const adapter = adapterCopy(f.root);
    const out = await runAuxCall({
      agent: "claude:m-fixture@high", prompt: "# task\nWrite reply.md.\n", label: "summary", sandbox: false,
      env: { PATH: `${f.bin}:${process.env.PATH ?? ""}`, HOME: f.root, FAKE: f.log, AUTOSIM_HEADLESS_BIN: join(f.bin, "headless"),
        AUTOSIM_TEST_ADAPTER_DIR: dirname(adapter) },
    });
    expect(out.text).toContain("the reply");
    expect(read(`${f.log}.argv`)).toContain("claude --debug --usage --model m-fixture --reasoning-effort high");
    const attempt = out.providerRounds.flatMap((r) => r.attempts)[0]!;
    expect(attempt).toMatchObject({ provider: "claude", model: "m-fixture", reasoningEffort: "high", manifestStatus: "verified" });
    expect(attempt.tokens).toMatchObject({ inputTokens: 115, cachedInputTokens: 100, outputTokens: 7 });
    expect(out.usage).toMatchObject({ model: "m-fixture", effort: "high", inputTokens: 115, cachedInputTokens: 100, turns: 2 });
    expect(out.provenance.components.slice(0, 2)).toMatchObject([
      { kind: "wrapper", path: adapter }, { kind: "wrapper_dependency", path: join(f.bin, "headless"), version: "9.9.9" },
    ]);
  });
});

// The real headless CLI: the package's dependency, or AUTOSIM_TEST_HEADLESS. It starts the fake
// harness binaries below from PATH; nothing reaches a provider.
const REAL_HEADLESS = process.env.AUTOSIM_TEST_HEADLESS || headlessBinary({ PATH: "" });

const FAKE_CLAUDE = [
  '[ "${1:-}" = --version ] && { echo "9.9.9 (fake)"; exit 0; }',
  '[ "${1:-}" = auth ] && { echo \'{"loggedIn":false}\'; exit 1; }',
  'printf \'%s\\n\' "$*" > "$FAKE.claude.argv"',
  'cat > "$FAKE.claude.stdin"',
  PROGRAM,
  'printf \'{"type":"system","subtype":"init","model":"claude-fixture","session_id":"0123456789abcdef0123"}\\n\'',
  'printf \'{"type":"assistant","message":{"model":"claude-fixture","content":[{"type":"text","text":"done"}]}}\\n\'',
  'printf \'{"type":"result","subtype":"success","is_error":false,"result":"done","num_turns":1,"usage":{"input_tokens":10,"cache_creation_input_tokens":5,"cache_read_input_tokens":100,"output_tokens":7}}\\n\'',
].join("\n");

const FAKE_CODEX = [
  '[ "${1:-}" = --version ] && { echo "codex-cli 9.9.9"; exit 0; }',
  '[ "${1:-}" = login ] && { echo "Not logged in"; exit 1; }',
  'printf \'%s\\n\' "$*" > "$FAKE.codex.argv"',
  'cat > "$FAKE.codex.stdin"',
  PROGRAM,
  'printf \'{"type":"thread.started","thread_id":"01990000-aaaa-7bbb-8ccc-0123456789ab"}\\n\'',
  'printf \'{"type":"turn.started"}\\n\'',
  'printf \'{"type":"item.completed","item":{"id":"i0","type":"agent_message","text":"done"}}\\n\'',
  'printf \'{"type":"turn.completed","usage":{"input_tokens":1000,"cached_input_tokens":800,"output_tokens":50,"reasoning_output_tokens":20}}\\n\'',
].join("\n");

const FAKE_SAKANA = [
  '[ "${1:-}" = --version ] && { echo "sakana 0.2.1"; exit 0; }',
  'printf \'%s\\n\' "$*" > "$FAKE.sakana.argv"',
  'cat > "$FAKE.sakana.stdin"',
  PROGRAM,
  'printf \'{"type":"thread.started","thread_id":"0001795543200-00c0ffee"}\\n\'',
  'printf \'{"type":"turn.started"}\\n\'',
  'printf \'{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"done"}}\\n\'',
  'printf \'{"type":"turn.completed","usage":{"input_tokens":1000,"cached_input_tokens":800,"output_tokens":50,"reasoning_output_tokens":0,"context_tokens":200}}\\n\'',
].join("\n");

describe.skipIf(!REAL_HEADLESS)("the real headless CLI", () => {
  for (const harness of ["claude", "codex", "sakana"] as const) {
    it(`runs ${harness} with the model and effort, the prompt on stdin, and returns the program and tokens`, () => {
      const f = fixture({ claude: FAKE_CLAUDE, codex: FAKE_CODEX, sakana: FAKE_SAKANA });
      const r = run(f, {
        AUTOSIM_HEADLESS_BIN: REAL_HEADLESS!, AUTOSIM_INTERNAL_AGENT_HARNESS: harness, AUTOSIM_INTERNAL_AGENT_MODEL: "model-x", AUTOSIM_INTERNAL_AGENT_EFFORT: "high",
        CODEX_HOME: join(f.root, "codexhome"), CLAUDE_CONFIG_DIR: join(f.root, "claudehome"), SAKANA_HOME: join(f.root, "sakanahome"),
      });
      expect(r.status, r.stderr).toBe(0);
      expect(r.stdout).toContain("```python\ndef rollout(initial_window, scalars, dt, n_steps):");
      const argv = read(`${f.log}.${harness}.argv`);
      expect(argv).toContain("model-x");
      expect(argv).toMatch(harness === "codex" ? /model_reasoning_effort="high"/ : /--effort high/);
      expect(read(`${f.log}.${harness}.stdin`)).toBe("Write `simulation.py`.");
      expect(r.stdout.trim().split("\n").at(-1)).toMatch(/^\{"input_tokens": \d+, "output_tokens": \d+\}$/);
    }, 60_000);
  }
});
