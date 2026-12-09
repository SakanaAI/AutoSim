/**
 * The AUXILIARY call plumbing — measured on what the spawned process actually received.
 *
 * The two new calls are the easiest place in the framework to open a leak, because they are the two
 * places where an agent's FREE PROSE becomes durable KB content. Two invariants are asserted here
 * against a real spawned process rather than against the code's intent:
 *
 *  1. `AUTOSIM_INTERNAL_AGENT_SHIM=1` is set unconditionally — it is what filters every `autosim` read to
 *     train+val, so a call without it answers with held-out splits;
 *  2. output is REDACTED before it is returned, because it becomes a stored description, a log entry
 *     or a simulation summary — durable text, not an archived transcript.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  chmodSync, existsSync, mkdtempSync, mkdirSync, readFileSync, realpathSync, rmSync, writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { AUX_RECORD_CAP, capAuxRecord, runAuxCall } from "./auxCall.js";
import { agentScratchDir, bwrapAvailable } from "./agentSandbox.js";
import { KB } from "../kb/store.js";

let binDir: string;
let dump: string;

const REAL = "layer_ds";

describe.skipIf(process.platform === "win32")("runAuxCall", () => {
  beforeAll(() => {
    binDir = mkdtempSync(join(tmpdir(), "autosim-auxbin-"));
    dump = mkdtempSync(join(tmpdir(), "autosim-auxdump-"));
    const p = join(binDir, "aux-dump");
    writeFileSync(p, [
      "#!/bin/sh",
      'cat > "$AUTOSIM_TEST_DUMP/stdin.txt"',
      'env | sort > "$AUTOSIM_TEST_DUMP/env.txt"',
      'cp PROMPT.md "$AUTOSIM_TEST_DUMP/prompt.md"',
      // echo the credential back, exactly as a real wrapper's diagnostic output does
      'printf "reply body; credential=%s\\n" "$ARBITRARY_VENDOR_CRED"',
      "",
    ].join("\n"));
    chmodSync(p, 0o755);
  });
  afterAll(() => {
    rmSync(binDir, { recursive: true, force: true });
    rmSync(dump, { recursive: true, force: true });
  });

  const call = (over: Parameters<typeof runAuxCall>[0] extends infer T ? Partial<T> : never = {}) =>
    runAuxCall({
      agent: "aux-dump",
      prompt: `# Task for ${REAL}\n`,
      label: "selection",
      sandbox: false,
      env: { PATH: `${binDir}:${process.env.PATH ?? ""}`, AUTOSIM_TEST_DUMP: dump },
      ...over,
    } as Parameters<typeof runAuxCall>[0]);

  it("sets AUTOSIM_INTERNAL_AGENT_SHIM=1 unconditionally — the split filter is not optional", async () => {
    await call();
    expect(readFileSync(join(dump, "env.txt"), "utf8")).toContain("AUTOSIM_INTERNAL_AGENT_SHIM=1");
  });

  it("sends the prompt with the dataset id", async () => {
    const out = await call();
    expect(out.prompt).toContain(REAL);
  });

  it("REDACTS an injected credential out of the reply before returning it", async () => {
    // The reply becomes a stored dataset description / development-log entry / simulation summary.
    // A wrapper that echoes its provider credential would otherwise write it into the KB forever.
    const out = await call({ secretEnv: { ARBITRARY_VENDOR_CRED: "vendor-secret-value-24680" } });
    expect(out.text).toContain("reply body");                     // the useful part survives…
    expect(out.text).not.toContain("vendor-secret-value-24680");  // …and the secret does not
    expect(out.text).toContain("[REDACTED:ARBITRARY_VENDOR_CRED]");
  });

  it("REFUSES to send a prompt that carries an injected credential", async () => {
    // Sending it is not a degraded outcome, so unlike every other failure here this one throws.
    await expect(call({
      prompt: "the key is vendor-secret-value-24680",
      secretEnv: { ARBITRARY_VENDOR_CRED: "vendor-secret-value-24680" },
    })).rejects.toThrow(/refusing to send a selection prompt/);
  });

  it("reports a NON-ZERO exit as a failure instead of throwing", async () => {
    const failing = join(binDir, "aux-fail");
    writeFileSync(failing, "#!/bin/sh\ncat >/dev/null\nexit 3\n");
    chmodSync(failing, 0o755);
    const out = await call({ agent: "aux-fail" });
    expect(out.failure).toMatch(/exited 3/);
  });

  it("reports EMPTY output as a failure — a silent success is the worse outcome", async () => {
    const silent = join(binDir, "aux-silent");
    writeFileSync(silent, "#!/bin/sh\ncat >/dev/null\nexit 0\n");
    chmodSync(silent, 0o755);
    const out = await call({ agent: "aux-silent" });
    expect(out.failure).toMatch(/produced no output/);
  });

  it("records provenance and the prompt bytes that were actually sent", async () => {
    const out = await call();
    expect(out.provenance.logicalCommand).toBe("aux-dump");
    expect(out.provenance.exitCode).toBe(0);
    expect(out.prompt).toBe(`# Task for ${REAL}\n`);
    expect(out.durationMs).toBeGreaterThanOrEqual(0);
  });

  it("leaves no working directory behind", async () => {
    const out = await call();
    expect(out.failure).toBeNull();
    // The workdir is created under the per-run agent scratch directory and removed in a finally
    // block. The agent printed its own cwd, so the directory checked is the one that was used; the
    // node's shared scratch root is not inspected, because other runs on the node own entries there.
    const pwd = /^PWD=(.*)$/m.exec(readFileSync(join(dump, "env.txt"), "utf8"))?.[1];
    expect(pwd, "the agent did not report its working directory").toBeDefined();
    expect(pwd!.startsWith(realpathSync(agentScratchDir()) + "/"), pwd).toBe(true);
    expect(existsSync(pwd!)).toBe(false);
    const { readdirSync } = await import("node:fs");
    const leftovers = readdirSync(agentScratchDir()).filter((n) => n.startsWith("autosim-selection-"));
    expect(leftovers).toEqual([]);
  });

  it("does not install a KB shim unless a kbPath is given", async () => {
    await call();
    expect(readFileSync(join(dump, "env.txt"), "utf8")).not.toContain("AUTOSIM_INTERNAL_KB=");
  });

  it("installs a READ-ONLY shim when a kbPath IS given", async () => {
    const kbDir = mkdtempSync(join(tmpdir(), "autosim-auxkb-"));
    mkdirSync(join(kbDir, "x"), { recursive: true });
    await call({ kbPath: join(kbDir, "kb.sqlite") });
    const env = readFileSync(join(dump, "env.txt"), "utf8");
    expect(env).toContain("AUTOSIM_INTERNAL_KB=");
    rmSync(kbDir, { recursive: true, force: true });
  });

  // ── the REPLY FILE contract ────────────────────────────────────────────────────────────────────
  //
  // Why these exist: the adapter (`adapters/headless.sh`) prints a fenced rollout program on stdout and
  // nothing else when no reply file is named; the harness's real output goes to its working log.
  // `aux-wrapper` below is that shape exactly, so a test that passes against it catches a call that
  // reads its reply from stdout.

  const script = (name: string, body: string[]): string => {
    const p = join(binDir, name);
    writeFileSync(p, ["#!/bin/sh", ...body, ""].join("\n"));
    chmodSync(p, 0o755);
    return name;
  };

  it("READS THE REPLY FROM THE FILE, not from a wrapper's program-shaped stdout", async () => {
    // The regression in one test. Both channels carry text; only one of them is the answer.
    script("aux-wrapper", [
      "cat >/dev/null",
      "printf '### DESCRIPTION\\nthe real reply\\n' > reply.md",
      // a wrapper that prints the solution file fenced on stdout
      "printf '```julia\\nfunction rollout(w, s, dt, n)\\nend\\n```\\n'",
    ]);
    const out = await call({ agent: "aux-wrapper" });
    expect(out.text).toContain("the real reply");
    expect(out.text).not.toContain("function rollout");
    expect(out.replySource).toBe("file");
    expect(out.failure).toBeNull();
  });

  it("names the reply file and the call in the environment the wrapper reads", async () => {
    await call({ label: "summary" });
    const env = readFileSync(join(dump, "env.txt"), "utf8");
    expect(env).toContain("AUTOSIM_INTERNAL_AGENT_REPLY_FILE=reply.md");
    expect(env).toContain("AUTOSIM_INTERNAL_AGENT_CALL=summary");
  });

  it("FALLS BACK to stdout when the agent wrote no file", async () => {
    // Guard the guard: the file must be preferred BECAUSE it exists, not always.
    const out = await call();
    expect(out.text).toContain("reply body");
    expect(out.replySource).toBe("stdout");
  });

  it("REDACTS the reply FILE — durable bytes, not just stdout", async () => {
    // The file is the channel now, so the credential guard has to be on it. A redaction that only
    // covered stdout would have moved the leak rather than fixed it.
    script("aux-leaky-file", [
      "cat >/dev/null",
      'printf "reply body; credential=%s\\n" "$ARBITRARY_VENDOR_CRED" > reply.md',
    ]);
    const out = await call({
      agent: "aux-leaky-file", secretEnv: { ARBITRARY_VENDOR_CRED: "vendor-secret-value-24680" },
    });
    expect(out.replySource).toBe("file");
    expect(out.text).toContain("reply body");
    expect(out.text).not.toContain("vendor-secret-value-24680");
    expect(out.text).toContain("[REDACTED:ARBITRARY_VENDOR_CRED]");
  });

  it("harvests the agent's working log, redacted — the audit surface", async () => {
    script("aux-logger", [
      "cat >/dev/null",
      'printf "tool call: autosim simulation show d-s001\\nkey=%s\\n" "$ARBITRARY_VENDOR_CRED" > codex.log',
      "printf 'reply\\n' > reply.md",
    ]);
    const out = await call({
      agent: "aux-logger", secretEnv: { ARBITRARY_VENDOR_CRED: "vendor-secret-value-24680" },
    });
    expect(out.agentLog).toContain("autosim simulation show d-s001");
    expect(out.agentLog).not.toContain("vendor-secret-value-24680");
  });

  it("returns a null log when the wrapper wrote none — absence is recorded, not faked", async () => {
    const out = await call();
    expect(out.agentLog).toBeNull();
  });

  it("keeps a session rollout of 4.5 million characters and its working log whole", async () => {
    // The bundle copies are the only record of an auxiliary session once the call returns, so an
    // integrity scan needs every line. The rollout (about 4,500,000 characters) is above the
    // generation call's 4,000,000-character read cap; the log is about 400,000 characters.
    const fixture = mkdtempSync(join(tmpdir(), "autosim-auxrecord-"));
    try {
      const jsonl = (n: number, pad: number) => Array.from({ length: n }, (_, i) =>
        JSON.stringify({ ordinal: i, payload: `cmd-${i} ${"x".repeat(pad)}` })).join("\n") + "\n";
      const rollout = jsonl(30_000, 130);
      const log = jsonl(3_000, 110);
      expect(rollout.length).toBeGreaterThan(4_000_000);
      expect(log.length).toBeGreaterThan(256_000);
      writeFileSync(join(fixture, "codex.rollout.jsonl"), rollout);
      writeFileSync(join(fixture, "codex.log"), log);
      script("aux-bigrecords", [
        "cat >/dev/null",
        'cp "$AUTOSIM_TEST_FIXTURE/codex.rollout.jsonl" codex.rollout.jsonl',
        'cp "$AUTOSIM_TEST_FIXTURE/codex.log" codex.log',
        "printf 'reply\\n' > reply.md",
      ]);
      const out = await call({
        agent: "aux-bigrecords",
        env: { PATH: `${binDir}:${process.env.PATH ?? ""}`, AUTOSIM_TEST_DUMP: dump, AUTOSIM_TEST_FIXTURE: fixture },
      });
      expect(out.failure).toBeNull();
      // Precondition: the records were harvested at all.
      expect(out.rolloutLog).not.toBeNull();
      expect(out.agentLog).not.toBeNull();
      expect(out.rolloutLog).toBe(rollout);
      expect(out.agentLog).toBe(log);
      expect(out.rolloutLog).not.toContain("middle omitted");
      const ordinals = out.rolloutLog!.trim().split("\n").map((l) => JSON.parse(l).ordinal);
      expect(ordinals).toEqual(Array.from({ length: 30_000 }, (_, i) => i));
    } finally {
      rmSync(fixture, { recursive: true, force: true });
    }
  });

  it("harvests every provider session of both rounds when the repair round fires", async () => {
    // Round 1 makes three wrapper attempts (an empty exit, a stall, a served turn whose reply has
    // no section); the repair round's wrapper restarts at retry-001. Before rounds were harvested,
    // round 2 overwrote round 1's files and only its own session reached the bundle.
    const meta = 'meta() { printf \'{"schemaVersion":1,"attemptId":"%s","retry":%s,' +
      '"startedAtEpoch":100,"endedAtEpoch":101,"durationSeconds":1,"timeoutSeconds":60,' +
      '"timedOut":false,"stalled":%s,"exitCode":0,"outcome":"%s"}\\n\' ' +
      '"$AUTOSIM_INTERNAL_ATTEMPT_ID" "$2" "$4" "$3" > "$1.meta.json"; }';
    script("aux-rounds", [
      "cat >/dev/null",
      meta,
      "if [ -f PROMPT_REPAIR.md ]; then",
      "  s=codex.retry-001",
      "  printf 'round2-attempt1-log\\n' > $s.log; printf 'round2-attempt1-rollout\\n' > $s.rollout.jsonl",
      "  meta $s 1 solution false",
      "  ln -sf $s.log codex.log; cp $s.rollout.jsonl codex.rollout.jsonl",
      "  printf 'PARENT: d-s001\\n' > reply.md",
      "else",
      "  for n in 1 2 3; do s=codex.retry-00$n;",
      "    printf 'round1-attempt%s-log\\n' $n > $s.log; printf 'round1-attempt%s-rollout\\n' $n > $s.rollout.jsonl;",
      "  done",
      "  meta codex.retry-001 1 no_candidate false",
      "  meta codex.retry-002 2 stalled true",
      "  meta codex.retry-003 3 solution false",
      "  ln -sf codex.retry-003.log codex.log; cp codex.retry-003.rollout.jsonl codex.rollout.jsonl",
      "  printf 'no section here\\n' > reply.md",
      "fi",
    ]);
    const out = await call({
      agent: "aux-rounds", attemptId: "att-rounds",
      usable: (t: string) => t.includes("PARENT:"), repairPrompt: "repair: write a PARENT section",
    });
    expect(out.attempts).toBe(2);
    expect(out.text).toContain("PARENT: d-s001");
    const seen = out.providerRounds.map((r) => ({
      round: r.round,
      attempts: r.attempts.map((a) => [a.retry, a.log?.trim(), a.rolloutLog?.trim(), a.manifestStatus]),
    }));
    expect(seen).toEqual([
      { round: 1, attempts: [
        [1, "round1-attempt1-log", "round1-attempt1-rollout", "verified"],
        [2, "round1-attempt2-log", "round1-attempt2-rollout", "verified"],
        [3, "round1-attempt3-log", "round1-attempt3-rollout", "verified"],
      ] },
      // Exactly one attempt: round 1's retry-002 and retry-003 were removed before round 2 ran.
      { round: 2, attempts: [[1, "round2-attempt1-log", "round2-attempt1-rollout", "verified"]] },
    ]);
    expect(out.wrapperAttempts).toEqual({
      rounds: 2, attempts: 4, served: 2, stalled: 1, timedOut: 0, rejected: 1, unverified: 0,
      outcomes: { no_candidate: 1, stalled: 1, solution: 2 },
    });
    // The single-file fields stay the last session.
    expect(out.agentLog?.trim()).toBe("round2-attempt1-log");
    expect(out.rolloutLog?.trim()).toBe("round2-attempt1-rollout");
  });

  it("records one round with its wrapper attempts when no repair is needed", async () => {
    script("aux-oneround", [
      "cat >/dev/null",
      "printf 'only-session-log\\n' > codex.log",
      "printf 'reply\\n' > reply.md",
    ]);
    const out = await call({ agent: "aux-oneround" });
    expect(out.attempts).toBe(1);
    expect(out.providerRounds).toHaveLength(1);
    expect(out.providerRounds[0]!.attempts.map((a) => a.log?.trim())).toEqual(["only-session-log"]);
    // A fixed-name log has no wrapper manifest: counted, with its outcome unknown.
    expect(out.wrapperAttempts).toMatchObject({ rounds: 1, attempts: 1, unverified: 1 });
  });

  // ── the bounded repair round ───────────────────────────────────────────────────────────────────

  it("REPAIRS ONCE when the reply is unusable, and the repair's answer wins", async () => {
    const counter = join(dump, "calls.txt");
    rmSync(counter, { force: true });
    script("aux-twice", [
      "cat >/dev/null",
      'printf "x" >> "$AUTOSIM_TEST_DUMP/calls.txt"',
      'n=$(wc -c < "$AUTOSIM_TEST_DUMP/calls.txt" | tr -d " ")',
      '[ -f PROMPT_REPAIR.md ] && cp PROMPT_REPAIR.md "$AUTOSIM_TEST_DUMP/repair.md"',
      'if [ "$n" = "1" ]; then printf "no sections here\\n" > reply.md;',
      'else printf "### NOTES\\nrepaired answer\\n" > reply.md; fi',
    ]);
    const out = await call({
      agent: "aux-twice",
      usable: (t: string) => t.includes("### NOTES"),
      repairPrompt: "REPAIR BANNER\n\noriginal task",
    });
    expect(out.attempts).toBe(2);
    expect(out.text).toContain("repaired answer");
    expect(out.repairPrompt).toContain("REPAIR BANNER");
    // the wrapper's own repair channel was used — no wrapper change needed to deliver it
    expect(readFileSync(join(dump, "repair.md"), "utf8")).toContain("REPAIR BANNER");
    // exactly ONE repair: this is an observe/repair round, not a retry-until-success loop
    expect(readFileSync(counter, "utf8")).toBe("xx");
  });

  it("does NOT repair a usable reply — guard the guard", async () => {
    const counter = join(dump, "calls.txt");
    rmSync(counter, { force: true });
    script("aux-once", [
      "cat >/dev/null",
      'printf "x" >> "$AUTOSIM_TEST_DUMP/calls.txt"',
      'printf "### NOTES\\nfine first time\\n" > reply.md',
    ]);
    const out = await call({
      agent: "aux-once",
      usable: (t: string) => t.includes("### NOTES"),
      repairPrompt: "REPAIR BANNER",
    });
    expect(out.attempts).toBe(1);
    expect(out.repairPrompt).toBeNull();
    expect(readFileSync(counter, "utf8")).toBe("x");
  });

  it("a repair that returns NOTHING does not destroy the first reply", async () => {
    // A repair round must never be worse than not running one. The first answer was off-shape, not
    // absent, and the caller's parser is per-field.
    const counter = join(dump, "calls.txt");
    rmSync(counter, { force: true });
    script("aux-fade", [
      "cat >/dev/null",
      'printf "x" >> "$AUTOSIM_TEST_DUMP/calls.txt"',
      'n=$(wc -c < "$AUTOSIM_TEST_DUMP/calls.txt" | tr -d " ")',
      '[ "$n" = "1" ] && printf "partial but real\\n" > reply.md',
      "exit 0",
    ]);
    const out = await call({
      agent: "aux-fade",
      usable: (t: string) => t.includes("### NOTES"),
      repairPrompt: "REPAIR BANNER",
    });
    expect(out.attempts).toBe(2);
    expect(out.text).toContain("partial but real");
  });

  it("clears the stale reply before the repair round, so a silent repair cannot look successful", async () => {
    // The repair reuses the workdir — that is how PROMPT_REPAIR.md reaches the wrapper — so the
    // first attempt's file is sitting right there when the second one starts. Asserted at the
    // SECOND attempt's own entry rather than on the returned text, because the returned text is the
    // same either way and would make this test pass vacuously.
    rmSync(join(dump, "saw.txt"), { force: true });
    script("aux-stale", [
      "cat >/dev/null",
      'if [ -f PROMPT_REPAIR.md ]; then',
      '  { [ -f reply.md ] && printf "stale\\n" || printf "clean\\n"; } > "$AUTOSIM_TEST_DUMP/saw.txt"',
      '  exit 0',
      "fi",
      'printf "first attempt only\\n" > reply.md',
    ]);
    const out = await call({
      agent: "aux-stale",
      usable: (t: string) => t.includes("### NOTES"),
      repairPrompt: "REPAIR BANNER",
    });
    expect(out.attempts).toBe(2);
    expect(readFileSync(join(dump, "saw.txt"), "utf8").trim()).toBe("clean");
    // the first reply is still what is returned — it is all there is, and losing it would make the
    // repair round strictly harmful
    expect(out.text).toContain("first attempt only");
  });

  it("REFUSES to send a repair prompt carrying an injected credential", async () => {
    script("aux-unusable", ["cat >/dev/null", 'printf "nope\\n" > reply.md']);
    await expect(call({
      agent: "aux-unusable",
      usable: () => false,
      repairPrompt: "the key is vendor-secret-value-24680",
      secretEnv: { ARBITRARY_VENDOR_CRED: "vendor-secret-value-24680" },
    })).rejects.toThrow(/refusing to send a selection repair prompt/);
  });

  it("skips the repair round when round 1 wrapper records a stall or timeout", async () => {
    for (const [name, fields, expected] of [
      ["aux-stalled", '"timedOut":false,"stalled":true,"outcome":"stalled"', /stall limit/],
      ["aux-capped", '"timedOut":true,"stalled":false,"outcome":"timeout"', /cap of 720 s/],
    ] as const) {
      const counter = join(dump, `${name}.calls`);
      rmSync(counter, { force: true });
      script(name, [
        "cat >/dev/null",
        `printf "x" >> "${counter}"`,
        "printf 'attempt log\\n' > codex.retry-001.log",
        `printf '{"schemaVersion":1,"attemptId":"%s","retry":1,"startedAtEpoch":100,"endedAtEpoch":520,"durationSeconds":420,"timeoutSeconds":720,${fields},"exitCode":143}\\n' "$AUTOSIM_INTERNAL_ATTEMPT_ID" > codex.retry-001.meta.json`,
        "exit 0",
      ]);
      const out = await call({
        agent: name,
        attemptId: `att-${name}`,
        usable: (t: string) => t.includes("### NOTES"),
        repairPrompt: "REPAIR BANNER",
      });
      expect(out.attempts).toBe(1);
      expect(out.repairPrompt).toBeNull();
      expect(out.providerRounds).toHaveLength(1);
      expect(readFileSync(counter, "utf8")).toBe("x");
      expect(out.failure).toMatch(expected);
    }
  });

  it("skips the repair round when round 1 hits the framework timeout", async () => {
    const counter = join(dump, "aux-timeout.calls");
    rmSync(counter, { force: true });
    script("aux-timeout", [
      `printf "x" >> "${counter}"`,
      "cat >/dev/null",
      "sleep 10",
    ]);
    const out = await call({
      agent: "aux-timeout",
      timeoutMs: 4000,
      usable: (t: string) => t.includes("### NOTES"),
      repairPrompt: "REPAIR BANNER",
    });
    expect(out.attempts).toBe(1);
    expect(out.repairPrompt).toBeNull();
    expect(out.providerRounds).toHaveLength(1);
    expect(readFileSync(counter, "utf8")).toBe("x");
    expect(out.failure).toMatch(/timed out/);
  }, 15_000);
});

/**
 * The shim of every auxiliary call is the modification call's read-only allowlist (`shimGuard.ts`):
 * each read verb reaches the CLI, each write verb and every verb the list does not name refuses, and
 * every call, refused or not, writes one audit line with the call kind. The CLI here is a stand-in
 * that prints its argv, so a reached verb is visible without a real KB.
 */
describe.skipIf(process.platform === "win32")("the auxiliary shim: read-only allowlist and audit lines", () => {
  const READS = [
    "kb status", "kb query wake", "dataset ls", "simulation ls", "simulation show d-s001",
    "simulation best --dataset d", "analysis ls", "calibration ls", "calibration show d-c001",
    "observation ls", "observation show d-o001", "observe profile --dataset d",
    "observe operator --dataset d",
    "kb capability ls", "simulation show --help",
  ];
  const WRITES = [
    "simulation note d-s001 --text x", "kb seed --from s.json", "kb journal", "viz export",
    "run --datasets d", "init", "iter",
  ];
  let root: string;
  let fakeCli: string;
  let agentBin: string;
  beforeAll(() => {
    root = mkdtempSync(join(tmpdir(), "autosim-auxguard-"));
    fakeCli = join(root, "fake-cli.mjs");
    writeFileSync(fakeCli, 'process.stdout.write("REACHED " + process.argv.slice(2).join(" ") + "\\n");\n');
    agentBin = join(root, "bin");
    mkdirSync(agentBin);
    const lines = [...READS, ...WRITES].map((cmd) =>
      `if autosim ${cmd} >/dev/null 2>"$AUTOSIM_TEST_OUT/err"; then echo "ALLOWED ${cmd}"; else echo "REFUSED ${cmd}"; fi`);
    writeFileSync(join(agentBin, "verb-prober"), [
      "#!/bin/sh", "cat > /dev/null", "{", ...lines.map((l) => `  ${l}`),
      '  echo "HELP:"; autosim --help',
      '  echo "GROUP HELP:"; autosim simulation --help',
      "} > reply.md 2>&1", "",
    ].join("\n"));
    chmodSync(join(agentBin, "verb-prober"), 0o755);
  });
  afterAll(() => rmSync(root, { recursive: true, force: true }));

  for (const label of ["selection", "summary"] as const) {
    it(`${label}: every read verb reaches the CLI, every write verb refuses, each call is logged`, async () => {
      const bundle = mkdtempSync(join(root, `bundle-${label}-`));
      const kb = new KB(join(bundle, "kb.sqlite"));
      kb.addDataset({ id: "d", description: "d", fieldNames: ["u"] });
      kb.close();
      const r = await runAuxCall({
        agent: "verb-prober", prompt: "# task\n", label, sandbox: false, cliEntry: fakeCli,
        kbPath: join(bundle, "kb.sqlite"), bundleDir: bundle, agentName: "verb-prober", iteration: 3,
        env: { PATH: `${agentBin}:${process.env.PATH ?? ""}`, AUTOSIM_TEST_OUT: root },
      });
      for (const cmd of READS) expect(r.text, cmd).toContain(`ALLOWED ${cmd}\n`);
      for (const cmd of WRITES) expect(r.text, cmd).toContain(`REFUSED ${cmd}\n`);
      // The help lists the permitted verbs only, and never a write verb.
      const help = r.text.slice(r.text.indexOf("HELP:"));
      expect(help).toContain("autosim simulation show");
      expect(help).toContain("KB access read_only");
      expect(help).not.toContain("simulation note");
      expect(help).not.toContain("kb journal");
      expect(help.slice(help.indexOf("GROUP HELP:"))).not.toContain("autosim dataset ls");
      // One audit line per call: epoch, agent, iteration, argv, call kind.
      const log = readFileSync(join(bundle, "tool_calls.log"), "utf8").trim().split("\n").map((l) => l.split("\t"));
      expect(log.length).toBe(READS.length + WRITES.length + 2);
      for (const cols of log) {
        expect(cols.length).toBe(5);
        expect(cols[1]).toBe("verb-prober");
        expect(cols[2]).toBe("3");
        expect(cols[4]).toBe(label);
      }
      expect(log.map((c) => c[3])).toEqual([...READS, ...WRITES, "--help", "simulation --help"]);
      // The run's KB is untouched and was never handed to the agent.
      const after = KB.openReadOnly(join(bundle, "kb.sqlite"));
      try {
        expect(after.listDatasets().map((d) => d.id)).toEqual(["d"]);
      } finally {
        after.close();
      }
    });
  }

  it("without a copy AUTOSIM_INTERNAL_KB names a file that does not exist, and the record names the cause", async () => {
    writeFileSync(join(agentBin, "kb-env"), '#!/bin/sh\ncat >/dev/null\nprintf "%s" "$AUTOSIM_INTERNAL_KB" > reply.md\n');
    chmodSync(join(agentBin, "kb-env"), 0o755);
    // No KB file yet, and a KB file that is not a database: both run without KB reads, visibly.
    for (const [name, write, cause] of [
      ["nokb", false, /no KB file at /], ["corrupt", true, /could not write the KB copy/],
    ] as const) {
      const bundle = mkdtempSync(join(root, `bundle-${name}-`));
      if (write) writeFileSync(join(bundle, "kb.sqlite"), "not a database, ".repeat(400));
      const r = await runAuxCall({
        agent: "kb-env", prompt: "# task\n", label: "selection", sandbox: false, cliEntry: fakeCli,
        kbPath: join(bundle, "kb.sqlite"), bundleDir: bundle, env: { PATH: `${agentBin}:${process.env.PATH ?? ""}` },
      });
      expect(r.text, name).not.toBe(join(bundle, "kb.sqlite"));
      expect(r.text.endsWith("/kb/kb.sqlite"), name).toBe(true);
      expect(existsSync(r.text), name).toBe(false);
      expect(r.provenance.kbCopyFailure, name).toMatch(cause);
    }
  });

  it("a call whose copy was written has no kbCopyFailure on its record", async () => {
    const bundle = mkdtempSync(join(root, "bundle-ok-"));
    const kb = new KB(join(bundle, "kb.sqlite"));
    kb.addDataset({ id: "d", description: "d", fieldNames: ["u"] });
    kb.close();
    const r = await runAuxCall({
      agent: "kb-env", prompt: "# task\n", label: "selection", sandbox: false, cliEntry: fakeCli,
      kbPath: join(bundle, "kb.sqlite"), bundleDir: bundle, env: { PATH: `${agentBin}:${process.env.PATH ?? ""}` },
    });
    expect(existsSync(r.text)).toBe(false); // the copy is removed with the call's bin directory
    expect(r.provenance.kbCopyFailure).toBeUndefined();
  });
});

describe("capAuxRecord", () => {
  it("returns a record at or under the cap unchanged", () => {
    const text = "r".repeat(100_000);
    expect(capAuxRecord(text, 100_000)).toBe(text);
  });

  it("keeps head and tail with a marker above the cap, at exactly the cap length", () => {
    const text = "H".repeat(64_000) + "M".repeat(100_000) + "T".repeat(50_000);
    const capped = capAuxRecord(text, 120_000);
    expect(capped).toHaveLength(120_000);
    expect(capped.startsWith("H".repeat(64_000))).toBe(true);
    expect(capped).toContain("[aux log cap: middle omitted]");
    expect(capped.endsWith("T".repeat(50_000))).toBe(true);
  });

  it("defaults to a cap above the generation call's 4,000,000-character read cap", () => {
    expect(AUX_RECORD_CAP).toBeGreaterThanOrEqual(20_000_000);
  });
});

/**
 * Inside a real namespace: an auxiliary call cannot open the run's decode cache or the bundle's
 * rollout files, and its read-only `autosim` shim still answers from the KB. The fake agent knows
 * both sentinel paths (the test wrote them into its script), so an empty read is the sandbox's
 * doing. The control run without the sandbox reads both, so the sandboxed assertion can fail.
 * Needs bubblewrap and the built CLI (`npm run build`); on a host without bubblewrap it is skipped.
 */
describe.skipIf(!bwrapAvailable())("runAuxCall under bwrap: cache and rollouts hidden, shim works", () => {
  const CLI = resolve(process.cwd(), "dist/cli/index.js");
  const CACHE_SENTINEL = "CACHE_SENTINEL_7f3a91";
  const ROLLOUT_SENTINEL = "ROLLOUT_SENTINEL_c42e08";
  let root: string;
  let cache: string;
  let bundle: string;
  let agentDir: string;
  let savedCache: string | undefined;

  beforeAll(() => {
    if (!existsSync(CLI)) throw new Error(`this suite needs a built CLI at ${CLI}; run \`npm run build\``);
    savedCache = process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE;
    root = mkdtempSync(join(tmpdir(), "autosim-auxsbx-"));
    // The cache sits under the process scratch root, as `acquireSplitCache` places it.
    cache = mkdtempSync(join(tmpdir(), "autosim-split-cache-auxsbx-"));
    writeFileSync(join(cache, "entry.pkl"), CACHE_SENTINEL);
    process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE = cache;
    bundle = join(root, "results", "777");
    mkdirSync(join(bundle, "rollouts"), { recursive: true });
    writeFileSync(join(bundle, "rollouts", "d-s001@ab.npz"), ROLLOUT_SENTINEL);
    const kb = new KB(join(bundle, "kb.sqlite"));
    kb.addDataset({ id: "d", description: "d", fieldNames: ["u"] });
    kb.addSimulation({ id: "d-s001", datasetId: "d", metrics: { valRmse: 0.01 } });
    kb.close();
    agentDir = join(root, "bin");
    mkdirSync(agentDir);
    const agent = join(agentDir, "aux-reader");
    writeFileSync(agent, [
      "#!/bin/sh",
      "cat >/dev/null",
      "{",
      `  echo "cache:"; cat ${JSON.stringify(join(cache, "entry.pkl"))}; ls ${JSON.stringify(cache)}`,
      `  echo "rollouts:"; cat ${JSON.stringify(join(bundle, "rollouts", "d-s001@ab.npz"))}`,
      `  ls ${JSON.stringify(join(bundle, "rollouts"))}`,
      '  echo "shim:"; autosim simulation ls',
      "} > reply.md 2>&1",
      "",
    ].join("\n"));
    chmodSync(agent, 0o755);
  });
  afterAll(() => {
    if (savedCache === undefined) delete process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE;
    else process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE = savedCache;
    rmSync(root, { recursive: true, force: true });
    rmSync(cache, { recursive: true, force: true });
  });

  const call = (label: "selection" | "summary", sandbox: boolean) => runAuxCall({
    agent: "aux-reader", prompt: "# task\n", label, sandbox, cliEntry: CLI,
    kbPath: join(bundle, "kb.sqlite"), bundleDir: bundle,
    env: { PATH: `${agentDir}:${process.env.PATH ?? ""}` },
  });

  it("CONTROL: without the sandbox the same agent reads both sentinels", async () => {
    const out = await call("selection", false);
    expect(out.text).toContain(CACHE_SENTINEL);
    expect(out.text).toContain(ROLLOUT_SENTINEL);
    expect(out.text).toContain("d-s001");
  });

  for (const label of ["selection", "summary"] as const) {
    it(`${label}: the reply has the shim output and no sentinel`, async () => {
      const out = await call(label, true);
      expect(out.provenance.sandbox.actual).toBe(true);
      expect(out.text).toContain("d-s001");
      expect(out.text).not.toContain(CACHE_SENTINEL);
      expect(out.text).not.toContain(ROLLOUT_SENTINEL);
      expect(out.provenance.sandbox.isolation?.hidden).toContain(resolve(tmpdir()));
      expect(out.provenance.sandbox.isolation?.restored).not.toContain(cache);
    });
  }
});

describe("wrapper stop reasons", () => {
  it("names a wrapper stall or cap as the cause", async () => {
    const { wrapperStopReason } = await import("./auxCall.js");
    const attempt = (wrapper: Record<string, unknown>) => ({ retry: 1, provider: "codex", accountNamespace: "x",
      manifestStatus: "verified", wrapper: { startedAtEpoch: 0, endedAtEpoch: 1, durationSeconds: 450, timeoutSeconds: 720,
        timedOut: false, stalled: false, exitCode: 0, outcome: "no_candidate", ...wrapper } });
    const rounds = (w: Record<string, unknown>) => [{ round: 1, attempts: [attempt(w)] }] as never;
    expect(wrapperStopReason(rounds({ stalled: true }))).toMatch(/stall limit \(420 s\)/);
    expect(wrapperStopReason(rounds({ timedOut: true }))).toMatch(/cap of 720 s/);
    expect(wrapperStopReason(rounds({}))).toBeNull();
    expect(wrapperStopReason([])).toBeNull();
  });
});
