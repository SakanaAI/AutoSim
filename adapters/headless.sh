#!/bin/sh
# The AutoSim agent adapter: every agent call of a run goes through the headless CLI (npm package
# @roberttlange/headless, a dependency of AutoSim), which starts Claude Code, Codex CLI, Gemini CLI,
# OpenCode, Pi, Cursor CLI and ACP agents behind one command line. AutoSim runs this file for each
# call (docs/coding-agents.md); a user installs nothing on PATH for it. Each attempt runs
#
#   headless <agent> --debug --usage --model <model> [--reasoning-effort <effort>]
#            --work-dir <call directory> --prompt-file <attempt>.prompt.md
#
# (Pi with a prompt over ARG_LIMIT bytes: `--prompt @<attempt>.prompt.md` in place of --prompt-file.)
#
# Inputs, set by AutoSim from the run's agent (src/agents/spec.ts):
#   AUTOSIM_INTERNAL_AGENT_HARNESS  the headless agent: claude, codex, gemini, opencode, pi, cursor or acp
#   AUTOSIM_INTERNAL_AGENT_MODEL    the model; required, so headless never falls back to a built-in model
#   AUTOSIM_INTERNAL_AGENT_EFFORT   reasoning effort: low, medium, high or xhigh; unset: the agent's default
#   AUTOSIM_HEADLESS_BIN            the headless CLI that AutoSim resolved (its own dependency first)
# Setting of the user: AUTOSIM_AGENT_BUDGET_SECONDS, the time budget of one call (default 660).
#
# Contract with AutoSim (the same for a command of the user's own, docs/coding-agents.md "Writing
# your own adapter"):
#   - invoked with no arguments in the call's working directory; the prompt is in PROMPT_REPAIR.md
#     (a repair round), else PROMPT.md, else on stdin;
#   - the artifact is simulation.py or simulation.jl plus the declaration files PROMPT.md names, or
#     the reply file when AUTOSIM_INTERNAL_AGENT_REPLY_FILE is set (calls that write text, not a program);
#   - at the end, stdout carries the reply file unfenced, or the program fenced, then one token line
#     `{"input_tokens": N, "output_tokens": M}` (input includes cache reads and writes).
#
# Each attempt writes <stem>.retry-NNN.{prompt.md,log,argv,meta.json,final.md,usage.json}; the stem
# is `claude` or `codex` for those agents (AutoSim reads their native events from the log) and
# `headless` otherwise. The log holds headless --debug output: the agent's native JSON events,
# `--- final message ---`, the message, the usage JSON. A running attempt is stopped once the
# artifact set exists and has not changed for DECLGRACE seconds, after IDLEMAX seconds without
# output, or at HARDMAX seconds (constants below); AUTOSIM_AGENT_BUDGET_SECONDS bounds the call.
# An attempt that produced nothing is retried with a nudge, a fast empty exit after a backoff. A
# program or reply that the agent returned only in its final message is salvaged from that message.
# A usage-limit refusal ends the call with exit 75 and the last stdout line
# `AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT <UTC time> <message>` (also in usage_limit.txt). Portable: POSIX sh, no
# setsid, flock or GNU timeout required; `node` reads the usage JSON.

set -u
AD_HARNESS="${AUTOSIM_INTERNAL_AGENT_HARNESS:-}"
AD_NAME="headless-${AD_HARNESS:-agent}"
AD_MODEL="${AUTOSIM_INTERNAL_AGENT_MODEL:-}"
AD_EFFORT="${AUTOSIM_INTERNAL_AGENT_EFFORT:-}"
AD_BIN="${AUTOSIM_HEADLESS_BIN:-headless}"
case "$AD_HARNESS" in claude|codex) AD_STEM="$AD_HARNESS" ;; *) AD_STEM=headless ;; esac

TOTAL="${AUTOSIM_AGENT_BUDGET_SECONDS:-660}"
case "$TOTAL" in ''|*[!0-9]*) TOTAL=660 ;; esac
[ "$TOTAL" -lt 15 ] && TOTAL=15
# Attempt limits in seconds: per attempt, without output, a fast empty exit, the first and the
# largest backoff, the poll interval, and the settle time of the declaration files.
HARDMAX=540
IDLEMAX=240
if [ "$IDLEMAX" -ge "$TOTAL" ]; then
  IDLEMAX=$(( TOTAL - 1 ))
  [ "$IDLEMAX" -lt 10 ] && IDLEMAX=10
fi
STARTMIN="$IDLEMAX"
[ "$STARTMIN" -ge "$TOTAL" ] && STARTMIN=0
REJECTFAST=30
BACKOFF0=8
BACKMAX=60
POLL=6
DECLGRACE=300
NO_ATTEMPT_MARKER="AUTOSIM_INTERNAL_AGENT_NO_ATTEMPT"
EXEC_FAILED_MARKER="AUTOSIM_INTERNAL_AGENT_EXEC_FAILED"
USAGE_LIMIT_MARKER="AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT"
USAGE_LIMIT_FILE="usage_limit.txt"
LIMIT_LINE=""
ARG_LIMIT=120000

ad_fail() { echo "$AD_NAME: $1" >&2; exit 78; }
now() { date +%s; }
json_escape() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g' | tr -d '\n\r'; }
kill_tree() {
  kill -- "-$1" 2>/dev/null
  for ch in $(pgrep -P "$1" 2>/dev/null); do
    for gch in $(pgrep -P "$ch" 2>/dev/null); do kill "$gch" 2>/dev/null; done
    kill "$ch" 2>/dev/null
  done
  kill "$1" 2>/dev/null
}

case "$AD_HARNESS" in
  claude|codex|gemini|opencode|pi|cursor|acp) ;;
  "") ad_fail "no agent named (AUTOSIM_INTERNAL_AGENT_HARNESS)" ;;
  *) ad_fail "unknown agent '$AD_HARNESS' (claude, codex, gemini, opencode, pi, cursor, acp)" ;;
esac
[ -n "$AD_MODEL" ] || ad_fail "no model (AUTOSIM_INTERNAL_AGENT_MODEL); name one with --agent $AD_HARNESS:<model> or in agent.yaml (docs/coding-agents.md)"
EFFORT="$AD_EFFORT"
case "$EFFORT" in
  ""|low|medium|high|xhigh) ;;
  *) ad_fail "reasoning effort '$EFFORT' is not one the headless CLI accepts (low, medium, high, xhigh)" ;;
esac
# headless passes no effort to Gemini CLI or ACP servers.
case "$AD_HARNESS" in gemini|acp) EFFORT="" ;; esac
command -v node >/dev/null 2>&1 || ad_fail "node not found on PATH (needed to read the usage JSON)"
command -v -- "$AD_BIN" >/dev/null 2>&1 || ad_fail "headless CLI not found ('$AD_BIN'); reinstall AutoSim or set AUTOSIM_HEADLESS_BIN (docs/coding-agents.md)"

if [ -f PROMPT_REPAIR.md ]; then PROMPT="$(cat PROMPT_REPAIR.md)"
elif [ -f PROMPT.md ]; then PROMPT="$(cat PROMPT.md)"
else PROMPT="$(cat)"; fi

# The headless CLI passes the prompt to pi, opencode and cursor as one exec argument. Pi receives a
# longer prompt as `@<attempt prompt file>`, which it reads from the working directory.
PI_FILE_PROMPT=0
case "$AD_HARNESS" in
  pi|opencode|cursor)
    _pb=$(printf '%s' "$PROMPT" | wc -c | tr -d ' ')
    if [ "$_pb" -gt "$ARG_LIMIT" ]; then
      [ "$AD_HARNESS" = pi ] || ad_fail "the prompt has $_pb bytes; the headless CLI passes it to $AD_HARNESS as one exec argument, which Linux caps at 131072 bytes"
      PI_FILE_PROMPT=1
    fi
    ;;
esac

REPLY_FILE="${AUTOSIM_INTERNAL_AGENT_REPLY_FILE:-}"
reply_mode() { [ -n "$REPLY_FILE" ]; }
have_solution() { [ -f simulation.py ] || [ -f simulation.jl ]; }
have_output() { if reply_mode; then [ -s "$REPLY_FILE" ]; else have_solution; fi; }
_BQ=$(printf '\140')
declared_artifacts() {
  [ -f PROMPT.md ] || return 0
  for _a in candidate.json proposal.json; do
    grep -qF -- "$_BQ$_a$_BQ" PROMPT.md 2>/dev/null && printf '%s\n' "$_a"
  done
  return 0
}
artifacts_complete() {
  have_output || return 1
  reply_mode && return 0
  for _a in $(declared_artifacts); do [ -f "$_a" ] || return 1; done
  return 0
}
settle_files() {
  if reply_mode; then printf '%s\n' "$REPLY_FILE"; return 0; fi
  printf '%s\n' simulation.py simulation.jl
  declared_artifacts
}
settle_signature() {
  for _f in $(settle_files); do
    [ -f "$_f" ] && printf '%s %s\n' "$_f" "$(cksum <"$_f" 2>/dev/null)"
  done
  return 0
}

EMPTY_NUDGE='URGENT: your previous attempt produced NO runnable simulation: no simulation.py / simulation.jl file and no fenced code block. Do NOT run tools, tests, shells, or exploratory commands. Respond with ONLY a single fenced code block that defines the rollout function (```python containing `def rollout(...)` OR ```julia containing `function rollout(...)`) and nothing else. Write the code now.'
reply_mode && EMPTY_NUDGE='URGENT: your previous attempt did not write the reply file the task asked for, so all of its work was discarded. Do NOT run tools, tests, shells, or exploratory commands. Write your complete answer to the reply file named in the instructions, in this working directory, right now, then stop.'
NUDGE=""

# The last fenced block of $1 whose body matches the pattern $3, written to $2 when it exists.
salvage_block() {
  awk -v pat="$3" '
    /^[ \t]*```/ { if (inb) { if (body ~ pat) last = body; inb = 0 } else { inb = 1; body = "" } next }
    inb { body = body $0 "\n" }
    END { if (last != "") printf "%s", last }' "$1" > "$2.cand" 2>/dev/null
  if [ -s "$2.cand" ]; then mv "$2.cand" "$2"; return 0; fi
  rm -f "$2.cand"; return 1
}
salvage() {
  have_output && return 0
  [ -s "$attempt_stem.final.md" ] || return 1
  if reply_mode; then cp "$attempt_stem.final.md" "$REPLY_FILE"; return 0; fi
  salvage_block "$attempt_stem.final.md" simulation.py 'def[[:space:]]+rollout' && return 0
  salvage_block "$attempt_stem.final.md" simulation.jl 'function[[:space:]]+rollout' && return 0
  return 1
}
emit_fenced() {
  if grep -Eq 'function[[:space:]]+rollout' "$1" && ! grep -Eq 'def[[:space:]]+rollout' "$1"; then
    printf '```julia\n'
  else
    printf '```python\n'
  fi
  cat "$1"; printf '\n```\n'
}

# Token counts of an attempt from the last `{"usage": ...}` line of headless --usage: input =
# inputTokens + cacheReadTokens + cacheWriteTokens; output = totalTokens - input (headless adds
# reasoning tokens to its total when an agent reports them apart from the output tokens).
IN_TOK=0; OUT_TOK=0; HAVE_TOK=0
add_usage() {
  [ -s "$1" ] || return 0
  _t=$(node -e '
    const fs = require("fs");
    try {
      const u = JSON.parse(fs.readFileSync(process.argv[1], "utf8").trim()).usage || {};
      const n = (k) => Number.isFinite(Number(u[k])) ? Number(u[k]) : 0;
      const input = n("inputTokens") + n("cacheReadTokens") + n("cacheWriteTokens");
      const out = Math.max(n("totalTokens") - input, n("outputTokens"));
      if (u.inputTokens !== undefined || u.outputTokens !== undefined) process.stdout.write(`${input} ${out}`);
    } catch {}' "$1" 2>/dev/null)
  [ -n "$_t" ] || return 0
  set -- $_t
  IN_TOK=$((IN_TOK + $1)); OUT_TOK=$((OUT_TOK + $2)); HAVE_TOK=1
}

# headless --usage reports a Pi session's usage from its last assistant message only. A Pi attempt's
# usage JSON ($2) is therefore the sum over the assistant messages of Pi's `message_end` events in
# the attempt log ($1); a log without such events leaves it unchanged.
pi_usage() {
  node -e '
    const fs = require("fs");
    const sum = { inputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, outputTokens: 0, totalTokens: 0 };
    let messages = 0;
    for (const line of fs.readFileSync(process.argv[1], "utf8").split("\n")) {
      if (!line.includes("\"message_end\"")) continue;
      let e;
      try { e = JSON.parse(line); } catch { continue; }
      const m = (e && e.type === "message_end" && e.message) || {};
      if (m.role !== "assistant" || !m.usage) continue;
      const n = (k) => Number.isFinite(Number(m.usage[k])) ? Number(m.usage[k]) : 0;
      sum.inputTokens += n("input"); sum.cacheReadTokens += n("cacheRead"); sum.cacheWriteTokens += n("cacheWrite");
      sum.outputTokens += n("output");
      sum.totalTokens += n("totalTokens") || n("input") + n("cacheRead") + n("cacheWrite") + n("output");
      messages += 1;
    }
    if (messages > 0) fs.writeFileSync(process.argv[2], JSON.stringify({ usage: { agent: "pi", messages, ...sum } }) + "\n");
  ' "$1" "$2" 2>/dev/null || true
}

# Codex writes its reasoning to the session file under $CODEX_HOME/sessions, not to its `exec --json`
# stdout, so a turn that reasons for minutes grows only that file. The stall clock counts its growth
# too; the file is found by the thread id the log names first, and copied per attempt as
# <attempt>.rollout.jsonl (AutoSim reads the token counts from it).
CODEX_SESSIONS="${CODEX_HOME:-$HOME/.codex}/sessions"
codex_session_file() {
  [ "$AD_HARNESS" = codex ] || return 0
  _tid=$(sed -n 's/.*"thread_id":"\([0-9a-fA-F-]\{16,\}\)".*/\1/p' "$attempt_stem.log" 2>/dev/null | head -n 1)
  [ -n "$_tid" ] && [ -d "$CODEX_SESSIONS" ] || return 0
  find "$CODEX_SESSIONS" -type f -name "*$_tid.jsonl" 2>/dev/null | head -n 1
}

# Build the attempt's command line, record it in <stem>.argv and start it in the background (its own
# session when setsid exists, so the watchdog can stop the agent's children). Sets `pid`.
launch_attempt() {
  set -- "$AD_BIN" "$AD_HARNESS" --debug --usage --model "$AD_MODEL"
  [ -n "$EFFORT" ] && set -- "$@" --reasoning-effort "$EFFORT"
  if [ "$PI_FILE_PROMPT" -eq 1 ]; then
    set -- "$@" --work-dir "$PWD" --prompt "@$attempt_stem.prompt.md"
  else
    set -- "$@" --work-dir "$PWD" --prompt-file "$attempt_stem.prompt.md"
  fi
  _line=""
  for _a in "$@"; do
    case "$_a" in *[!A-Za-z0-9_./=:@,+-]*|"") _line="$_line '$_a'" ;; *) _line="$_line $_a" ;; esac
  done
  printf '%s\n' "${_line# }" > "$attempt_stem.argv"
  _launch='log="$1"; shift; exec "$@" </dev/null >"$log" 2>&1'
  if command -v setsid >/dev/null 2>&1; then
    setsid sh -c "$_launch" _ "$attempt_stem.log" "$@" &
  else
    sh -c "$_launch" _ "$attempt_stem.log" "$@" &
  fi
  pid=$!
}

run_attempt() {
  cap="$1"; STALLED=0; TIMEDOUT=0
  ATTEMPT=$(( ${ATTEMPT:-0} + 1 ))
  attempt_stem="$AD_STEM.retry-$(printf '%03d' "$ATTEMPT")"
  rm -f "$attempt_stem.final.md" "$attempt_stem.usage.json"
  _eff="$PROMPT"
  [ -n "$NUDGE" ] && _eff="$NUDGE

$PROMPT"
  printf '%s' "$_eff" > "$attempt_stem.prompt.md"
  launch_attempt
  start=$(now); last=0; idlefrom=$(now); setfrom=0; _settled=""; session=""
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$POLL"
    if artifacts_complete; then
      _sig=$(settle_signature)
      if [ "$setfrom" -eq 0 ] || [ "$_sig" != "$_settled" ]; then _settled="$_sig"; setfrom=$(now); fi
      [ $(( $(now) - setfrom )) -ge "$DECLGRACE" ] && { kill_tree "$pid"; break; }
    else
      setfrom=0; _settled=""
    fi
    [ -z "$session" ] && session=$(codex_session_file)
    sz=$(wc -c <"$attempt_stem.log" 2>/dev/null || echo 0)
    [ -n "$session" ] && sz=$(( sz + $(wc -c <"$session" 2>/dev/null || echo 0) ))
    if [ "$sz" -gt "$last" ]; then last="$sz"; idlefrom=$(now); fi
    [ $(( $(now) - idlefrom )) -ge "$IDLEMAX" ] && { kill_tree "$pid"; STALLED=1; break; }
    [ $(( $(now) - start )) -ge "$cap" ] && { TIMEDOUT=1; kill_tree "$pid"; break; }
  done
  wait "$pid" 2>/dev/null; RC=$?
  ended=$(now); ELAPSED=$(( ended - start ))
  [ -z "$session" ] && session=$(codex_session_file)
  [ -n "$session" ] && cp "$session" "$attempt_stem.rollout.jsonl" 2>/dev/null
  if [ -f "$attempt_stem.log" ]; then
    awk 'f { print } /^--- final message ---$/ { f = 1 }' "$attempt_stem.log" | sed '/^{"usage":/d' > "$attempt_stem.final.md"
    [ -s "$attempt_stem.final.md" ] || rm -f "$attempt_stem.final.md"
    grep '^{"usage":' "$attempt_stem.log" | tail -n 1 > "$attempt_stem.usage.json"
    [ "$AD_HARNESS" = pi ] && pi_usage "$attempt_stem.log" "$attempt_stem.usage.json"
    # The effort is in no agent event; this line lets the attempt record name it.
    [ -n "$EFFORT" ] && printf '{"type":"adapter","reasoning_effort":"%s"}\n' "$EFFORT" >> "$attempt_stem.log"
  fi
  add_usage "$attempt_stem.usage.json"
  USAGE_LIMITED=0
  if ! have_output && [ -f "$attempt_stem.log" ]; then
    _limit_hit=$(grep -a -v -E '"type"[[:space:]]*:[[:space:]]*"(tool_result|response_item|user)"' "$attempt_stem.log" \
      | grep -a -i -E -m 1 'usage limit|hit your (usage |session |weekly )?limit' || true)
    if [ -n "$_limit_hit" ]; then
      USAGE_LIMITED=1
      _msg=$(printf '%s\n' "$_limit_hit" \
        | sed -E 's/.*"(message|text|error|result)"[[:space:]]*:[[:space:]]*"([^"]*[Ll]imit[^"]*)".*/\2/' | cut -c1-300)
      LIMIT_LINE="$USAGE_LIMIT_MARKER $(date -u +%Y-%m-%dT%H:%M:%SZ) $_msg"
    fi
  fi
  [ "$USAGE_LIMITED" -eq 1 ] || have_output || salvage
  if [ "$USAGE_LIMITED" -eq 1 ]; then outcome=usage_limit
  elif have_output; then outcome=solution
  elif [ ! -f "$attempt_stem.log" ] || [ "$RC" -eq 126 ] || [ "$RC" -eq 127 ]; then
    outcome=exec_failed; [ -f "$attempt_stem.log" ] || true >"$attempt_stem.log" 2>/dev/null || true
  elif [ "$STALLED" -eq 1 ]; then outcome=stalled
  elif [ "$TIMEDOUT" -eq 1 ]; then outcome=timeout
  elif [ "$RC" -ne 0 ]; then outcome=exit_nonzero
  else outcome=no_candidate; fi
  [ "$STALLED" -eq 1 ] && _sj=true || _sj=false
  [ "$TIMEDOUT" -eq 1 ] && _tj=true || _tj=false
  printf '{"schemaVersion":1,"attemptId":"%s","retry":%s,"startedAtEpoch":%s,"endedAtEpoch":%s,"durationSeconds":%s,"timeoutSeconds":%s,"timedOut":%s,"stalled":%s,"exitCode":%s,"outcome":"%s","resumeRequested":false,"resumed":false,"accountNamespace":"unknown","runtime":{"providerBinary":"%s","providerHome":"","configPath":"","profileConfigPath":"","commonScriptPath":"","profile":"%s","model":"%s"}}\n' \
    "${AUTOSIM_INTERNAL_ATTEMPT_ID:-}" "$ATTEMPT" "$start" "$ended" "$ELAPSED" "$cap" "$_tj" "$_sj" "$RC" "$outcome" \
    "$(json_escape "$(command -v -- "$AD_BIN" 2>/dev/null || printf '%s' "$AD_BIN")")" \
    "$(json_escape "$AD_NAME")" "$(json_escape "$AD_MODEL")" > "$attempt_stem.meta.json"
}

begin=$(now)
ATTEMPT=0
backoff="$BACKOFF0"
while : ; do
  remain=$(( TOTAL - ($(now) - begin) ))
  [ "$remain" -le 0 ] && break
  [ "$ATTEMPT" -gt 0 ] && [ "$remain" -le "$STARTMIN" ] && break
  cap="$HARDMAX"; [ "$remain" -lt "$cap" ] && cap="$remain"
  run_attempt "$cap"
  [ "$outcome" = usage_limit ] && break
  have_output && break
  if [ "$outcome" = exec_failed ]; then
    _pbytes=$(wc -c <"$attempt_stem.prompt.md" 2>/dev/null | tr -d '[:space:]')
    printf '%s provider=%s attempt=%s prompt_bytes=%s\n' "$EXEC_FAILED_MARKER" "$AD_NAME" "$ATTEMPT" "${_pbytes:-unknown}"
    break
  fi
  if [ "$STALLED" -eq 1 ]; then NUDGE="$EMPTY_NUDGE"; continue; fi
  if [ "$ELAPSED" -ge "$REJECTFAST" ]; then NUDGE="$EMPTY_NUDGE"; continue; fi
  remain=$(( TOTAL - ($(now) - begin) ))
  [ "$remain" -le "$STARTMIN" ] && break
  nap="$backoff"; [ "$nap" -gt "$remain" ] && nap="$remain"
  sleep "$nap"
  backoff=$(( backoff * 2 )); [ "$backoff" -gt "$BACKMAX" ] && backoff="$BACKMAX"
done

if [ "$ATTEMPT" -eq 0 ]; then
  printf '%s total_budget=%s hardmax=%s idlemax=%s startmin=%s\n' "$NO_ATTEMPT_MARKER" "$TOTAL" "$HARDMAX" "$IDLEMAX" "$STARTMIN" >&2
  exit 70
fi

if [ -n "$LIMIT_LINE" ]; then
  printf '%s\n' "$LIMIT_LINE" > "$USAGE_LIMIT_FILE"
  printf '%s\n' "$LIMIT_LINE"
  exit 75
fi
if reply_mode; then
  [ -s "$REPLY_FILE" ] && cat "$REPLY_FILE"
elif [ -f simulation.py ]; then emit_fenced simulation.py
elif [ -f simulation.jl ]; then emit_fenced simulation.jl; fi
[ "$HAVE_TOK" -eq 1 ] && printf '{"input_tokens": %s, "output_tokens": %s}\n' "$IN_TOK" "$OUT_TOK"
exit 0
