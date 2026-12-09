#!/usr/bin/env bash
# Serve a local model with vLLM for the Pi harness and write Pi's models.json for it.
#
#   serve-vllm.sh <preset> [more vllm serve options...]
#
# Presets (tested with vLLM 0.34.0 on one 80 GB H100): qwen3-coder-30b, gpt-oss-120b, gpt-oss-20b.
# The preset name is the served model name, so AutoSim runs with `--agent pi:vllm/<preset>` (gpt-oss:
# `--agent pi:vllm/<preset>@high`). The server runs in the foreground until it is stopped.
#
# Environment: VLLM (the vllm executable, default `vllm`), HOST (127.0.0.1), PORT (8000), CTX (context
# length, 131072), GPU_UTIL (fraction of GPU memory vLLM takes, 0.9), PI_CODING_AGENT_DIR (where
# models.json is written, default ./pi-agent; an existing models.json there is kept as models.json.bak).
# Export the same PI_CODING_AGENT_DIR for autosim, which forwards it to every Pi call.
set -euo pipefail
PRESET=${1:?usage: serve-vllm.sh <qwen3-coder-30b|gpt-oss-120b|gpt-oss-20b> [vllm serve options...]}
shift
VLLM=${VLLM:-vllm} HOST=${HOST:-127.0.0.1} PORT=${PORT:-8000} CTX=${CTX:-131072} GPU_UTIL=${GPU_UTIL:-0.9}
PI_DIR=${PI_CODING_AGENT_DIR:-$PWD/pi-agent}

case "$PRESET" in
  qwen3-coder-30b)
    # Qwen3-Coder has no reasoning mode. vLLM before 0.34.0 drops its streamed tool calls that follow text.
    REPO=Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 MAX_OUT=16384
    REASONING=''
    set -- --tool-call-parser qwen3_coder "$@"
    ;;
  gpt-oss-120b | gpt-oss-20b)
    REPO=openai/$PRESET MAX_OUT=32768
    REASONING='"reasoning": true, "compat": { "supportsReasoningEffort": true, "thinkingFormat": "openai" },'
    set -- --tool-call-parser openai --reasoning-parser openai_gptoss "$@"
    ;;
  *)
    echo "serve-vllm.sh: unknown preset '$PRESET' (qwen3-coder-30b, gpt-oss-120b, gpt-oss-20b)" >&2
    exit 2
    ;;
esac

mkdir -p "$PI_DIR"
[ -f "$PI_DIR/models.json" ] && cp "$PI_DIR/models.json" "$PI_DIR/models.json.bak"
cat > "$PI_DIR/models.json" <<EOF
{
  "providers": {
    "vllm": {
      "baseUrl": "http://$HOST:$PORT/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [
        { "id": "$PRESET", "name": "$PRESET (local vLLM)", $REASONING
          "contextWindow": $CTX, "maxTokens": $MAX_OUT,
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 } }
      ]
    }
  }
}
EOF
echo "serve-vllm.sh: wrote $PI_DIR/models.json; serving $REPO as $PRESET on http://$HOST:$PORT/v1" >&2

exec "$VLLM" serve "$REPO" --served-model-name "$PRESET" --host "$HOST" --port "$PORT" \
  --max-model-len "$CTX" --gpu-memory-utilization "$GPU_UTIL" --enable-auto-tool-choice \
  --enable-prefix-caching "$@"
