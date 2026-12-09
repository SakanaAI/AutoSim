#!/usr/bin/env bash
#SBATCH --job-name=autosim-pi-vllm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
# One AutoSim run with Pi on a model that vLLM serves on the job's own GPU (127.0.0.1).
#
#   cd examples/local-llm
#   sbatch --partition=<gpu partition> slurm-pi-vllm.sbatch <preset> \
#     --app <application dir> --datasets <id> --iterations <n> --kb <run dir>/kb.sqlite [more autosim run options...]
#
# SLURM runs a copy of this script, so it finds serve-vllm.sh and check-tool-calls.py in the submit
# directory (or in LOCAL_LLM_DIR). Use absolute paths for --app and --kb. Download the model weights
# before the job (vLLM downloads missing weights at start, which can exceed the wait below).
# Environment: as serve-vllm.sh (VLLM, CTX, GPU_UTIL; PORT defaults to 20000 + job id % 20000), and
# EFFORT, the agent's reasoning effort (default high for the gpt-oss presets, none for Qwen3-Coder).
# vLLM's log is vllm-<job id>.log in the working directory.
set -euo pipefail
HERE=${LOCAL_LLM_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
PRESET=${1:?usage: slurm-pi-vllm.sbatch <preset> <autosim run options...>}
shift
export PORT=${PORT:-$((20000 + ${SLURM_JOB_ID:-0} % 20000))}
export PI_CODING_AGENT_DIR=${PI_CODING_AGENT_DIR:-$PWD/pi-agent-${SLURM_JOB_ID:-local}}
LOG=$PWD/vllm-${SLURM_JOB_ID:-local}.log

HOST=127.0.0.1 "$HERE/serve-vllm.sh" "$PRESET" > "$LOG" 2>&1 &
VLLM_PID=$!
trap 'kill "$VLLM_PID" 2>/dev/null || true; wait "$VLLM_PID" 2>/dev/null || true' EXIT
ready=0
for _ in $(seq 1 360); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then ready=1; break; fi
  kill -0 "$VLLM_PID" 2>/dev/null || break
  sleep 5
done
if [ "$ready" -ne 1 ]; then
  echo "vLLM did not start; the end of $LOG:" >&2
  tail -20 "$LOG" >&2
  exit 1
fi

python3 "$HERE/check-tool-calls.py" --base-url "http://127.0.0.1:$PORT/v1" --model "$PRESET"
case "$PRESET" in gpt-oss-*) EFFORT=${EFFORT:-high} ;; esac
autosim run --agent "pi:vllm/$PRESET${EFFORT:+@$EFFORT}" "$@"
