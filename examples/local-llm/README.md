# Pi with a local model (vLLM)

Scripts to run AutoSim with the Pi harness on an open model that vLLM serves on your own GPU, with no
hosted model. [Coding agents](../../docs/coding-agents.md) ("Pi with a vLLM server") describes the
configuration; these scripts apply it.

| File | Purpose |
|---|---|
| `serve-vllm.sh` | Starts vLLM for one of the tested models and writes Pi's `models.json` for it |
| `check-tool-calls.py` | Checks that the server returns tool calls in streamed replies, which Pi needs |
| `slurm-pi-vllm.sbatch` | One SLURM job on one GPU: serves the model, checks it, runs `autosim run` |

## Tested setup

Linux, one NVIDIA H100 80 GB per model, bubblewrap installed (AutoSim's sandbox on), vLLM 0.34.0, Pi
1.7.0 (`@earendil-works/pi-coding-agent`), context length 131,072 tokens.

| Preset | Model | vLLM tool-call and reasoning parsers | GPU memory | Agent |
|---|---|---|---|---|
| `qwen3-coder-30b` | `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8` (31 GB) | `qwen3_coder` | 0.88 of 80 GB | `pi:vllm/qwen3-coder-30b` |
| `gpt-oss-120b` | `openai/gpt-oss-120b` (65 GB) | `openai`, `openai_gptoss` | 0.95 of 80 GB | `pi:vllm/gpt-oss-120b@high` |
| `gpt-oss-20b` | `openai/gpt-oss-20b` (14 GB) | `openai`, `openai_gptoss` | 0.3 of 80 GB (24 GB) | `pi:vllm/gpt-oss-20b@high` |

The GPU memory column is the `GPU_UTIL` of the test; the scripts default to 0.9.

## Steps

```sh
uv venv --python 3.12 ~/vllm && uv pip install --python ~/vllm/bin/python vllm==0.34.0
npm install -g @earendil-works/pi-coding-agent@1.7.0
~/vllm/bin/hf download Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8

# terminal 1: the server (stops with Ctrl-C)
VLLM=~/vllm/bin/vllm PI_CODING_AGENT_DIR=~/pi-local ./serve-vllm.sh qwen3-coder-30b

# terminal 2, once http://127.0.0.1:8000/v1/models answers (a few minutes)
python3 check-tool-calls.py --model qwen3-coder-30b
export PI_CODING_AGENT_DIR=~/pi-local
autosim doctor --agent pi:vllm/qwen3-coder-30b
autosim run --app <application dir> --datasets <id> --iterations 2 --kb ~/runs/qwen-1/kb.sqlite \
  --agent pi:vllm/qwen3-coder-30b
```

On a SLURM cluster, one job serves the model and runs AutoSim on the same GPU node:

```sh
cd examples/local-llm
VLLM=~/vllm/bin/vllm sbatch --partition=<gpu partition> slurm-pi-vllm.sbatch gpt-oss-120b \
  --app ~/apps/damped-wave/autosim --datasets damped_wave --iterations 2 --kb ~/runs/gpt-oss-1/kb.sqlite
```

Several runs can share one server. In the test each model served up to 8 concurrent runs from one
allocation: the runs joined the server's job as job steps (`srun --jobid=<job> --overlap -n 1 ...`),
with `PI_CODING_AGENT_DIR` set to the directory of the server's `models.json`.

## Results of the test (December 2026)

One run per model and dataset, 2 to 5 iterations, `AUTOSIM_AGENT_BUDGET_SECONDS=1200`. The datasets are
the three examples of this repository and five tabular datasets prepared with `autosim problem new`
(tide levels, a predator-prey chemostat, PIV of a foil wake, influenza seasons in the United States, a
double pendulum). Each cell gives the reported version's validation RMSE (bold when below the
persistence control), its test RMSE, and the admitted versions of the iterations. With one run per
cell, the table shows that the loop works with each model; it does not rank the models.

| Dataset (iterations) | Persistence (val) | Qwen3-Coder-30B-A3B FP8 | gpt-oss-120b @high | gpt-oss-20b @high |
|---|---|---|---|---|
| `damped_wave` (2) | 0.3574 | **0.2752** (test 0.3688; 2/2) | 0.3655 (test 0.4019; 2/2) | 0.4706 (test 0.4973; 2/2) |
| `plankton_patches` (5) | 0.1564 | 0.1564 (test 0.1582; 3/5) | 0.1638 (test 0.1643; 4/5) | 0.2697 (test 0.2691; 4/5) |
| `tides_sf` (4) | 0.6245 | 0.7031 (test 0.6342; 4/4) | **0.1571** (test 0.1435; 4/4) | **0.4659** (test 0.4814; 4/4) |
| `predator_prey` (4) | 14.79 | 19.28 (test 11.03; 4/4) | 16.89 (test 8.852; 3/4) | 37.4 (test 20.46; 4/4) |
| `foil_wake` (4) | 0.3699 | 0.374 (test 0.3755; 4/4) | **0.2129** (test 0.2125; 4/4) | **0.3635** (test 0.3668; 4/4) |
| `flu_us` (4) | 1.597 | **0.7453** (test 1.074; 4/4) | **0.8095** (test 0.8192; 4/4) | 1.63 (test 2.044; 3/4) |
| `double_pendulum` (4) | 0.861 | 1.037 (test 1.028; 2/4) | 0.8849 (test 0.8552; 4/4) | 0.861 (test 0.794; 2/4) |
| `turbulent_radiative_layer_2D` (3) | 9.543 | 9.543 (test 9.239; 1/3) | 28.81 (test 28.31; 3/3) | 9.543 (test 9.239; 3/3) |

- All 24 runs ended with exit status 0, as did a 15-iteration Qwen3-Coder run on `plankton_patches`
  (15 of 15 admitted; the largest prompt had 55,873 bytes) and a run of the deprecated Pi 0.73.1
  (`@mariozechner/pi-coding-agent`) on `damped_wave`.
- gpt-oss-120b found a harmonic tide model with the M2, S2, K1 and O1 constituents on `tides_sf`.
- Run wall time was 5 to 60 minutes. The median generation call took 141 s (Qwen3-Coder, 45 calls) and
  158 s (gpt-oss-120b, 29 calls); 1 of 74 generation calls took longer than the 660 s budget used
  in that test (the current default is 900 s).
- AutoSim handled the errors of these models: invented `candidate.json` keys (rejected by the
  preflight, then repaired or recorded as no candidate), malformed equation mappings in write-ups (not
  used), and loops of `echo` commands after the files were written (the call ends at its budget).
- With vLLM 0.11.0 the agent wrote no files: its streaming parsers lost Qwen3-Coder's tool calls that
  follow text. `check-tool-calls.py` reports this case as tool calls in the replies without streaming
  and none in the streamed replies.
