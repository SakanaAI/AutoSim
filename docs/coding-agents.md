# Coding agents

AutoSim does not bundle a language model. It invokes a coding agent that you install and log in to yourself. By default, AutoSim uses whichever coding agent session launched it.

## Supported agents

AutoSim runs all supported agents through [`@roberttlange/headless`](https://github.com/RobertTLange/headless-cli) (installed automatically with AutoSim), so you only need to install and authenticate the agent itself.

| Agent | `--agent` name | Install | Log in |
|---|---|---|---|
| [Claude Code](https://code.claude.com/docs/en/overview) | `claude` | `npm install -g @anthropic-ai/claude-code` | `claude auth login` (or `/login` inside `claude`), or set `ANTHROPIC_API_KEY` |
| [Codex CLI](https://developers.openai.com/codex/cli) | `codex` | `npm install -g @openai/codex` | `codex login`, or set `OPENAI_API_KEY` |
| [Gemini CLI](https://geminicli.com/docs/) | `gemini` | `npm install -g @google/gemini-cli` | Run `gemini` once, or set `GEMINI_API_KEY` |
| [OpenCode](https://opencode.ai/docs/) | `opencode` | `npm install -g opencode-ai` | `opencode auth login` |
| [Pi](https://github.com/earendil-works/pi) | `pi` | `npm install -g @earendil-works/pi-coding-agent` | Set your provider's API key (`pi --help`) |
| [Cursor CLI](https://cursor.com/docs/cli/headless) | `cursor` | `curl https://cursor.com/install -fsS \| bash` | `agent login`, or set `CURSOR_API_KEY` |
| [Antigravity](https://antigravity.google/docs/getting-started.md) | `antigravity` | See [Antigravity docs](https://antigravity.google/docs/getting-started.md) (installs as `agy`) | Run `agy` once and sign in |
| [Sakana Code](https://sakana.ai/code/) | `sakana` | `curl -fsSL https://dl.code.sakana.ai/cli/install.sh \| sh` (CLI), or download the macOS desktop app at [sakana.ai/code](https://sakana.ai/code/) | `sakana login` (or `sakana login --manual`), or set `SAKANA_API_KEY` |

Check which agents are installed with `which claude codex gemini opencode pi agy sakana` (Cursor CLI installs as `agent`, Antigravity installs as `agy`). Run `autosim doctor --agent <spec>` to verify that AutoSim can find your agent and that the agent is logged in: doctor makes one short call through the headless CLI and prints a `fix:` line under every `fail` or `warn` line. Without a named agent (`--agent` or an application's `agent.yaml`), doctor makes no call.

## Choosing an agent, model, and effort

Use `--agent <harness>[:<model>][@<effort>]` on the command line:

```sh
autosim run ... --agent claude:claude-opus-5-5@high
autosim run ... --agent codex:gpt-5.5@medium
autosim run ... --agent opencode:ollama/qwen3-coder:30b
autosim run ... --agent sakana:fugu-max@high
autosim run ... --agent claude                            # uses the model configured in ~/.claude/settings.json
```

Or save the choice for an application in `<app>/agent.yaml` (beside `__init__.py`):

```yaml
# autosim/agent.yaml
agent:
  harness: claude          # claude | codex | gemini | opencode | pi | cursor | antigravity | sakana
  model: claude-opus-5-5   # optional; defaults to the harness's configured model
  effort: high             # optional: low | medium | high | xhigh
```

The short form `agent: claude:claude-opus-5-5@high` is equivalent. Model names match the agent's own `--model` flag (including aliases such as `opus` or `sonnet` for Claude Code). Every call in a run uses the same agent, model, and effort.

### Model and effort by task

| Task | Examples | Model and effort |
|---|---|---|
| Paired regression (`predict`) | Steady-state transfer functions, constitutive laws, tabular or spatial PDE surrogates | a fast model at effort `low` or `medium` (or a stronger model when complex fitting is needed) |
| Small systems | 0D time series, ODEs, rigid-body or robot dynamics with a few fields | a fast model at effort `low` or `medium` (for example `claude:sonnet@medium`) |
| Fields on grids | PDEs on 1D to 3D grids, several coupled fields, sub-stepped solvers | the strongest model of your agent at effort `high` or `xhigh` (for example `claude:claude-opus-5-5@high`) |

A faster model takes less time and fewer tokens per iteration. Start with a cheaper model at low effort, and move to a stronger model or a higher effort when the search stops improving. With Codex CLI on two 2D PDE datasets (Gray-Scott reaction-diffusion and acoustic scattering, two runs per model and effort), every run at effort `low` reached a validation RMSE of 1e-4 or lower on every field within 30 iterations (4 of 8 within 10), and the effort changed the tokens per iteration by at most a third. The model sets the cost of an iteration, and the number of iterations sets the cost of a run. Measured time and tokens are in [Calls and cost](#calls-and-cost).

### Passing extra credentials

If a custom adapter or provider needs an environment variable outside the built-in credential list, declare its name in `agent.yaml`:

```yaml
secret_env: [MY_PROVIDER_TOKEN]
```

AutoSim forwards these variables from your environment to each agent call, redacts their values from logs, and never writes them to the run bundle.

## How AutoSim resolves the agent

AutoSim resolves the agent in order:

1. `--agent` passed to `autosim run` or `autosim init`.
2. `<app>/agent.yaml` in your application directory.
3. The coding agent session that launched `autosim` (detected from environment variables below).
4. Otherwise, AutoSim stops before the first call with an error pointing here.

| Launching agent | Detected via | Visible model env | Visible effort env |
|---|---|---|---|
| Claude Code | `CLAUDECODE=1` or `AI_AGENT=claude-code_...` | `ANTHROPIC_MODEL` | `CLAUDE_EFFORT` |
| Codex CLI | `CODEX_THREAD_ID` | none | none |
| Gemini CLI | `GEMINI_CLI=1` | `GEMINI_MODEL` | none |
| OpenCode | `OPENCODE=1` | none | none |
| Pi | `PI_CODING_AGENT=true` | none | none |

AutoSim always passes an explicit model to the agent. If `--agent`, `agent.yaml`, and the launching environment do not provide one, AutoSim reads only the default model key from the harness's own config:

| Agent | Default model source |
|---|---|
| Claude Code | `ANTHROPIC_MODEL`, else `model` in `~/.claude/settings.json` |
| Codex CLI | `CODEX_MODEL`, else top-level `model` in `~/.codex/config.toml` |
| Gemini CLI | `GEMINI_MODEL`, else `model.name` in `~/.gemini/settings.json` |
| OpenCode | `model` in `~/.config/opencode/opencode.json` |
| Pi | `PI_CODING_AGENT_MODEL`, else `defaultProvider` + `defaultModel` in `~/.pi/agent/settings.json` |
| Cursor CLI | None (specify model explicitly) |
| Antigravity | `model` in `~/.gemini/antigravity-cli/settings.json` |
| Sakana Code | `SAKANA_MODEL`, else `model` in `~/.sakana/state.json` (set with `/model` in `sakana`) |

Notes on resolution:
- A model switched mid-session (such as `/model` in Claude Code) is not visible to child processes; specify it in `--agent` or `agent.yaml`.
- Sakana Code does not export a launching-agent marker variable yet, so runs started from Sakana Code Desktop or CLI pass `--agent` (for example `--agent sakana:fugu-max`) or configure `agent.yaml`.
- If nested inside two agents (for example Codex launched by Claude Code), AutoSim refuses to guess and asks you to pass `--agent` or `agent.yaml`.
- Supported effort values are `low`, `medium`, `high`, and `xhigh` (Gemini CLI and Antigravity ignore effort; Sakana Code `fugu-max` accepts `high` and `xhigh`, falling back to `high` for other values). Higher session efforts (such as Claude Code's `max`) are dropped with a notice.
- Before iteration 1, AutoSim prints the resolved line:
  ```text
  [agent] calls: Claude Code (claude), model claude-opus-5-5 (from ~/.claude/settings.json), effort xhigh; chosen by detected (CLAUDECODE, AI_AGENT, CLAUDE_EFFORT)
  ```
- Provenance is recorded in `run.json` (`agentResolution`), and per-call model and token counts are written to `call_usage.jsonl`.

## Using a local model

Any harness that supports an OpenAI-compatible endpoint (OpenCode, Pi, Codex CLI) works with local servers such as [Ollama](https://ollama.com) or [vLLM](https://docs.vllm.ai). For OpenCode, add the server to `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "ollama": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Ollama",
      "options": { "baseURL": "http://localhost:11434/v1" },
      "models": { "qwen3-coder:30b": { "name": "Qwen3 Coder 30B" } }
    }
  }
}
```

Then run with `--agent opencode:ollama/qwen3-coder:30b`. Use a model with at least a 128k context window and at least a 16k output-token limit: prompts grow to tens of thousands of tokens as versions accumulate, and smaller context or output caps (such as 32k context or 8k output) can truncate generated solvers and write-ups.

### Pi with a vLLM server

Serve the model with tool calling enabled. Both models below fit on one 80 GB GPU:

```sh
vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 --served-model-name qwen3-coder-30b \
  --max-model-len 131072 --enable-auto-tool-choice --tool-call-parser qwen3_coder
vllm serve openai/gpt-oss-120b --served-model-name gpt-oss-120b \
  --max-model-len 131072 --enable-auto-tool-choice --tool-call-parser openai --reasoning-parser openai_gptoss
```

Add the server to Pi's `models.json` in `~/.pi/agent/` (or in `$PI_CODING_AGENT_DIR`, which AutoSim forwards to every call). Mark a reasoning model with `reasoning` and `compat` so that Pi sends the effort:

```json
{
  "providers": {
    "vllm": {
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [
        { "id": "qwen3-coder-30b", "contextWindow": 131072, "maxTokens": 16384 },
        { "id": "gpt-oss-120b", "contextWindow": 131072, "maxTokens": 32768, "reasoning": true,
          "compat": { "supportsReasoningEffort": true, "thinkingFormat": "openai" } }
      ]
    }
  }
}
```

Then run with `--agent pi:vllm/qwen3-coder-30b` or `--agent pi:vllm/gpt-oss-120b@high`, and check the setup with `autosim doctor --agent <spec>` and a 1-iteration run. `openai/gpt-oss-20b` runs with the gpt-oss-120b options in 24 GB of GPU memory. [`examples/local-llm/`](../examples/local-llm/README.md) holds a launch script for these models, a check that the server parses streamed tool calls, a SLURM job, and the results of a test on eight datasets.

- Coding agents stream their requests, so the server must parse tool calls in streamed responses. Qwen3-Coder often omits the opening `<tool_call>` tag when it writes text before a tool call. The streaming parsers of vLLM 0.11.0 drop such calls (the agent then writes no files), and vLLM 0.34.0 parses them. These recipes were tested with vLLM 0.34.0 and Pi 1.7.0.
- OpenCode, Cursor CLI, and Antigravity receive the prompt as one command-line argument. The adapter stops a call whose prompt exceeds 120,000 bytes, below the Linux limit of 131,072 bytes for one argument. Pi receives such a prompt as an `@file` argument, which it reads from the call's working directory.

## Calls and cost

Each iteration runs up to three calls per dataset (about `3N` calls for `--iterations N`):

| Call | Runs on | Role |
|---|---|---|
| Selection | Iterations `2..N` | Picks the parent version to build on and updates the journal |
| Modification | Iterations `1..N` | Writes `simulation.py` (or `simulation.jl`) and `proposal.json` |
| Write-up | Iterations `1..N` | Summarizes what the attempt changed and what evaluation showed |

- **Measured time and tokens:** On real scientific datasets with Claude Opus 5.5 at effort `high`, one iteration used 1.3 to 1.8 M tokens (about 90% cached input) and took 10 to 15 minutes. With Codex CLI on two 2D PDE datasets of The Well, one iteration used 0.7 to 0.9 M tokens with `gpt-6.2-astra` and 1.2 to 1.8 M with `gpt-6.2-sol` (about 84% cached input) and took 3 to 8 minutes, at every effort from `low` to `xhigh`. On small 1D synthetic problems with Claude Opus 5.5 at effort `xhigh`, one iteration used ~0.85 M tokens (mostly cached input). Costs scale with archive size and program length. A smaller model reduces the tokens per iteration; a lower effort changes them little, so the number of iterations a search needs sets most of the cost of a run.
- **Video analysis mode (`--analysis-media video`, off by default):** Video mode renders MP4 rollouts (`dataset_observation.mp4`, `candidate_rollout.mp4`, and write-up comparison clips) for agents whose model supports video tools. Leave it off (`--analysis-media none`, default) unless you specifically want visual trajectory inspection, because video tool calls add extra turns and consume more tokens per iteration (measured with Codex `gpt-6.3-astra@medium` and `H=64` on two 2D cylinder datasets: 1.3 to 1.7 M total tokens per iteration at 93% cached input over 10 iterations). Pair with `--metrics-feedback minimal` to isolate visual feedback, and keep video runs short.
- **Retries and repair:** A failed preflight check triggers at most one repair round. Stalled or empty attempts are retried within the call time budget. Exact counts appear in `call_usage.jsonl` and `metrics.json` (`tokensByCall`).
- **Usage limits and pacing:** Subscription plans enforce weekly or rolling usage limits in addition to per-window rate limits. Check your remaining allowance before launching a run (`/usage` in Claude Code or Sakana Code, **Settings > Account** in Sakana Code Desktop, `/status` in Codex CLI), and start with 2 or 3 iterations per run so you can inspect results and continue with `--previous-kb` as needed. If your provider refuses a call due to a quota limit, AutoSim exits immediately with code `75`. If the provider refuses the agent's credentials (an expired login, an invalid API key), AutoSim exits with code `26` and prints the provider's message and the login command of the harness. A model name that the agent CLI or its provider does not know (HTTP 404, model not found) also stops the run at the first call with code `26`; the fix names the model and where the agent lists its models (`/model` in Claude Code, Codex CLI, Gemini CLI, Antigravity, and Sakana Code, `opencode models`, `pi --list-models`, `agent models` for Cursor). In both cases, run the command the stop prints (a continuation when a version was recorded, otherwise the same command in a new directory).

## Writing your own adapter (advanced)

Any executable works as an agent. Pass its path to `--agent <path>` or set `command: <path>` in `agent.yaml` (resolved relative to `agent.yaml`). AutoSim runs the executable with no arguments in a fresh per-call working directory:

- **Input:** AutoSim writes the prompt to `PROMPT.md` (or `PROMPT_REPAIR.md` on a repair round) and pipes the same text to `stdin`.
- **Call type and output files:**

| Call | `AUTOSIM_INTERNAL_AGENT_CALL` | Files AutoSim reads |
|---|---|---|
| Modification | unset | `simulation.py` (or `simulation.jl`), `proposal.json`, optional `candidate.json` (falls back to last fenced code block defining `$AUTOSIM_INTERNAL_ENTRY_FUNCTION`, defaulting to `rollout`, on stdout) |
| Selection | `selection` | `$AUTOSIM_INTERNAL_AGENT_REPLY_FILE` (for example `reply.md`), else stdout |
| Write-up | `summary` | `$AUTOSIM_INTERNAL_AGENT_REPLY_FILE`, else stdout |

- **Token reporting:** Print a single JSON line `{"input_tokens": N, "output_tokens": M}` on stdout.
- **Usage-limit exit:** Print `AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT <ISO-UTC> <message>` as the last stdout line and exit with status `75`.
- **Authentication exit:** Print `AUTOSIM_INTERNAL_AGENT_AUTH_FAILED <ISO-UTC> <message>` as the last stdout line and exit with status `77`. AutoSim stops the run with exit code `26`.
- **Unknown model exit:** Print `AUTOSIM_INTERNAL_AGENT_MODEL_NOT_FOUND <ISO-UTC> <message>` as the last stdout line and exit with status `78`. AutoSim stops the run with exit code `26`.

### Expected file formats for scripted adapters

- **`proposal.json`** (`src/protocol/proposalProtocol.ts`): exact keys `parentSimulationIds` (0 or 1 parent ID; `[]` on iteration 1), `observationIds` (1 to 12 IDs from the prompt), `hypothesis` (12 to 1,200 chars), `change` (8 to 1,200 chars), and `expectedChanges` (1 to 12 validation metric names mapped to `increase`, `decrease`, `toward_1`, or `unchanged`; no `test` or `ood` metrics). Invalid or missing proposals receive one repair round; if still invalid, evaluation proceeds with `proposalWaived`.
- **`candidate.json`** (`src/protocol/candidateArtifactProtocol.ts`, optional): defaults to `{"schema": "autosim.candidate-choice/v1", "kind": "inline"}`. Other kinds (`configure`, `fork`, `author`, plus `uses`) manage reusable capabilities under `capability/` as described in the modification prompt's `Output` section.
- **Selection reply:** Three sections in order: `### DESCRIPTION` (one paragraph), `### SELECTION` (up to 400 chars for the journal), and `### PARENT` (one simulation ID on its own line, or `none`, followed by one sentence).
- **Write-up reply:** Plain text with no heading describing what was tried, what evaluation showed, and (for admitted versions) how equations map to code. By default (unless `--no-analysis-content` is set), the write-up prompt also asks admitted iterations for a trailing `### MATH-TO-CODE MAPPING` (JSON) section and, when due, asks every iteration for `### DISCOVERIES OF THE RUN` (the run summary) and `### PLAIN SUMMARY OF THE SEARCH` sections, which AutoSim strips before storing the write-up and saves under `analysis-content/`.

See `.github/scripts/persistence-agent.cjs` in the repository for the minimal scripted adapter used in CI. The shipped adapter (`adapters/headless.sh`) adds retries, stall detection, and output salvage under a default call budget of `AUTOSIM_AGENT_BUDGET_SECONDS=900` (720 s per attempt, 420 s idle cap; AutoSim enforces budget + 60 s). A larger budget raises the attempt cap by the difference and the idle cap in proportion; lowering reasoning effort (for example `@high` or `@medium`) also shortens slow turns. Override the headless binary with `AUTOSIM_HEADLESS_BIN`.
