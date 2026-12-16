# Driven oscillator: a predict starter application

A minimal `predict` application directory for AutoSim ([applications guide](https://github.com/SakanaAI/AutoSim/blob/main/docs/applications.md)). Each example maps dimensionless driving parameters (`omega_ratio`, `damping_ratio`) directly to steady-state oscillator response (`gain`, `phase_rad`) through `fit(train)` and `predict(driving_params)` without an autoregressive rollout. It needs only the core Python environment from `autosim setup`.

## Quick run

```sh
# 1. Stage the dataset into autosim/data/ (Git-ignored, hidden from agents and candidates)
eval "$(autosim setup --show)"
"$AUTOSIM_EVAL_PYTHON" autosim/tools/stage_driven_oscillator.py autosim/data

# 2. Score the exact reference program (prints JSON; "valRmse" is near 0.024 from measurement noise)
autosim evaluate --app autosim --datasets driven_oscillator --program autosim/tools/reference_driven_oscillator.py

# 3. Run a search with your coding agent
autosim run --app autosim --datasets driven_oscillator --agent claude --iterations 3 --kb ../runs/oscillator/kb.sqlite

# 4. Export viewer data
autosim viz export ../runs/oscillator --out ../runs/oscillator-viewer
```

### Contract tests

```sh
eval "$(autosim setup --show)"
AUTOSIM_APP_DIR="$PWD/autosim" "$AUTOSIM_EVAL_PYTHON" -m pytest autosim/tests -q
```

Set `DRIVEN_OSCILLATOR_DATA_ROOT` to store staged data in a different directory, and export it for every command above.

## Layout

| Path | Role |
|---|---|
| `autosim/__init__.py` | `NAME` and `problems(registry)` registering `driven_oscillator` (`protocol="predict"`) |
| `autosim/access/driven_oscillator.py` | Split loader reading the staged `.npz` file |
| `autosim/descriptions/driven_oscillator.md` | Dataset description shown to the agent |
| `autosim/metrics/driven_oscillator.json`, `driven_oscillator.py` | Problem metrics (`autosim-metrics/1`) and per-example metric functions |
| `autosim/tools/stage_driven_oscillator.py` | Generates and stages the `.npz` split archive |
| `autosim/tools/reference_driven_oscillator.py` | Exact steady-state transfer-function reference (never shown to the agent) |
| `autosim/tests/` | Contract tests (`conftest.py` adds `$AUTOSIM_EVAL_PYDIR` to `sys.path`) |
