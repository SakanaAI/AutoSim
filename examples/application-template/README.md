# Application template

A minimal application directory for AutoSim ([applications guide](https://github.com/SakanaAI/AutoSim/blob/main/docs/applications.md)). Copy `autosim/` into your own project and replace the toy dataset `app_template_toy`. It needs only the core Python environment from `autosim setup` (reads HDF5 files with `h5py`).

## Quick run

```sh
autosim example copy my-application && cd my-application
git init
eval "$(autosim setup --show)"

# 1. Stage toy data into autosim/data/ (Git-ignored, hidden from agents and candidates)
"$AUTOSIM_EVAL_PYTHON" autosim/tools/stage_toy.py autosim/data

# 2. Verify the application and score the exact reference program (val RMSE ~1.6e-8)
autosim doctor --app autosim
autosim evaluate --app autosim --datasets app_template_toy --program autosim/tools/reference_toy.py

# 3. Run a 2-iteration search with your coding agent
autosim run --app autosim --datasets app_template_toy --iterations 2 --kb ../runs/template-1/kb.sqlite
```

### Agent-free check and contract tests

```sh
# Full search loop without an LLM (uses the scripted persistence agent)
autosim run --app autosim --datasets app_template_toy --agent ./agents/persistence-agent.cjs \
  --iterations 2 --kb ../runs/check/kb.sqlite

# Application contract tests (needs pytest: autosim setup --extras test)
"$AUTOSIM_EVAL_PYTHON" -m pytest autosim/tests -q
```

Set `APP_TEMPLATE_DATA_ROOT` to store staged data in a different directory, and export it for every command above.

## Layout

| Path | Role |
|---|---|
| `autosim/__init__.py` | `NAME` and `problems(registry)` registering `app_template_toy` |
| `autosim/access/app_template_toy.py` | Split loader reading the staged HDF5 files |
| `autosim/descriptions/app_template_toy.md` | Dataset description shown to the agent |
| `autosim/metrics/toy.json`, `toy.py` | Problem metrics (`autosim-metrics/1`) and per-case metric functions |
| `autosim/tools/stage_toy.py` | Generates and stages the toy HDF5 files |
| `autosim/tools/reference_toy.py` | Exact solver for install checks (never shown to the agent) |
| `autosim/tests/` | Contract tests (`conftest.py` adds `$AUTOSIM_EVAL_PYDIR` to `sys.path`) |
| `agents/persistence-agent.cjs` | Scripted adapter that replies with a persistence baseline |
