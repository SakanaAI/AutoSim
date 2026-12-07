# Damped wave: a starter application

A minimal application directory for AutoSim ([applications guide](https://github.com/SakanaAI/AutoSim/blob/main/docs/applications.md)). Copy `autosim/` into your own project and replace the starter dataset `damped_wave` (a damped travelling wave). It needs only the core Python environment from `autosim setup` (reads HDF5 files with `h5py`).

## Quick run

```sh
# 1. Copy the application and stage its data into autosim/data/ (Git-ignored, hidden from agents and candidates)
autosim example copy my-application --stage && cd my-application

# 2. Score the exact reference program (prints JSON; its "valRmse" key reads about 1.6e-8)
autosim evaluate --app autosim --datasets damped_wave --program autosim/tools/reference_damped_wave.py

# 3. Run a 2-iteration search with your coding agent
autosim run --app autosim --datasets damped_wave --agent claude --iterations 2 --kb ../runs/first/kb.sqlite

# 4. Open the results viewer in your browser
autosim viz ui ../runs/first
```

### Agent-free check and contract tests

```sh
# Full search loop without an LLM (uses the scripted persistence agent)
autosim run --app autosim --datasets damped_wave --agent ./agents/persistence-agent.cjs \
  --iterations 2 --kb ../runs/check/kb.sqlite

# Application contract tests (needs pytest: autosim setup --extras test); the first line sets AUTOSIM_EVAL_PYTHON
eval "$(autosim setup --show)"
"$AUTOSIM_EVAL_PYTHON" -m pytest autosim/tests -q
```

Set `DAMPED_WAVE_DATA_ROOT` to store staged data in a different directory, and export it for every command above. To stage by hand instead of `--stage`, see "Staging an example by hand" in [docs/applications.md](https://github.com/SakanaAI/AutoSim/blob/main/docs/applications.md).

## Layout

| Path | Role |
|---|---|
| `autosim/__init__.py` | `NAME` and `problems(registry)` registering `damped_wave` |
| `autosim/access/damped_wave.py` | Split loader reading the staged HDF5 files |
| `autosim/descriptions/damped_wave.md` | Dataset description shown to the agent |
| `autosim/metrics/damped_wave.json`, `damped_wave.py` | Problem metrics (`autosim-metrics/1`) and per-case metric functions |
| `autosim/tools/stage_damped_wave.py` | Generates and stages the HDF5 files |
| `autosim/tools/reference_damped_wave.py` | Exact solver for install checks (never shown to the agent) |
| `autosim/tests/` | Contract tests (`conftest.py` adds `$AUTOSIM_EVAL_PYDIR` to `sys.path`) |
| `agents/persistence-agent.cjs` | Scripted adapter that replies with a persistence baseline |
