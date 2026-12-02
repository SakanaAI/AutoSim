---
name: autosim-quickstart
description: Install, verify, and run AutoSim built-in examples (damped-wave install check, plankton-patches, turbulent-radiative-layer-2d). Use when installing AutoSim, running autosim setup or autosim doctor, testing an installation, or trying an AutoSim example.
---

# AutoSim Quickstart and Examples

Verify an AutoSim installation and run a built-in example before applying AutoSim to a user's own dataset. Never modify files inside the installed `autosim` package.

## 1. Check the installation

```sh
autosim --version
autosim doctor
```

If Python is not configured yet, create the environment and re-check:

```sh
autosim setup
autosim doctor
```

Optional extras (`media`, `well`, `solvers`, `julia`, `test`) can be added anytime with `autosim setup --extras <profiles>`. Ask the user which coding agent, model, and effort to use for search calls (`--agent <harness>:<model>[@<effort>]`), and verify it with `autosim doctor --agent <spec>`.

## 2. Damped-wave install check (`damped-wave`)

Copies a small synthetic wave application into a fresh directory outside the package, stages data, verifies the exact reference program (`valRmse ~1.6e-8`), and runs 2 search iterations:

```sh
autosim example copy demo && cd demo && git init
eval "$(autosim setup --show)"
"$AUTOSIM_EVAL_PYTHON" autosim/tools/stage_damped_wave.py autosim/data
autosim doctor --app autosim

# Optional no-agent check of the evaluator (do not show reference_damped_wave.py to the search agent)
autosim evaluate --app autosim --datasets damped_wave --program autosim/tools/reference_damped_wave.py

# 2-iteration search into a fresh run directory outside demo/
autosim run --app autosim --datasets damped_wave \
  --agent <harness>:<model> --iterations 2 --kb ../runs/demo/kb.sqlite
```

For a no-provider smoke test of the pipeline, pass `--agent ./agents/persistence-agent.cjs`.

## 3. Multi-iteration synthetic search (`plankton-patches`)

A two-field prey-grazer system on a 48 x 48 periodic grid whose generating model stays hidden from the search agent (`stage_plankton.py` generates data in 20 to 30 s):

```sh
autosim example copy plankton --example plankton-patches && cd plankton && git init
eval "$(autosim setup --show)"
"$AUTOSIM_EVAL_PYTHON" autosim/tools/stage_plankton.py autosim/data
autosim doctor --app autosim

autosim run --app autosim --datasets plankton_patches \
  --agent <harness>:<model> --iterations 5 --kb ../runs/plankton-1/kb.sqlite
```

## 4. Paper benchmark example (`turbulent-radiative-layer-2d`)

2D compressible turbulence from The Well (requires `autosim setup --extras well` and a 0.72 GB download):

```sh
autosim example copy trl2d --example turbulent-radiative-layer-2d && cd trl2d
```

Follow the printed commands (keep `../the_well` outside the `trl2d` repository and export `TRL2D_DATA_ROOT`).

## 5. Inspect the run

```sh
autosim viz ui ../runs/demo
autosim simulation best --dataset damped_wave --kb ../runs/demo
```

Read `../runs/demo/summary.md` to summarize validation RMSE, held-out test status, and the winning program for the user.
