# Glossary

Short definitions of terms that appear in AutoSim logs, summaries, CLI output, and documentation.

- **Admission and admission tiers (`mcTier`):** After evaluating a candidate program on validation data, AutoSim decides whether to store it in the knowledge base. Any candidate that executes and returns the expected array shape is admitted (tier `execution`). Higher tiers record stricter checks:
  - `none`: failed to execute or returned the wrong shape (rejected).
  - `execution`: ran and returned the expected shape (admitted).
  - `mc1_finite`: output stayed finite with temporal amplitude within `0.5` to `2.5` times the target over the selection horizon.
  - `error` (printed as `error_bounded` in run logs): satisfies `mc1_finite` with validation RMSE at most `1e5`, stability ratio at most `1000`, and conservation drifts at most `1e5`. This is the highest passing tier (the name refers to bounded error).
- **Application directory (`--app`):** A folder outside AutoSim (typically `<your-repo>/autosim/`) that defines your datasets, data loaders, descriptions, optional custom metrics, rubrics, and `agent.yaml`. AutoSim loads it at run time without modifying the installed package.
- **Attempt vs. version (simulation):** Every iteration produces one **attempt** stored under `attempts/<uuid>/`, whether it passes or fails. An admitted attempt becomes a **version** (also called a **simulation**, ID `<dataset>-sNNN`) in the knowledge base and can be chosen as a parent for later iterations.
- **Capability:** An optional, content-addressed reusable code module stored in the knowledge base that candidates can configure, fork, or import via `candidate.json`. Standard runs usually emit self-contained `inline` programs (`simulation.py`) without creating capabilities.
- **Homogenizer control:** A baseline evaluated at run start that predicts the spatial mean of the last observed frame at every cell and step.
- **Knowledge base (KB, `kb.sqlite`):** The SQLite database that stores a run's datasets, admitted simulations, analyses, lineage tree, observations, calibrations, and development journal. Only the AutoSim control plane writes to it; agents read a filtered per-call copy through the `autosim` shim.
- **Observation workbench:** The train-only diagnostic layer that generates dataset profiles, training-frame images (`dataset_observation.png`), and candidate residual cards (`candidate_residual.png`) shown to the agent.
- **Persistence control:** A baseline evaluated at run start that repeats the last observed input frame unchanged for every predicted step. Validation and test RMSE are reported beside persistence so you can judge improvement immediately.
- **Reported version:** The single admitted version chosen per dataset for the final summary, `simulation best`, `kb status`, `viz graph`, and held-out test evaluation. By default it is the admitted version with the lowest selection score (hook `objective`, else validation RMSE) whose rollout stayed finite, whose `valDynamicsPenalty` is below `0.7` (dynamics gate), and whose code is not labelled a frame-copying persistence shortcut (`codeGenuine != 0`). If no version passes those checks, the lowest-scoring version is reported.
- **Rollout and `fit(train)`:** Every candidate defines `rollout(initial_window, scalars, dt, n_steps, static_fields=None)` to predict future frames. It may also define `fit(train)` to fit parameters on training trajectories before evaluation, and optional `parameters()` to report fitted values in structured form.
- **Rubric (`rubrics/<id>.json`):** Optional JSON attached to a dataset listing required physical components (`components`), known shortcuts to avoid (`cheatSignatures`), and notes. Shown unchanged to every modification call.
- **Run bundle:** The directory holding `kb.sqlite` plus `summary.md`, `metrics.json`, `run.json`, `trace.jsonl`, `attempts/`, and `rollouts/`.
- **Scientific goal (`goals/<id>.json`):** An optional research question, hypothesis, criteria list, and goal metrics shown unchanged to every agent call. Goals guide the search and write-ups without changing admission or the scalar selection score.
- **Seed:** Used in four distinct contexts in AutoSim:
  1. **Seed JSON** (`application-seed.json` or `--seed`): dataset definitions and access code loaded into the KB at run start.
  2. **Evaluation seed** (`AUTOSIM_INTERNAL_EVAL_SEED`): RNG seed fixing which validation and test windows are sampled.
  3. **Confirmation seed:** A second, fresh evaluation seed used to re-score each admitted candidate.
  4. **Sample seed** (`viz frames --seed`): selects which trajectories are rendered.
- **Terminal horizon:** The longer rollout horizon used for held-out test evaluation (default target `256` steps, automatically stepped down to the largest feasible horizon supported by your dataset's trajectory length).
