# Analysis content and the Marimo interface

AutoSim generates structured scientific analysis content alongside every run so you can inspect the search visually in the interactive Marimo interface (`autosim viz ui`):

- **Math-to-code mappings** (`analysis-content/mappings/<version-id>.json`): each mathematical term of an admitted program, its category, LaTeX equation, plain-English description, and 1-based source line ranges.
- **Parameter and mechanism tracking** (`analysis-content/parameters.json`): significant fixed and fitted parameters per version, with fitted values sourced directly from the evaluator's fit records.
- **Discovery narrative** (`analysis-content/discoveries.md`): a short plain-English summary (150 to 250 words) of what the search found, which changes moved the validation score, what failed, and known limits.
- **Provenance and audit logs** (`analysis-content/provenance.json`, `calls.jsonl`, `calls/`, `state.json`).

## Default behavior and opting out

Analysis content is generated **by default** during `autosim run` and `autosim init` + `autosim iter`.

- **No extra agent calls during search:** the write-up call (call 3 of each iteration) writes the candidate summary followed by `### MATH-TO-CODE MAPPING` (for admitted versions) and, when due, `### DISCOVERIES OF THE RUN`. The framework splits these sections off before storing the write-up summary, validates them, and writes `analysis-content/`.
- **Token-efficient discoveries schedule:** `discoveries.md` is written after the first admitted version, whenever the best version changes, after every third new admitted version, and at the end of each dataset.
- **Turn off to save tokens:** pass `--no-analysis-content` to `autosim run` or `autosim init`. The write-up call then sends only the short summary prompt and writes no `analysis-content/` directory.
- **Generate or retry after a run:** run `autosim analyze --kb <run-dir>` anytime to backfill runs created with `--no-analysis-content`, or pass `--retry-failed` to regenerate versions whose write-up mapping failed validation.

## Launching the Marimo interface

`autosim setup` installs Marimo, pandas, and Plotly in the core Python environment by default. Open any finished or in-progress run with:

```sh
# Read-only interactive app mode (`marimo run`, default)
autosim viz ui runs/first

# Editable notebook mode (`marimo edit --watch`) with full Python workbench
autosim viz ui runs/first --edit

# Save notebook edits to your own file
autosim viz ui runs/first --edit --notebook ./my_analysis.py

# Open multiple runs or a runs.toml catalog
autosim viz ui runs/first runs/second
autosim viz ui runs.toml
```

Use `--host`, `--port`, and `--headless` when serving on a remote machine or over an SSH tunnel.

Inside the interface:
- **Search Lineage Tree** (top left) lets you select Model A (Focus) and Model B (Compare) across all admitted versions.
- **Discovery Overview** (top right) summarizes key mathematical shifts and score jumps.
- **Visual & Quantitative** (default tab) plots interactive observed vs. predicted comparisons and signed residuals directly from `rollouts/*.npz` (with sample, field/channel, and forecast-step controls) alongside the scorer's per-step error curve.
- **Compare (A vs B)** pairs a clickable metrics table with an all-versions scatter plot and equation-level term differences.
- **Equations**, **Math & Code**, and **Source & Diff** inspect each version's equations, line-by-line mapping, unified/side-by-side diffs, and development journal.
- **Python workbench** (available in `--edit` mode) exposes reactive `run`, `version_a`, `version_b`, `metrics_df`, `mechanisms_df`, `params_df`, and `step_curves_df` objects.

If `analysis-content/` is absent (for example after `--no-analysis-content`), the interface degrades cleanly to the KB's write-up summaries, metrics, source diffs, and rollout previews.

## File formats

### Math-to-code mapping (`analysis-content/mappings/<version-id>.json`)

```json
{
  "schema": "autosim.math-code-mapping/v1",
  "versionId": "plankton_patches-s003",
  "language": "python",
  "sourceSha256": "<SHA-256 of the version source, UTF-8>",
  "overview": "One or two sentences on what the program models.",
  "symbols": [{"symbol": "P", "meaning": "prey concentration", "unit": "1"}],
  "entries": [
    {
      "term": "prey diffusion",
      "category": "diffusion",
      "equation": "\\partial_t P = D_P \\nabla^2 P + R_P",
      "description": "Prey spreads laterally by isotropic diffusion.",
      "lines": [[18, 22]],
      "parameters": ["D_P"]
    }
  ]
}
```

Valid categories: `advection`, `diffusion`, `reaction`, `forcing`, `closure`, `boundary condition`, `initial condition`, `numerical scheme`, `fitted parameter`, `constraint`, `other`.

### Validation checks and failure handling

Before writing a mapping, AutoSim verifies that:
- the reply parses as one JSON object with an overview;
- every entry has a unique `term`, a valid `category`, a non-empty LaTeX `equation` without `$` delimiters, a `description`, and 1-based inclusive line ranges within the version source;
- `sourceSha256` matches the stored candidate source.

Before writing `discoveries.md`, AutoSim verifies that it has 40 to 300 words, contains no code block, names the best version, and names no version ID absent from the run.

A failure in analysis-content validation never fails or aborts a search iteration: it is recorded in `analysis-content/calls.jsonl` and can be backfilled later with `autosim analyze --kb <run-dir> --retry-failed`.

## Backfill command (`autosim analyze`)

```sh
autosim analyze --kb runs/first                     # uses the run's recorded agent
autosim analyze --kb runs/first --agent claude      # override the agent
autosim analyze --kb runs/first --versions id1,id2 --no-discoveries
autosim analyze --kb runs/first --retry-failed
```

`autosim analyze` keeps valid mappings already on disk, runs one bounded repair round per failed reply, prints a JSON summary to stdout, and exits with status `4` if any requested mapping or `discoveries.md` could not be written.

## Cost accounting and sandbox isolation

- `metrics.json` reports `analysisContentUsage` (separate `calls` from `autosim analyze`, plus `fromWriteup` counts for sections captured during the search's write-up call).
- `summary.md` includes an `analysis-content:` summary line when content was generated.
- Inside the Linux `bubblewrap` agent sandbox, `analysis-content/` is hidden from all search calls so generated summaries never leak into the search loop.
