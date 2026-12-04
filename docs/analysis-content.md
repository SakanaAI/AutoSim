# Analysis content and the Marimo interface

AutoSim generates structured scientific analysis content alongside every run so you can inspect the search visually in the interactive Marimo interface (`autosim viz ui`):

- **Math-to-code mappings** (`analysis-content/mappings/<version-id>.json`): each mathematical term of an admitted program, its category, LaTeX equation, plain-English description, and 1-based source line ranges.
- **Parameter and mechanism tracking** (`analysis-content/parameters.json`): significant fixed and fitted parameters per version, with fitted values sourced directly from the evaluator's fit records.
- **Run summary** (`analysis-content/discoveries.md`): one or two plain sentences on the best version and its main mechanism, then at most 10 list lines, one version change per line with the added or changed mechanism in bold. No heading and no score values.
- **Plain-language summary** (`analysis-content/plain-summary.md`): at most two plain sentences (20 to 50 words) for a reader who is not a specialist: what the search looks for and what it has found so far, without mathematics, numbers, variable names or version names.
- **Provenance and audit logs** (`analysis-content/provenance.json`, `calls.jsonl`, `calls/`, `state.json`).

## Default behavior and opting out

Analysis content is generated **by default** during `autosim run` and `autosim init` + `autosim iter`.

- **No extra agent calls during search:** the write-up call (call 3 of each iteration) writes the candidate summary followed by `### MATH-TO-CODE MAPPING` (for admitted versions) and, when due, `### DISCOVERIES OF THE RUN` and `### PLAIN SUMMARY OF THE SEARCH`. The framework splits these sections off before storing the write-up summary, validates them, and writes `analysis-content/`.
- **Token-efficient discoveries schedule:** `discoveries.md` and `plain-summary.md` are written from the same reply, after the first admitted version, whenever the best version changes, after every third new admitted version, and at the end of each dataset.
- **Comparisons only with the parent:** the write-up of a version describes its change from its parent, and the run summary compares each version only with its parent. AutoSim writes no text comparing a version with other versions; compare versions from their metrics, curves and code.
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

Versions are named `V1`, `V2`, ... in the generated text. File names and the `versionId` field use the ID stored in the KB, `<dataset>-v<n>` (for example `plankton_patches-v3`); a run made before this naming stored `<dataset>-s<nnn>` (`plankton_patches-s003`), and its files keep those IDs.

### Math-to-code mapping (`analysis-content/mappings/<version-id>.json`)

```json
{
  "schema": "autosim.math-code-mapping/v1",
  "versionId": "plankton_patches-v3",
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

### Run summary (`analysis-content/discoveries.md`)

Markdown without a heading: one or two sentences that name the best version and its main mechanism, then one list line per version change in the order the versions were found. When a run has more versions than 10 lines allow, one line covers consecutive steps (`- V6 to V9 (from V5): ...`), and a short dead-end note may take one line. Versions are named as in the version table (`V4`); scores stay in the metrics files.

```markdown
The best version is V2, which multiplies the state by a decay factor that the fit step sets from the training split instead of fixing it.

- V1: **fixed decay factor** multiplies the state at every step.
- V2 (from V1): **fitted decay factor**, 0.85 per step from the training split; it improved on its parent.
- Dead end: an **explicit growth term** tried from V1 was rejected because its rollout was not finite.
```

Under the default schedule the file ends with a line `_Written after iteration <n> of the run._`. Files written by earlier versions of AutoSim start with the heading `### What the run found`; `autosim viz ui` shows them as written.

### Plain summary (`analysis-content/plain-summary.md`)

```text
The search looks for a short program that predicts how a fading pattern on a grid changes from one moment to the next. The best program learns how fast the pattern fades from the recorded past and follows the recordings much more closely than a fixed rate.
```

### Validation checks and failure handling

Before writing a mapping, AutoSim verifies that:
- the reply parses as one JSON object with an overview;
- every entry has a unique `term`, a valid `category`, a non-empty LaTeX `equation` without `$` delimiters, a `description`, and 1-based inclusive line ranges within the version source;
- `sourceSha256` matches the stored candidate source.

Before writing `discoveries.md`, AutoSim verifies that:
- it has no heading, table or code block;
- it opens with one or two sentences, followed by 1 to 10 list lines and nothing after them (sentences are counted at `.`, `!` or `?` before a capital letter or the end of the text; `e.g.`, `et al.` and similar abbreviations end no sentence);
- each list line has a mechanism in bold and does not join two version changes with a semicolon;
- it holds no score change (two numbers joined by `->`, `→` or `=>`, or two decimals joined by `to`, such as `0.0721 -> 0.0709`) and no number next to a score name (`valRmse`, `trainRmse`, `objectiveScore`, `RMSE`, `score`, `objective`); other numbers, such as a fitted parameter value, are allowed;
- it has 15 to 250 words, names the best version, and names no version (`V<n>`) absent from the run.

Before writing `plain-summary.md`, AutoSim verifies that it is one paragraph of at most two sentences and 15 to 65 words with no heading, list or table, no digit (so no number and no version name), and none of the characters `$`, `\`, `^`, `_`, `{`, `}`, `=`, `*`, `#`, `|` and the backtick. The two texts are checked separately: a failed plain summary does not keep a valid `discoveries.md` from being written, and the reverse. When `autosim analyze` repairs a reply in which one of the two texts passed, the repair prompt asks the agent to copy that text unchanged.

A failure in analysis-content validation never fails or aborts a search iteration: it is recorded in `analysis-content/calls.jsonl` and can be backfilled later with `autosim analyze --kb <run-dir> --retry-failed`.

## Backfill command (`autosim analyze`)

```sh
autosim analyze --kb runs/first                     # uses the run's recorded agent
autosim analyze --kb runs/first --agent claude      # override the agent
autosim analyze --kb runs/first --versions id1,id2 --no-discoveries
autosim analyze --kb runs/first --retry-failed
```

`autosim analyze` keeps valid mappings already on disk, runs one bounded repair round per failed reply, prints a JSON summary to stdout, and exits with status `4` if any requested mapping, `discoveries.md` or `plain-summary.md` could not be written. `--no-discoveries` skips both texts.

## Cost accounting and sandbox isolation

- `metrics.json` reports `analysisContentUsage` (separate `calls` from `autosim analyze`, plus `fromWriteup` counts for sections captured during the search's write-up call).
- `summary.md` includes an `analysis-content:` summary line when content was generated.
- Inside the Linux `bubblewrap` agent sandbox, `analysis-content/` is hidden from all search calls so generated summaries never leak into the search loop.
