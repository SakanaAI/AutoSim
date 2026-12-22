# Viewer data

`autosim viz export <run-dir>... --out <dir>` writes the data of the results page: one directory per
dataset of each run, and an index. The reader is `py/autosim_render/viewer_data.py` (`python -m
autosim_render viewer-data`, a JSON request `{runs, out}` on stdin); `exportViewerData({runDir,
outDir})` in `src/viz/viewerData.ts` runs it with the data plane interpreter for the CLI and for
`autosim viz ui`. The run directory is only read: the KB is read from a temporary copy of
`kb.sqlite` and its `-wal` and `-shm` files, so a running run can be exported. The written files hold
only relative paths (texts copied from the run, such as its log lines, stay as written). The schema
is `autosim-viewer-data/1`.

## Layout

```text
<out>/
  runs.json                     index: {schema, title, runs: [entry, ...]}
  <key>/
    run.json                    the dataset's data (fields below)
    rollout/<version id>.json   frames of a 2D field: {versionId, samples: [{pred, error, errorScale}]}
    code/<version id>.py|.jl    a program that no file of the run directory holds (see codeFile)
    views/...                   files of the application's views, copied from <run>/views/
    media/<clip>.mp4            rendered clips, only when the run stored no rollout arrays
```

`<key>` is the run directory's name, with `-<dataset id>` when the run has several datasets, and
`-2`, `-3` when two exported runs have the same name. The page uses the key in its URL
(`#run=<key>`). An export replaces `runs.json` and the `<key>/` directories it writes, and refuses
to replace a directory that does not hold viewer data. Other files of `<out>` are kept.

A `runs.json` entry is `{key, title, description, label, datasetId, versions, rollout}`, where
`versions` is the number of admitted versions and `rollout` the kind of the rollout view (`field2d`,
`profile1d`, `series`, `predict1d`, `predict2d`, `clip` or `none`).

## Sources

Run files: `kb.sqlite` (tables `datasets`, `simulations`, `analyses`, `lineage`), `trace.jsonl`
(one row per attempt), `run.json`, the seed named by `run.json` `seed.path` (else
`application-seed.json` in the run directory), `metrics.json`, `status.json`, `summary.md`,
`analysis-content/`, `attempts/<attempt id>/`, `rollouts/`, `views/manifest.json`,
`problem/<dataset id>/`, and the application directories of `run.json` `spec.applications` (the
dataset's `ProblemSpec`) when they still exist. Without the application directory, the display is
inferred from the stored arrays and the export reports a warning.

## `<key>/run.json`

| Field | Source |
|---|---|
| `schema` | `autosim-viewer-data/1` |
| `key`, `datasetId` | the key above; the KB dataset id |
| `title` | the application's display name (seed `applications[].displayNames`, else `ProblemSpec.display_name`), else the first heading of the dataset description without its `<id>:` prefix, else the dataset id |
| `description` | first paragraph of the dataset description |
| `datasetDescription` | the `## Dataset description` section of the prompt of the dataset's first attempt (`attempts/<id>/prompt.md`), the text the agent was given; the seed `datasets[].description` when no prompt is kept; empty when the description was withheld. The KB keeps the description as the selection call rewrote it, so it is not used |
| `fieldNames` | KB `datasets.fieldNames` |
| `goal` | `problem/<id>/goal.json`: `question`, `hypothesis`, `criteria` |
| `split` | `ProblemSpec` sizes (`n_train`, `n_val`, `n_test`, `n_steps_input`, `rollout_horizon`); empty without the application |
| `info` | `runId`, `startedAt` and `git` (`git.sha`) from `run.json`; `agent` (`spec.agent`, the file name when it is a path), `language` (`spec.modelLang`), `analysisMedia` (`"video"` or `"none"`, plus `analysisMediaFps` and `analysisMediaCases` when `"video"`), and optional `metricsFeedback` (`"minimal"` when set); `durationS` from `metrics.json` `durationMs`, else `status.json` `elapsedSeconds`; `tokens` (`{input, output}` summed over `metrics.json` `tokensByCall`, null when none); `iterations` (trace rows of the dataset), `admitted`, `rejected`; `lines` (list lines of the `## Run` section of `summary.md`); `source` (the run directory's name) |
| `defaultMetric` | `run.json` `defaultMetrics[<id>].metric` when the versions have it, else `valRmse` |
| `selectionMetric` | `objectiveScore` when the versions have it, else `valRmse` |
| `metrics[]` | `{key, label, description, unit, direction, group, custom, selection}` per shown metric: the default metric first, then `objectiveScore`, `valRmse`, the declared metrics, `valRmsePerChannel::*`, normalized, train and test RMSE (at most 40). Declarations come from the seed `applications[].metricDefinitions[<id>]` and `problem/<id>/metrics/*.json`; `direction` is the declared one, else inferred from the name; `custom` is true for a declared metric that is not built in |
| `bestId` | the version the run reports (`reportedVersion.simulationId` of the dataset's last trace row), else the best version by the default metric |
| `versions[]` | one entry per admitted version, in creation order (fields below) |
| `rejected[]` | one entry per attempt the gate refused (fields below) |
| `rollout` | the rollout view, or null (below) |
| `timeLabel` | `Forecast step` |
| `discoveries` | `analysis-content/discoveries.md` without a leading `What the run found` heading and without the closing line `_Written after iteration N of the run._` |
| `discoveriesAfterIteration` | the N of that closing line, else null |
| `summary` | `analysis-content/plain-summary.md` |
| `generatedViews` | `views/manifest.json` (`autosim-views/1`) for the dataset: `{views, viewer, versions: {<id>: {label, error, views: [{name, title, caption, error, files: [{path, kind}]}]}}}`; files are copied to `<key>/views/` and paths outside `views/` are dropped |
| `runStatus` | `status.json` (`autosim-run-status/1`) at export time: `status`, `startedAt`, `updatedAt`, `refreshSeconds`, `datasetId`, `iteration` (1-based), `totalIterations` and the other progress keys, with `lastError` and `recentLines` as the run wrote them (log lines can name paths of the machine that ran it) |
| `continuation` | `run.json` `continuation`, else null |
| `parameterTracking` | `analysis-content/parameters.json`: `{parameters, categories}` |

Version ids in texts (notes, modifications, code, summaries, discoveries) are written as people read
them: `V<n>` for the dataset's own versions, `<dataset id> V<n>` for another dataset of the run. Both
stored forms, `<dataset id>-v<n>` and `<dataset id>-s<nnn>`, are renamed. Identifier fields (`id`,
`parents`, `parent`, `bestId`, `attemptId`, `versionsWithRollout`, the keys of `perStep`, `clips`
and `generatedViews.versions`) keep the stored id.

### `versions[]`

| Field | Source |
|---|---|
| `id`, `short`, `number` | KB `simulations.id`; `V<n>`; n |
| `iteration` | `iteration` of the trace row that admitted the version, counted from 0 per dataset (the page shows `iteration + 1`) |
| `parents` | KB `lineage` |
| `status`, `tier`, `language`, `createdAt` | `admitted`; KB `mcTier`, `language`, `createdAt` |
| `attemptId` | `attemptId` of the admitting trace row |
| `metrics` | KB `simulations.metrics`, restricted to the keys of `metrics[]`; null for a missing or non-finite value |
| `notes` | KB `simulations.notes` |
| `modification` | `proposal.change` of the admitting trace row, else KB `analyses.proposedChange` |
| `code`, `codeOrigin` | `attempts/<attempt id>/candidate.py` or `.jl` (`attempt`) or KB `runCode` (`kb`): the one whose SHA-256 the mapping records, else the attempt file |
| `codeFile` | `{base: "run", path: "attempts/<id>/candidate.<ext>"}` when that file holds the shown code, else `{base: "data", path: "code/<id>.<ext>"}` written under `<key>/` |
| `mapping` | `analysis-content/mappings/<id>.json` |
| `parameters`, `terms` | the version's entry of `analysis-content/parameters.json` |

### `rejected[]`

| Field | Source |
|---|---|
| `id` | `rejected-<iteration>` (a refused attempt has no version id; its trace row names the id the next admitted version takes) |
| `iteration`, `attemptId` | the trace row |
| `parent` | `exploration.parentId`, else `selection.parentId`, else the first `proposal.parentSimulationIds`, else the first `declaredParents` |
| `reason`, `detail` | first line (240 characters) and the first 1200 characters of `eval.message` |
| `summary` | `summary.text` when the write-up went to the journal (`summary.target` is `journal`) |
| `modification` | `proposal.change` |

### `rollout`

Read from the stored rollouts, `rollouts/<version id>@<attempt>.npz` (the admitting row's
`rolloutArtifact`, else a file matching the version id): `truth_i`, `pred_i`, `data_in_i`,
`scalars_i` (`[T, *spatial, C]`), `n_samples`, `sample_ids`, `dt`, `field_names` and
`val_per_step_rmse`. The kind follows from the truth shape and the `ProblemSpec`:

- `series`: every spatial axis has size 1. Fields `output`, `channels`, `steps`, `dt`, `timeUnit`,
  `cases` (`{index, label}`, at most 8), `caseTarget`, `casePred` (`[T, C]` per case), `perStep`
  (`valRmse` and `channel::<name>` per step), `nExamples` (`valNScoredIc` of the reported version).
- `profile1d`: one spatial axis, a 2D field with one row, or a `ProblemSpec.render_profile` (a
  profile tiled over the first axis; the first channel's mean over that axis is shown). Fields
  `fields`, `x` (`render_profile.x0 + k * dx`), `xLabel`, `yLabel`, `steps`, `dt`, `timeUnit`,
  `samples` (`{index, label, truth, start}`, at most 3), `pred`, `perStep`.
- `field2d`: other fields; a 3D field shows the mid-plane of its last spatial axis and sets
  `sliceNote`. Fields `fields`, `origin`, `dt`, `timeUnit`, `samples` (`{index, label, steps,
  height, width, range, truth}` with one PNG sprite per field, frames stacked vertically, at most 3),
  `perStep` (`valRmse` and `valRmsePerChannel::<name>`). The frames of a version are in
  `<key>/rollout/<version id>.json`, one entry per sample: `pred` (one sprite per field, on the
  `range` of the sample's data, `0` to `255` for `lo` to `hi`), `error` (one sprite per field of
  simulation minus data, on its own scale) and `errorScale` (that scale per field). An error frame
  is encoded around zero: `128` is zero, `1` and `255` are `-errorScale` and `+errorScale` (larger
  errors are clipped to them), `0` is a value that is not finite. `errorScale` is the 99.5th
  percentile of the absolute error of the sample's frames for that field (the largest absolute error
  when the percentile is zero; `0` when the error is zero everywhere), so a version with a small
  error shows its pattern.
- `predict1d`: non-autoregressive `predict` archive (`predict_format = 1` or `all_target__*` without
  `truth_0`) whose outputs have at most one non-singleton axis per example. Fields `mode`
  (`tabular` or `profile`), `outputs`, `nExamples`, `sampleIndices`, `allTarget`, `allPred`,
  `inputFeatures`, `inputCoverage` (`all` or `cases`), `inputValues`, `cases`, `caseTarget`,
  `casePred`, and (for 1D curve outputs) `x`, `caseProfileTarget`, `caseProfilePred`,
  `caseInputProfile`.
- `predict2d`: `predict` archive whose output has at least two axes > 1 per example. Fields
  `outputs`, `inputs` (`field2d` or `vector` metadata), `origin`, `samples` (`index`, `label`,
  `height`, `width`, `outputs` PNG sprites and `[lo, hi]` ranges, `inputs` PNG sprites or numeric
  vectors), `nExamples`, `sliceNote`. Per-version `rollout/<version id>.json` holds `pred`, `error`,
  `errorScale`, and per-example `rmse`.
- `clip`: no stored rollout, and `<run>/viz/<version id>*.mp4` exist. Fields `clips`, `clipLayout`.

All kinds carry `kind` and `versionsWithRollout`. `perStep.valRmse` is the scorer's per-step RMSE
over all scored windows (`val_per_step_rmse`), else the RMSE of the retained samples. `dt` is kept to
six significant digits; `timeUnit` is `render_profile.lead_unit`, else `step`. A sample label is
`Forecast from <date>` for a dataset with `calendar_scalars`, else `Validation example`, `window`
or `trajectory <n>`.

## What a run does not record

- `split` needs the application directory; it is empty when the directory is gone.
- `modification` is empty when the agent wrote no proposal (`proposal.json`): the trace row and
  `analyses.proposedChange` both take it from there.
- `iteration` and `attemptId` are null for a version without a trace row (a KB copied by a
  continuation keeps the earlier run's versions, whose rows are in the earlier run's trace).
