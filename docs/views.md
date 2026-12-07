# Views: your own plots and animations of each version

A **view** is a Python function in your application directory that draws the data of one version: a plot, an animation, or a data series that the default rendering does not give (a phase portrait, a transect, a spectrum, a domain-specific diagnostic). You define views at setup, beside the metrics code, and AutoSim runs them for every admitted version of the run. AutoSim itself is not changed per application: it finds your file, checks it before the run, runs it after each admitted version, and lists the outputs in the run directory.

Views are for people. No prompt shows them and no agent can read them (the run directory's `views/` is hidden from the agent sandbox like `rollouts/`), and a view never changes a score, the admission or the reported version.

## Where the code goes

```text
<your-repo>/autosim/
  metrics/<kind>.py|json    the metrics code (applications.md)
  views/<dataset id>.py     the views of one dataset
  views/<dataset id>.js     optional viewer module, copied unchanged into the run directory
  views/_helpers.py         optional helper modules, imported by name from the view file
```

The file is found by the dataset id (the `problem_id` of its `ProblemSpec`); no registration is needed.

## The contract

Every top-level function whose name starts with `view_` is one view. AutoSim runs them in the order of the file:

```python
def view_<name>(data, out) -> str | None:
    """Title of the view (the first docstring line)."""
```

- `out` is a `pathlib.Path` to a fresh, empty directory that belongs to this view. Write the files there: PNG, JPEG, GIF, SVG, MP4, WebM, JSON, CSV or text. The directory is emptied before each call.
- The return value is an optional caption (a string); the first line of the docstring is the title.
- A view writes at most 50 MB and runs at most 120 s. The views of one version run in one process with a total limit of 600 s.

`data` holds the version and the retained validation cases of its scored rollout, the same windows the evaluator stores for replay (up to three per version):

| Attribute | Meaning |
|---|---|
| `data.dataset`, `data.display_name` | Dataset id and its display name |
| `data.version`, `data.label` | Stored version id (directory names) and its name for readers (for example `V3`) |
| `data.fields`, `data.scalar_names` | Field names (channel order) and scalar names |
| `data.metrics` | The version's recorded metrics (validation RMSE, your problem metrics) |
| `data.cases` | List of cases, each with the attributes below |
| `case.truth` | Target frames, float64 `[steps, *spatial, field]` |
| `case.pred` | Predicted frames, float64 `[k, *spatial, field]`; `k` is smaller than `steps` when the rollout stopped being finite |
| `case.input` | The initial window the program received, `[n_input, *spatial, field]` (or `None`) |
| `case.scalars`, `case.dt` | The case's scalars, a NumPy array in `data.scalar_names` order (index it by position: `case.scalars[data.scalar_names.index("nutrient")]`), and the time step |
| `case.finite_steps`, `case.index` | Number of finite predicted steps; position of the case in the validation split |
| `data.rollout` | `frameDtype` (frames are stored at float16, or float32 for a version at or below the solved bar), `deliveredSteps`, `requestedSteps`, `valRmse` |
| `data.dry_run` | `True` during the check before the run (see below) |

The rollout does not carry grid coordinates. Your view knows the grid of its own dataset; write the spacing or the coordinates into the view file, or read them from a file of your application directory.

Frames are stored at reduced precision for viewing. Compute metrics in the metrics code, never from `data.cases`.

## A minimal view

```python
# autosim/views/my_column.py
import json


def view_mean_profile(data, out):
    """Horizontal mean of the first field over the forecast, observed and simulated."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    case = data.cases[0]
    truth = case.truth[..., 0].mean(axis=tuple(range(1, case.truth.ndim - 1)))
    pred = case.pred[:case.finite_steps, ..., 0].mean(axis=tuple(range(1, case.pred.ndim - 1)))
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(truth, label="observed")
    ax.plot(pred, "--", label=data.label)
    ax.set_xlabel("forecast step")
    ax.legend()
    fig.savefig(out / "mean_profile.png", dpi=110)
    (out / "mean_profile.json").write_text(json.dumps({"observed": truth.tolist(), "simulated": pred.tolist()}))
    return f"validation case {case.index}"
```

`examples/plankton-patches/autosim/views/plankton_patches.py` has two complete views: a phase portrait of the domain-mean prey and grazer (PNG and JSON) and an animated transect (GIF). matplotlib and pillow come with the core Python environment of `autosim setup`; MP4 output needs the media extra (`autosim setup --extras media`).

## When AutoSim runs views

1. **Before the run.** `autosim run` (and `autosim init`) checks the application code before the first iteration, metrics and views together. The view check imports each view file, checks that every `view_` function takes two arguments, and runs every view once on the first training cases with the prediction equal to the truth, into a temporary directory. A file that does not import, defines no view, or has a view that raises stops the start with the file, the view, the cause and a fix:

   ```text
   [error] the application code failed its check before the run (startup, dataset my_column)
   [error] message: my_column: .../autosim/views/my_column.py, function view_mean_profile: failed on 4 training case(s) with prediction = truth: IndexError: ...
   [error]     fix: correct the view so that it runs on any version (docs/views.md), or remove it from my_column.py
   [error] fix: correct the files and start the run again with the same command (no iteration ran)
   [error] the run stopped with exit code 1
   ```

   A passing check prints one line, for example `[check] my_column: metrics, views checked before the run, no error`. The check runs with the Python evaluator (the default `--eval subprocess`), the only one that stages the rollouts views read.

2. **After each admitted version.** The data plane runs every view on the version's staged rollout (`rollouts/<version>@<attempt>.npz`). A view that raises or runs too long prints a warning with the cause and the search continues:

   ```text
   [views] warning: V3 (my_column-v3): view mean_profile failed: KeyError: 'T' (views/manifest.json)
   ```

   One line reports each version's views and the time of the pass (it runs between iterations, so it is not part of the agent or evaluation time of an iteration):

   ```text
   [views] V3: 2 of 2 view(s), 3 file(s); views 1.4 s (views/my_column-v3/)
   ```

   A run with the stub evaluator (`--eval stub`) stages no rollout: it prints one line per view file (`[views] my_column: .../views/my_column.py is not checked and will not run: ...`) and runs no view.

3. **On a finished run.** `autosim viz views <run dir> [--simulation <version id>]` runs the views again, for every stored version or the one named, with the current view file. Use it after editing a view, or to add a view to an earlier run. It writes into `<run dir>/views/`, prints the version records as JSON, and exits 1 when a view failed.

## Outputs in the run directory

```text
views/
  manifest.json
  <dataset id>.js                    the viewer module, when the application ships one
  <version id>/<view name>/<files>
```

`views/manifest.json` (schema `autosim-views/1`):

```json
{
  "schema": "autosim-views/1",
  "datasets": {
    "my_column": {
      "source": "/path/to/autosim/views/my_column.py",
      "sha256": "…",
      "views": [{ "name": "mean_profile", "title": "Horizontal mean of the first field …" }],
      "viewer": "my_column.js"
    }
  },
  "versions": {
    "my_column-v3": {
      "datasetId": "my_column", "label": "V3",
      "rollout": "rollouts/my_column-v3@1a2b3c4d.npz",
      "updatedAt": "2026-12-04T03:30:00.000Z",
      "error": null,
      "views": [{
        "name": "mean_profile", "title": "…", "caption": "validation case 0",
        "files": [{ "path": "my_column-v3/mean_profile/mean_profile.png", "kind": "image", "bytes": 41234 }],
        "seconds": 0.8, "error": null
      }]
    }
  }
}
```

File paths are relative to `views/`. `kind` is `image`, `video`, `data` or `other`. `error` on a version means no view ran for it (no staged rollout, a file that no longer imports, a crashed process); `error` on a view is that view's cause.

## Viewer modules

An application may also ship `views/<dataset id>.js`, an ES module for the HTML viewer (`autosim viz ui`) that exports `render(host, ctx)`. AutoSim does not run it: it copies the file unchanged to `views/<dataset id>.js` and names it in the manifest (`datasets.<id>.viewer`), so the Results tab loads it as an option beside the generated views and the standard view.

`ctx` holds `run` (the exported run object), `rollout` (the stored rollout object), `ids` (selected versions, primary first), `primary`, `version(id)`, `colorFor(id)`, `params`, `sample` and `setSample(k)`, `step`, `setStep(t)`, `playing` and `setPlaying(on)` (the playback position and state shared with the standard views, so adding a version keeps the frame and play state), `startTimer(fn, ms)` and `stopTimer()`, and the helpers `lineChart`, `esc` and `fmt` (`lineChart` also takes `xControls`, HTML set on the row of the X-axis label). A module draws only from stored arrays; it never runs candidate code.

## What the coding agent writes at setup

When the user asks for a plot or an animation of the data during setup:

1. Write `autosim/views/<dataset id>.py` with one `view_<name>(data, out)` function per plot, each writing into `out`. Keep views small and independent, so one failing view leaves the others.
2. Check it before a run: `autosim run` runs every view once on training cases and refuses to start when one fails; fix the cause it names.
3. Show the user what each view will draw (title, axes, files) and confirm it before the run. After a run, `autosim viz views <run dir>` regenerates the outputs with an edited view file.
