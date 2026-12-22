# The results viewer (`autosim viz ui`)

`autosim viz ui` opens a run in the AutoSim viewer, a web page served from your own machine. It
shows the program versions of the search, their results, equations and code, and the state of the
run. It works on finished runs and on runs that are still going, and it only reads the run
directory.

```sh
autosim viz ui runs/first                 # one run
autosim viz ui runs/first runs/second     # several runs: pick one in the header
autosim viz ui runs                       # every run directory inside runs/
autosim viz ui runs/first --headless      # print the address, do not open a browser
autosim viz ui runs/first --port 8790     # a chosen port
```

The command prints the address (`AutoSim viewer: http://127.0.0.1:8780/`) and opens it in your
browser. It keeps running until you press Ctrl+C. A path can be a run directory, its `kb.sqlite`
file, or a directory that holds run directories.

## What the page shows

| Area | Content |
|---|---|
| Header | The run picker (with several runs), **?** (the walkthrough), **Annotate**, and the status control. Under it the problem title and a plain summary of what the search looks for and what it found so far. |
| Left panel, **Model versions** | **Tree**: the program versions with their parents, coloured by the selected metric, with a star on the reported version and rejected attempts as hollow crosses. **Graph**: the selected metric against iteration. Above the hint strip, the compact run bar shows the agent and whether opt-in `--analysis-media video` (`Video mode: on (...)` or `off`) and `minimal metrics` were used. Click a version to inspect it; Shift+click or **+ Compare** adds it to the comparison. |
| **Results** tab | The data, predictions and errors for the selected versions (`rollout`: 2D fields, 1D profiles, series, or clips; `predict`: `predict1d` parity/residual/input-to-output scatter plots, or `predict2d` input/observed/predicted/error grids; the error of a 2D field is coloured on one scale for the rows shown, given by the colour bar, and each row states the range of its own error), the views written by the application's view functions ([Views](views.md)), the metric over the forecast (when per-step), and the metrics of the validation, training and held-out test splits. |
| **Explanation** tab | What the version models and how it changed from its parent, one card per equation term, the model parameters and a symbol glossary, from the run's analysis content ([Analysis content](analysis-content.md)). |
| **Code** tab | The math-to-code blocks (each term with its equation and its code lines), a side-by-side diff against another version (by default the parent), and the full program. **Copy path** copies the path of the program file. |
| Bottom | The run summary (including whether video mode was on or off), the global parameters across versions, and the dataset and its split with the problem description given to the agent. |

The URL keeps the run, the selected and compared versions, the tab and the metric, so a reload or
a bookmark opens the same view.

## Run state and live refresh

The status control in the header reads the run's `status.json` ([Run progress and
`status.json`](run-status.md)): running (with the iteration and the step), waiting for the next
step (a run in steps), complete, usage limit, error, or stopped. Click it for the run status
drawer: the iteration stepper (selection, modification, evaluation, write-up), the time spent in
agent calls and in evaluation, the tokens, the latest output lines, the run information (including agent, video mode, and metrics feedback mode), the
run's `summary.md` and the rejected attempts. When the run stopped on an error, the drawer shows
the message, the fix, and the step in which it failed. A status that claims the run is running but
has not changed for several refresh intervals is marked: the process may have ended without
writing its stop.

While the run goes, the page reads the status every 5 seconds and asks for new data every
15 seconds. New versions appear in the tree and the results without a reload, and the page keeps
your selection, the open tab and the scroll position. After the run ends, the page checks once a
minute, so a run continued in steps (`autosim iter`) is picked up.

## Using the viewer beside a coding agent

The page is laid out for widths from about 800 pixels, so it fits beside a terminal or in the
browser pane of a desktop app next to your coding agent.

- **Copy path** on the Code tab copies the absolute path of the program file of a version, which
  you can paste into the agent's prompt.
- **Annotate** switches to annotation mode: click any outlined part of the page (a metric, an
  equation, a code line, a tree node) and type a note. **Copy notes for agent** gives Markdown that
  names the run, the versions and the annotated parts, ready to paste into the agent.
- Notes stay in your browser's local storage, kept per run directory. They are not written to the
  run directory and are not sent anywhere. **Clear all notes** removes them.

## How the data are served

The server listens on `127.0.0.1` only, on the first free port from 8780 to 8799 (or the port given
with `--port`), and answers only requests addressed to `127.0.0.1` or `localhost`. To look at a
run on another machine, start `autosim viz ui --headless` there and forward the same port number
over SSH, for example `ssh -L 8780:127.0.0.1:8780 <host>`, then open
`http://127.0.0.1:8780/` locally.

The page reads the run through files that the server writes from the run directory (`runs.json`,
`<key>/run.json`, rollout frames, view files; the layout is in
[Viewer data](protocols/viewer-data.md)). They are written into a cache directory in the
system temporary directory (`autosim-viewer/<hash of the run directory>/`), never into the run
directory, and written again when the run changes: a new version in the knowledge base, new
analysis content, views or rollouts, or a new state in `status.json`. While the server writes them
again, the page keeps showing the previous data. The first opening of a run with many versions of
2D fields can take a few minutes. A run with several datasets has one entry per dataset in the run
picker.

The cache holds the validation targets of the run (the observed data beside each prediction). On
Linux with `bubblewrap` the coding agent of a run sees an empty temporary directory, so it cannot
read the cache; on macOS the agent can read every file of your account, the data included
([Sandbox](sandbox.md)). Delete `autosim-viewer/` in the temporary directory to remove the cache. To share the results without a server, `autosim viz export <run dir> --out <dir>` writes the
same data files with relative paths only.

The viewer needs no Python package of its own: the page is static HTML, CSS and JavaScript in
`viewer/` of the AutoSim package, and the data are written by the Python environment that
`autosim setup` creates.
