# Viewer

The results page of AutoSim, served by `autosim viz ui` (`src/viz/server.ts`). It is static HTML,
CSS and JavaScript modules: no build step, no framework, no package of its own. The user guide is
[docs/viewer.md](../docs/viewer.md).

## Files

| Path | Content |
|---|---|
| `index.html` | the page skeleton: header, left panel, right tabs, bottom sections, status drawer, notes dialog |
| `styles.css` | fonts, colour tokens and the layout of every part of the page |
| `js/app.js` | entry point: loads `data/runs.json` and a run, wires the tabs, the left panel, the URL hash and the live refresh |
| `js/state.js` | the shared state (open run, primary and compared versions, active metric, latest status) and the `on`/`emit` events |
| `js/status.js` | the status control in the header and the status drawer, from the run's `status.json` |
| `js/tree.js` | left panel: the version tree, the metric-over-iterations graph and the hover strip |
| `js/results.js` | Results tab: the rollout view of the selected versions (including optional application viewer modules, [docs/views.md](../docs/views.md#viewer-modules)), the metric over the forecast, the metrics table |
| `js/explain.js` | Explanation and Code tabs: model description, equation cards, parameters, math-to-code blocks, diff, full code |
| `js/diff.js` | the line diff of the Code tab (Myers' algorithm, computed in the browser) |
| `js/bottom.js` | Run summary, Global parameters, Dataset & split |
| `js/annotate.js` | annotation mode and the Markdown notes for a coding agent |
| `js/onboard.js` | the first-visit walkthrough |
| `js/util.js` | DOM helpers, number formats, Markdown with math, colour scales, code tokens |
| `vendor/katex/` | KaTeX 0.16.47 (MIT, `LICENSE`) for the equations |
| `fonts/` | Playfair Display, Lexend and JetBrains Mono (SIL Open Font License, `OFL-*.txt`) |

The modules talk through events of `js/state.js`: `run` (a run was loaded; `{refresh: true}` when
the live refresh replaced its data), `status` (a new `status.json`), `selection`, `metric`, `tab`,
`right-tab`, `left-panel`, `open-status`, `tree-used` and `ready`. A module renders its part from
`state` when an event it listens to arrives.

## Data it loads

All requests are relative to the page, so the page works under any path prefix.

| Request | Content |
|---|---|
| `data/runs.json` | the entries of the run picker: `key` and `label`; the server adds the absolute `runDir` and `dataDir` |
| `data/<key>/run.json` | one dataset of one run: versions, lineage, metrics, texts, code, mappings, the rollout view ([viewer data](../docs/protocols/viewer-data.md)) |
| `data/<key>/rollout/<version id>.json` | the predicted and error frames of a 2D field, loaded when a version is shown; the error frames have their own scale per sample and field, and the rows of the Results tab share the largest scale shown |
| `data/<key>/code/`, `views/`, `media/` | programs, application views and clips named in `run.json` |
| `data/<key>/status.json` | the run's live `status.json` ([run status](../docs/run-status.md)), or `null` |

`autosim viz export <run dir...> --out <dir>` writes the same `data/` files without the absolute
directories. While a run is going (status `running` or `waiting`), `js/app.js` reads `status.json`
every 5 seconds and asks for `run.json` every 15 seconds with `If-None-Match`; the server answers
304 while the data are unchanged, and `X-Viewer-Export: pending` while it writes them again. After
the run ends it checks once a minute. A refresh keeps the selection, the tab and the scroll
position.

The URL hash holds the run (`run`), the primary and compared versions (`v`, `c`), the tab (`tab`)
and the active metric (`m`). Local storage holds the notes of each run
(`autosim-viewer-notes:<run directory>`) and the walkthrough state (`autosim-viewer-walkthrough`;
`{"off": true}` keeps it from starting by itself, which browser checks set).

## Run it locally

```sh
npm run build
node dist/cli/main.js viz ui <run dir> --headless    # prints http://127.0.0.1:<port>/
```

The server reads `viewer/` of the package on every request, so an edit of a file here shows after
a reload of the page. Opening `index.html` from the file system does not work: the page loads its
data with `fetch`.

## Conventions

- Plain ES modules and CSS; no dependency beyond the vendored KaTeX and fonts.
- Laid out for widths from about 800 pixels, so the page fits beside a coding agent.
- Escape every text from the run with `esc()` before it goes into HTML: run data come from agent
  output.
- Versions are named `V1`, `V2`, ... (`short`); `id` is the internal simulation id.
- The page compares versions through their results and the code diff; it writes no text comparing
  versions with each other.
- Check a change in a browser at widths 1000 and 1600 with the console open, on a finished run, a
  running run and a run that stopped on an error.
