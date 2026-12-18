---
name: autosim-find-literature
description: Find reference papers and public datasets for an AutoSim problem (physical parameter ranges, canonical models, limiting cases, conservation laws, trajectory or paired input-output datasets) with checked citations, and report how to bring them into the problem description, goal, rubric or metrics. Use when searching the literature or public data for a problem description, question or hypothesis, checking whether fitted values are physically plausible, looking for a dataset to try AutoSim on, or adding sources to an application.
---

# Find Reference Papers and Datasets for an AutoSim Problem

Search for published knowledge about the process behind an AutoSim problem and for public datasets that AutoSim can use, then report the sources to the user with the ways to bring them into the application. This skill searches and reports. It changes no file of the application and starts no AutoSim command that runs code or agents.

## Rules for every step

- **Ask, then act.** The problem description, the question and the hypothesis come from the user (section 1). When the question or the hypothesis is missing, ask for it. Do not write one yourself and present it as the user's.
- **Every source is real and named.** For each paper or dataset give the title, the authors, the year, and the DOI or URL. Never invent a citation, a DOI, a URL, an author list or a number. Each claim taken from a source names that source.
- **Mark what you could not check.** A source is verified only when you opened its page in this session (DOI landing page, publisher page, arXiv abstract page, dataset repository) and its title, authors and year match. A value is verified only when you read it in the text you opened. Mark everything else `unverified` with the reason: no web access, paywall (abstract only), search snippet only, or recalled from memory. A number recalled from memory without an opened source is no finding: list it under "Not found or unverified" with the search that would settle it. A result you compute (a unit conversion, a dimensionless number, an exact solution) is marked `derived`, with the computation and the sources of its inputs.
- **No web access, no search.** When you cannot search the web or open pages, say so at once and ask the user to paste the sources (title and link, abstract, or the section that holds the values). Work only from what the user pastes and mark those sources `provided by the user, not opened`.
- **Ask before downloading.** Reading web pages is allowed. Saving any file to disk (a dataset, an archive, a PDF, source code) needs the user's yes first: name the URL, the size, the licence and the destination folder, then wait.
- **Launch nothing.** This skill never runs `autosim run`, `autosim init`, `autosim iter`, `autosim analyze`, `autosim evaluate` or `autosim problem new`, and never edits application files. Read-only commands are allowed: `autosim skills list`, `autosim simulation best`, `autosim simulation show`, `autosim kb status`. Edits and runs belong to the `autosim-prepare-data` and `autosim-search` skills, which ask the user before each step.
- **No hidden answers.** Never propose to place a solver that generated the data, held-out validation or test values, or the known exact answer of a benchmark in a description, rubric or reference (skill `autosim-prepare-data`, section 4).
- **Plain words.** Explain AutoSim terms when you use them. The glossary is `docs/glossary.md` of the AutoSim package (the `docs/` folder beside the `skills/` folder that `autosim skills list` prints).

## 1. Collect the inputs

Three texts start the search. Ask the user for each one that is missing.

1. **Problem description:** what one trajectory or input-output example represents, the fields/variables with units, any grid or `dt` (for `rollout`), boundary conditions, and what drives the system. Accept any of these:
   - text the user pastes, for example the problem description of a run copied from the results viewer;
   - a run directory: the section `## Dataset description` of `<run dir>/attempts/<attempt id>/prompt.md` is the exact text the agent received in that attempt (the section ends at the next `## ` heading). `ls -t <run dir>/attempts/*/prompt.md | head -1` prints the newest prompt file; `summary.md` links `candidate.py` of the reported version, and `prompt.md` is in the same folder. Without a scientific goal, the selection call may rewrite the description during a run, so a later attempt can hold a different text than the first one;
   - an application directory: `<app>/descriptions/<id>.md`, the text the user wrote, shown to the agent from the start of a run;
   - a draft: the `description` of `draft.json`.
2. **Question:** the scientific question the user wants the search to answer.
3. **Hypothesis:** the answer the user expects.

When the application defines a scientific goal, the question and the hypothesis are the keys `question` and `hypothesis` (with `criteria`) of `<run dir>/problem/<dataset id>/goal.json`, of `<app>/goals/<id>.json`, or of the `goal` of `draft.json`. Show the user what you found and confirm it.

When the user has no question or hypothesis, ask for them once more and explain what they steer (which papers count as relevant). When the user declines, continue with the description alone and say in the report that the search was not focused on a question.

Read the description and list, for the search and for the report: the process, each variable with its unit and scale, the grid spacing, domain size, `dt` and boundary conditions, the forcing and the scalars. When a unit or a scale is missing, ask the user; do not assume one.

## 2. Check web access

Before the first search, check that you have a tool to search the web and a tool to open pages, and tell the user in one line which ones you use. Without them, apply the rule "No web access, no search" above and continue only with the sources the user pastes.

## 3. Search for reference papers

Plan the queries from the process, the variables, the question and the hypothesis. Look for:

- **Canonical models:** the standard governing equations or closures of the process and their usual simplifications. Start with review articles and textbooks.
- **Physical parameter ranges:** measured or accepted values of each coefficient of those models, with units and the conditions they hold for (temperature, scale, regime, material, species). Keep the unit of the source; convert to the units of the data only with a stated conversion.
- **Limiting cases:** what the dynamics reduce to when a coefficient goes to zero or grows large, and the dimensionless numbers that set the regime. Compute such numbers from the scales of the description and the values of a source (rule on `derived` results above).
- **Conservation laws and bounds:** quantities that are conserved or decay at a known rate, positivity, upper bounds, symmetries. These can become custom metrics (section 6).
- **Earlier models of the same system or data:** published models or benchmarks the user may want to compare with.

Search practice:

- Open the DOI landing page, the publisher page or the arXiv abstract page of each source. A search result snippet alone is `unverified`.
- Keep each value with the place it comes from (section, table, equation or page number when the source shows one).
- When sources disagree, report the values of each source side by side. Do not average them.
- Stop when each item above has a source or a note that none was found. Three to eight papers are usually enough; ask the user before a longer search.

## 4. Search for public datasets

Search data repositories and benchmark collections for the process (for example Zenodo, Figshare, Dryad, PANGAEA, Hugging Face datasets, UCI ML Repository, national data centres, collections of PDE simulation benchmarks). For each candidate, read its landing page and documentation and check it against AutoSim's data requirements. Read these in the `autosim-prepare-data` skill (installed beside this one), section 0 ("Check that the task fits AutoSim and pick the protocol") and section 2 ("Pack data (`.npz` or `.csv`)"), and in the documentation named below. In short:

- **Protocol (`rollout` or `predict`):** Under `rollout`, each sample is ordered in time (or another ordered axis) with a constant step `dt`, long enough for an input window plus a prediction horizon (for example 4 + 8 frames). Under `predict`, each example maps fixed-shape numeric inputs directly to fixed-shape numeric targets without a time rollout (tabular measurements, constitutive laws, transfer functions, steady-state PDE fields).
- **Array layout:** For `rollout`, numeric arrays with the trajectory axis first (`[n_traj, time]` or `[n_traj, time, *space]`, plus optional `scalars` and `staticFields`). For `predict`, either `.npz` arrays with example axis first (`inputs` and `targets`, plus optional `aux` and split/group columns) or a `.csv` table with numeric columns.
- **Split:** a natural boundary that prevents leakage between train, validation and test (whole trajectories or examples, groups or experiments, or time blocks with a gap). The `train` split is staged read-only at `./train_data/` for the search agent while `val` and `test` remain held out.
- **Size and run time:** the answer is one Python file (or one Julia file on Linux with `bubblewrap`) of at most 128 KiB of source (`docs/design.md`). One evaluation of a candidate, its `fit(train)` and evaluation on validation and training splits, must finish within `AUTOSIM_EVAL_WALL_SECONDS` and `AUTOSIM_EVAL_CPU_SECONDS` (default 3600 s each, `docs/run-options.md`). Keeping the `train` split compact also keeps `./train_data/` staging and local `eval_train.py` checks fast. For scale, the bundled examples are one field on a 4 x 16 grid (`damped-wave`), paired driving parameters (`driven-oscillator`), two fields on a 48 x 48 grid (`plankton-patches`), and a 2D turbulence dataset of The Well with a 0.72 GB download (`turbulent-radiative-layer-2d`). Note the grid or feature dimensions, the sample count, and the download size of each candidate so the user can judge; taking a subset (fewer examples/trajectories, a coarser grid) is a step of the `autosim-prepare-data` skill.
- **Licence:** the licence on the landing page must allow the user's use (for example CC0 or CC BY 4.0). A dataset without a stated licence cannot be used without the owner's permission; say so.
- **Access:** open download, registration, or a request to the owner.

Note the file format (HDF5, NetCDF, `.npz`, CSV, other) and what converting it to the array layout would take. Do not download a file to check it (rule "Ask before downloading").

## 5. Check the fitted values of a run (when the user has a run)

Compare the fitted values of the run's versions with the ranges of section 3:

- `<run dir>/summary.md`: the fitted values of the reported version (`parameters()` or `fit()` return);
- `<run dir>/analysis-content/parameters.json`: the fixed and fitted parameters of each version;
- `autosim simulation show <version id> --kb <run dir>`: one version with its metrics and code.

For each value, say whether it lies inside, at the edge of, or outside the published range, with the source and its conditions. Check the units first: a value in grid units or per time step needs the grid spacing and `dt` of the description before it can be compared. A value outside the range is a finding for the user to judge; the coefficient may absorb effects that the model leaves out.

## 6. How the findings reach AutoSim

Name only these existing ways. Each edit is the user's decision and goes through the skill named in the table, which asks before it writes.

| Finding | Where it goes | Skill or reference |
|---|---|---|
| Canonical model, scales, parameter ranges with units and source, limiting cases | the problem description: the `description` of `draft.json` before `autosim problem new`, or `descriptions/<id>.md` of an existing application | `autosim-prepare-data`, sections 3 and 5 |
| Question, hypothesis, criteria | the `goal` of `draft.json`, or `goals/<id>.json`; prompts show at most 600 characters of `question`, 1000 of `hypothesis`, and 12 `criteria` of 800 characters each | `autosim-prepare-data`, section 3; `docs/applications.md`, "Scientific goals" |
| A physical component every version must contain, or a shortcut to avoid | `rubrics/<id>.json` (`components`, `cheatSignatures`, `notes`), shown unchanged to every generation call | `autosim-prepare-data`, section 5 |
| Published reference code under a licence that allows use | `references/<id>.py` or `.jl`, or `references/manifest.json` with `source` (URL and commit) and `notes` | `docs/applications.md`, "Descriptions, rubrics, and references" |
| Conservation law, bound, positivity, a known period or rate | a custom metric in `metrics/<id>.py` and `metrics/<id>.json`, named in the goal `criteria` to steer the search | `autosim-prepare-data`, section 3 |
| A comparison of each version with a published curve | a view in `views/<id>.py` | `docs/views.md` |
| A public dataset | a new application or dataset (`draft.json`, then `autosim problem new`) after the user approved the download | `autosim-prepare-data` |

- Write each claim in the description with its source in short form (authors, year, DOI or URL), so the user and the agent can trace it. Propose only verified claims for the description, or mark a claim `unverified` in the text.
- A rubric component is a requirement for every version; propose one only for a fact the user accepts as certain.
- `objective(values)` in `metrics/<id>.py` changes only which version is reported; the goal `criteria` steer the search (`docs/applications.md`, "Selection objective").
- Without a scientific goal, selection calls may rewrite the description during a run; with a goal, the description stays as written (`docs/applications.md`, "Scientific goals").
- After edits to an existing application, the next run continues the earlier one with `--previous-kb` and a new `--kb`. It reads the edited description, goal, rubric, references and metrics, and scores the earlier versions again when the metrics or the goal changed (`docs/run-options.md`, "Continuing a run"). The launch goes through the `autosim-search` skill (launch summary and the user's yes). A new dataset or changed data needs a new run without `--previous-kb`.

## 7. Report to the user

End with a short report in the conversation. Write it to a file only when the user asks, at the path the user names. Use this outline:

```markdown
# Literature and datasets: <problem>

Inputs: description from <pasted text | file path>; question: "<...>"; hypothesis: "<...>".
Web access: <tools used | none: sources pasted by the user>.

## Sources
- [S1] <Authors> (<year>). <Title>. <Venue>. <DOI or URL>. Verified: <yes, opened <page> | unverified: <reason>>.

## Canonical models, limiting cases, conservation laws
- <claim> [S1]

## Parameter ranges
| Parameter | Range | Unit | Conditions | Source | Verified |
|---|---|---|---|---|---|

## Candidate datasets
| Dataset | Source | One trajectory | Size | Format | Licence | Fit to AutoSim |
|---|---|---|---|---|---|---|

## Suggested edits (not applied)
- `descriptions/<id>.md`: <text to add> [S1]
- `goals/<id>.json`, criteria: <...>
- `metrics/<id>.py`: <metric and direction>

## Not found or unverified
- <item, and the search that would settle it>

## Next step (choose one)
1. <apply the suggested edits (skill autosim-prepare-data), then continue the run with --previous-kb after a launch summary (skill autosim-search)>
2. <download dataset X (<size>, <licence>) into <folder> and prepare it (skill autosim-prepare-data)>
3. <search further on ...>
4. <stop here>
```

Ask the user which step to take, and wait for the answer.
