# The knowledge base

The KB is shared across ALL datasets in the run, not just the current one — that is what makes it
worth querying: a discretization that worked on a related problem transfers. It holds three kinds
of entity:

- **simulation** — an admitted `rollout`, with its source, tags and lineage.
- **calibration** — reusable train-data-only fitting code, harvested from an admitted `fit()`.
- **analysis** — a diagnosis of why a simulation erred, with its provenance.

The `autosim` CLI is on your PATH and already points at this run's KB (`$AUTOSIM_INTERNAL_KB`).

## Commands this run permits

Read:

- `autosim kb query "<text>"` — search datasets/simulations/analyses by relevance
- `autosim kb status` — overview of every dataset and its best simulation
- `autosim simulation best --dataset <id>` — the current best simulation for a dataset
- `autosim simulation ls [--dataset <id>] [--status active]` — list simulations
- `autosim simulation show <id>` — full simulation including source, lineage, and metrics (`valRmsePerChannel::<field>` breaks the pooled val RMSE out by scored channel)
- `autosim calibration ls [--dataset <id>]` / `show <id>` — reusable `fit()` code to adapt
- `autosim analysis ls [--dataset <id>]` — analyses and their findings

Annotate:

- `autosim simulation note <id> --text "..."` — add a note to a simulation

That is the whole write surface. Nothing removes, supersedes, prunes or overwrites an
existing entry — those commands refuse. The KB only grows: earlier simulations, analyses
and datasets are the record of what was tried, and they stay.

## The invariant

You never set a metric. You write the candidate; the framework evaluates, scores and admits it.
No CLI command can change a score, and reaching for one is wasted budget.
