# Exploration measures

At the end of every run, AutoSim computes post-hoc statistics on how the search explored: lineage tree shape, code changes between parent and child, metric movement along edges, repeated outcomes, and `fit()` usage. Results are written to `metrics.json` under `explorationMeasures` (schema `autosim-explore-stats/1`, per dataset) and summarized in `summary.md` (`src/explore/runEnd.ts`).

## Inputs and missing values

Computed read-only from the finished bundle: `kb.sqlite` (admitted versions and `lineage`), `trace.jsonl` (all attempts, parents, and fit flags), `attempts/<id>/candidate.{py,jl}` (rejected sources), and `exploration_marks`.

A measure that cannot be computed from available inputs is reported as `null` (never `0`), with an explanation in `nullReasons`. The primary objective key is `objectiveScore` (else `valRmse`) when present on at least half of admitted versions. Repeated-outcome tolerance is `1e-6`.

## Definitions (per dataset)

An **attempt** is any candidate (admitted or rejected); a **version** is an admitted attempt.

### Lineage shape (`lineage`)

| Field | Definition |
|---|---|
| `roots` | Versions with no parent |
| `maxDepth` | Maximum number of parent edges from any root |
| `branchPoints` | Versions with 2 or more child versions |
| `leaves` | Versions with no child versions |
| `maxChildren`, `topChildCounts` | Largest child counts of any single version |
| `attemptsWithParent` | Attempts after the first that name a parent when an earlier version exists |
| `distinctParents` | Distinct parents referenced across `attemptsWithParent` |
| `parentIsNewest` | Fraction of `attemptsWithParent` whose parent is the most recent version |
| `parentIsLeader` | Fraction whose parent has the lowest objective so far (ties broken by ID) |
| `parentIsRoot` | Fraction whose parent is a root |

### Change kinds (`changeKinds`)

`classifyChange` (`src/explore/changeKind.ts`) tokenizes child and parent source, strips comments/docstrings/whitespace, folds literal arithmetic (for example `0.3 * 1.1`), inlines single-assigned top-level numeric constants, and masks numeric and string literals:

- `identical`: identical after normalization, including literal values (`1.0 == 1e0`).
- `parameter_only`: identical after literal masking, with at least one changed literal value.
- `fit_only`: structural change confined to `fit()` and parameter plumbing, leaving the prediction path equal.
- `structural`: any other code change (reordering top-level definitions alone is not structural).

**Code regions and plumbing normalization:**
- Top-level definitions are split into the **prediction path** (`rollout` and everything it reaches by name, plus module load statements), the **fit region** (definitions reached only by `fit`), and **other**.
- Parameter-plumbing normalization ignores keyed literal containers (`P = {"k": 0.3}`, `Dict("k" => 0.3)`), treats container lookups (`P["k"]`, `P.k`, `G[]`) as literals, and alpha-renames bound local names by order of first use.
- `changedTokensByRegion` reports changed masked tokens per region; `plumbingOnly` is true when all three regions match. Limits: dynamic lookup via `getattr`/strings is not followed, sequence containers (lists/tuples) compare by length, and renamed dictionary keys count as changes.

**Aggregates:**
- `admitted` covers admitted child versions; `all` covers every attempt with a parent.
- For structural changes: `structuralMedianTokens`, `structuralMedianLines`, `structuralMedianRelativeSize` (changed tokens / parent tokens), `smallStructural` (<= 1% of parent tokens), `fitOnly`, `plumbingOnly`, and `predictionTokens` bucketed by changed prediction tokens (`0`, `1..10`, `11..50`, `>50`, or `regionUnknown`).
- `missingSource` counts attempts missing child or parent source. `byVersion` maps each version ID to its change kind; `recordedDisagreements` counts any mismatch between recomputed (`computed`) and loop-recorded (`recorded`) kinds.

### Metric movement (`metricMovement`)

Computed over parent-to-child version edges (`edges`) as relative change `(child - parent) / |parent|` (skipping `parent == 0`):

- `withinBand`: fraction with `|change| <= 0.01`; `down`: `< -0.01`; `up`: `> 0.01`.
- `primary`: tracks the objective key, `valRmse` (`improves = down`), and any scientific goal metrics (with `improves` following `goalDirection`; omitted when direction is `none`).
- `other`: all other metrics recorded on at least half of versions (band fractions only).

### Repeated outcomes (`repeats`)

`byMetricVector` counts an attempt as a repeat if an earlier attempt has the exact same set of `val*` metric keys and every value agrees within relative tolerance `1e-6`. `distinct` is the count of unique outcomes.

### Fit usage (`fit`)

- `defines`: attempts defining `fit()` (from `eval.fitDefined`, else source match).
- `executed`: attempts whose `fit()` ran, split into `effective` (mutated state read by `rollout`, via `eval.fitMutatedState` or differing pre/post state digests counted in `fromDigest`), `inert` (no state change), and `unknown`.
- `n`: attempts with a known fit status. `effects`: counts by loop-recorded class (`none`, `not_run`, `inert`, `state_changed`, `unknown`).
