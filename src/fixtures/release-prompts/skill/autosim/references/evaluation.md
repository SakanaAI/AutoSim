# How a candidate is evaluated, gated and admitted

## Splits

When mounted, `./train_data/` exposes the `train` split read-only beside `fit(train)` in the
evaluator, and `./train_data/eval_train.py` mirrors training evaluation locally. Every iteration
scores `train` and hidden `val` splits so overfitting is visible; admission and selection use the
held-out `val` evaluation. Test and OOD splits remain held out.

## What "evaluated" requires

A candidate is evaluated only if it RAN (imported, defined `rollout`, completed inside the wall
cap), returned the CORRECT SHAPE `[n_steps, LX, LY, F_dynamic]`, and returned FINITE values.
Anything else is a non-evaluating attempt: it scores nothing at all, which is strictly worse than
a simple candidate that runs.

## The gate this run applies

Admission tier: `execution`. The tiers are ranked
`none < execution < mc1_finite < error_bounded`, and a candidate is admitted when the
tier it attains is at least the run's tier:

- `none` — everything is admitted.
- `execution` — it ran and returned the correct shape.
- `mc1_finite` — plus a finite rollout whose temporal amplitude is inside the amplitude band.
- `error_bounded` — plus physics-ok AND a validation RMSE of at most `1e5` (recorded, not required
  by any run tier).

"physics-ok" means the diagnostic stability ratio is at most `1000` and every
conservation drift is at most `1e5`.

A rejection is not a failure of the run: rejected attempts are recorded with their diagnostics and
become the dead-ends and analyses that later iterations read. What is wasted is an attempt that
never produced code.

## What selects a parent

Search scheme: `agent`. The framework picks the parent it shows you; your prompt
states whether to build on it incrementally or to branch.
