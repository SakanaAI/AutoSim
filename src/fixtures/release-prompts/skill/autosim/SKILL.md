---
name: autosim
description: The in-run contract, environment inventory and tool semantics for producing one
  scored simulation candidate in an autosim discovery run.
---

# autosim

## The task in brief

Write a Python `rollout(initial_window, scalars, dt, n_steps)` that
predicts the trajectory from the initial window. When `./train_data/` is mounted, inspect
training samples and test locally with `./train_data/eval_train.py`. The framework scores every
candidate against train and hidden val splits, applies a validity gate, and stores admitted
versions in a shared KB. Your prompt holds per-iteration context; this tree holds fixed contracts.

**Emit first.** Everything here is reference. A candidate written straight from the prompt is a
valid, scoreable turn; a turn spent reading is not.

## Chapters

- `references/contract.md` — the exact signature, time semantics, the fit hook, output files, the wall cap.
- `references/environment.md` — which libraries actually load HERE, positively and negatively.
- `references/kb.md` — what the KB entities mean and which `autosim` commands this run permits.
- `references/evaluation.md` — splits, what "evaluated" requires, the admission gate, what a rejection means.
- `references/observation.md` — the observation workbench tools and the `proposal.json` contract.
- `references/capabilities.md` — the inline / configure / fork / author operations and their layout.

