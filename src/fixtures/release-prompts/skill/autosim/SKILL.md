---
name: autosim
description: The in-run contract, environment inventory and tool semantics for producing one
  scored simulation candidate in an autosim discovery run.
---

# autosim

## The task in brief

Write a Python `rollout(initial_window, scalars, dt, n_steps)` that
integrates the dynamics forward and returns the predicted trajectory. The framework evaluates it
against hidden ground truth, applies a validity gate, and stores what it admits in a shared
knowledge base carried across datasets. Your prompt holds the per-iteration material — the
dataset description, the parent candidate, prior findings, and the exact output instruction.
This tree holds the parts that do not change during the run.

**Emit first.** Everything here is reference. A candidate written straight from the prompt is a
valid, scoreable turn; a turn spent reading is not.

## Chapters

- `references/contract.md` — the exact signature, time semantics, the fit hook, output files, the wall cap.
- `references/environment.md` — which libraries actually load HERE, positively and negatively.
- `references/kb.md` — what the KB entities mean and which `autosim` commands this run permits.
- `references/evaluation.md` — splits, what "evaluated" requires, the admission gate, what a rejection means.
- `references/observation.md` — the observation workbench tools and the `proposal.json` contract.
- `references/capabilities.md` — the inline / configure / fork / author operations and their layout.

