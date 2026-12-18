# autosim — how this task works

You are producing ONE simulation candidate this turn. The framework — not you — runs it, scores
it against hidden data, and decides whether it is admitted. You never set a metric.

## Rules that override everything below

1. **Every turn must end with runnable code.** Emit the candidate artifact set declared in your prompt's Output section.
   A turn that returns only prose, a plan, or analysis scores NOTHING and is a wasted iteration.
2. **These files are reference, not prerequisites.** Your prompt already contains everything you
   need to emit a scoreable candidate. Do NOT read your way through this tree before writing —
   open a chapter when you have a specific question, and emit either way.
3. **Before you emit, re-read `autosim/references/contract.md`** and check your signature, your
   return shape and your output filename against it. That is the one read worth making twice.
4. **Use `./train_data/` when mounted.** It holds the read-only training split (`load_train.py`,
   `eval_train.py`); inspect trajectories and test locally while validation and test stay held out.

## Where the detail lives

| Read this | When |
|---|---|
| `autosim/SKILL.md` | You want the task in brief and the full chapter index |
| `autosim/references/contract.md` | Writing or checking the function signature, time semantics, output files |
| `autosim/references/environment.md` | Choosing a solver library, using `./train_data/`, or an import failed |
| `autosim/references/kb.md` | Using the `autosim` CLI to reuse prior art |
| `autosim/references/evaluation.md` | How splits (`train`, `val`, `test`), gates, and admission work |
| `autosim/references/observation.md` | Using the observation workbench or writing `proposal.json` |
| `autosim/references/capabilities.md` | Choosing inline / configure / fork / author |

