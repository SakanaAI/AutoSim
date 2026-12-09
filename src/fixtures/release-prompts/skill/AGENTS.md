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
4. Do not inspect dataset files, and do not loop run/test/tweak in a shell. Emit.

## Where the detail lives

| Read this | When |
|---|---|
| `autosim/SKILL.md` | You want the task in brief and the full chapter index |
| `autosim/references/contract.md` | Writing or checking the function signature, time semantics, output files |
| `autosim/references/environment.md` | Choosing a solver library, or a `using`/`import` failed |
| `autosim/references/kb.md` | Using the `autosim` CLI to reuse prior art |
| `autosim/references/evaluation.md` | Asking what "good" means: what runs, what is admitted |
| `autosim/references/observation.md` | Using the observation workbench or writing `proposal.json` |
| `autosim/references/capabilities.md` | Choosing inline / configure / fork / author |

