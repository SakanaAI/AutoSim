# Write the summary for `rotation-s003`

You are the write-up step of an automated search for simulation code. A candidate program has just been generated and evaluated. You do not change it and you do not propose a new one — you explain it, for the people and the later steps that will read this instead of the source.

## The candidate

Built on `rotation-s002`.

What its author said they were doing:

> release-agent proposed a simulation

```python
import numpy as np

def rollout(w, s, dt, n):
    return np.repeat(np.asarray(w)[-1:], n, axis=0)
```

## How it scored

| measurement | this candidate | parent `rotation-s002` |
|---|---|---|
| val RMSE | 0.07425 | 0.7534 |
| temporal amplitude ratio (1.0 = matches the truth) | — | — |
| phase tracking (worst initial condition) | — | — |

## What to produce

**Write your answer into a file called `reply.md` in your working directory.** That file is the ONLY thing the framework reads from this turn — not your final message, not your tool output. Do NOT write, edit or emit a simulation program: this turn produces `reply.md` and nothing else, and a program in the reply would be stored as if it were the write-up.

Its contents: a markdown summary of this simulation, **at most 600 characters**. The summary and nothing else — no preamble, no heading, no code fence around the whole thing.

Cover, in this order and as compactly as you can:

1. **The physics.** Which equations or update rule this program actually implements. Write these as LaTeX, inline with `$…$` or displayed with `$$…$$` — for example $\partial_t u = \nu \nabla^2 u - (u\cdot\nabla)u$. Say what the terms mean when it is not obvious. If the program does not implement recognisable physics, say THAT — plainly.
2. **Everything else, at a high level.** The discretisation, the time stepping, the boundary handling, any library it relies on, any fitting it does. One clause each; no line-by-line walkthrough, and no LaTeX for the parts that are just code.
3. **WHY it scored what it scored.** Not the number — the reason. Which property of this program produced this error: what it resolves, what it misses, where in the field or the rollout the error is concentrated, and what the measurements above say is the limiting problem for THIS program specifically. This is the part a reader cannot reconstruct from the code alone, so spend the characters here.
4. **The DIFF against the parent.** The table above gives both sets of numbers. Say which way each moved and, more importantly, WHY the change you made moved it — an improvement you cannot explain is as much a warning as a regression. If a measurement got worse while the error improved, say so plainly: that pattern is usually the interesting one.

Write it for someone deciding whether to read the source. Be concrete: "second-order central differences with an explicit RK2 step" tells them something; "a numerical scheme" does not. The character limit is hard — if it does not fit, cut the description of the code before you cut the physics or the reason for the score.
