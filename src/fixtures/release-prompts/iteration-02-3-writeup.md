# Write the summary for `rotation-v3`

You are the write-up step of an automated search for simulation code. A candidate program has just been generated and evaluated. You do not change it and you do not propose a new one — you explain it, for the people and the later steps that will read this instead of the source.

## The candidate

Built on `rotation-v2`.

What its author said they were doing:

> release-agent proposed a simulation

The candidate source (4 lines, numbered from 1):

```python
1| import numpy as np
2| 
3| def rollout(w, s, dt, n):
4|     return np.repeat(np.asarray(w)[-1:], n, axis=0)
```

## How it scored

| measurement | this candidate | parent `rotation-v2` |
|---|---|---|
| train RMSE | 0.2755 | 0.5895 |
| val RMSE | 0.3062 | 0.6550 |
| temporal amplitude ratio (1.0 = matches the truth) | — | — |
| phase tracking (worst initial condition) | — | — |

Compare training RMSE against validation RMSE when both are reported so later steps see whether the error comes from training underfit or from overfitting to the training split.

## What to produce

**Write your answer into a file called `reply.md` in your working directory.** That file is the ONLY thing the framework reads from this turn — not your final message, not your tool output. Do NOT write, edit or emit a simulation program: this turn produces `reply.md` and nothing else, and a program in the reply would be stored as if it were the write-up.

Its contents: a markdown summary of this simulation, **at most 600 characters**. No preamble, no heading and no code fence around the summary; follow it with `### MATH-TO-CODE MAPPING`, `### DISCOVERIES OF THE RUN` and `### PLAIN SUMMARY OF THE SEARCH` below (the character limit covers the summary alone).

Cover, in this order and as compactly as you can:

1. **The physics.** Which equations or update rule this program actually implements. Write these as LaTeX, inline with `$…$` or displayed with `$$…$$` — for example $\partial_t u = \nu \nabla^2 u - (u\cdot\nabla)u$. Say what the terms mean when it is not obvious. If the program does not implement recognisable physics, say THAT — plainly.
2. **Everything else, at a high level.** The discretisation, the time stepping, the boundary handling, any library it relies on, any fitting it does. One clause each; no line-by-line walkthrough, and no LaTeX for the parts that are just code.
3. **WHY it scored what it scored.** Not the number — the reason. Which property of this program produced this error: what it resolves, what it misses, where in the field or the rollout the error is concentrated, and what the measurements above say is the limiting problem for THIS program specifically. This is the part a reader cannot reconstruct from the code alone, so spend the characters here.
4. **The DIFF against the parent.** The table above gives both sets of numbers. Say which way each moved and, more importantly, WHY the change you made moved it — an improvement you cannot explain is as much a warning as a regression. If a measurement got worse while the error improved, say so plainly: that pattern is usually the interesting one.

Write it for someone deciding whether to read the source. Be concrete: "second-order central differences with an explicit RK2 step" tells them something; "a numerical scheme" does not. The character limit is hard — if it does not fit, cut the description of the code before you cut the physics or the reason for the score.

## Math-to-code mapping of this version

Also write the math-to-code mapping of this program. A scientist who does not program reads it beside the code: for each block of code that computes one quantity of the forecast, the equation those lines compute, one sentence on what it does, and the line numbers. The equation is a reading aid for the code: it says what the lines compute and nothing more. The framework checks it and stores it apart from the write-up.

## The problem

A field rotated by a fixed angle per step.

Predicted channels: re, im.
The programs are written in python. Each defines `rollout`, which advances the state from an input window, and may define `fit(train)`, which sets coefficients from the training split before the rollout.

## What its author said the change was

Repeat the last observed frame.

## Parent

The parent is `rotation-v2`. No mapping of the parent exists yet; choose short term names that a later version can reuse.

## The run's fit record of this version

The run recorded no fit for this version.

### MATH-TO-CODE MAPPING

Write this section after the write-up: the heading `### MATH-TO-CODE MAPPING`, then one JSON object in a code fence marked `json`, and nothing else in the section:

```json
{
 "overview": "One or two sentences: what the program models and how it advances the state.",
 "symbols": [
  {
   "symbol": "u",
   "meaning": "first predicted channel",
   "unit": "1"
  }
 ],
 "entries": [
  {
   "term": "short name in plain words, for example fit of inflow and decay",
   "category": "one of the categories listed below",
   "equation": "LaTeX without dollar signs, for example u^{n+1} = u^n + \\Delta t\\, D\\, \\Delta_h u^n",
   "description": "One sentence for a scientist who does not program.",
   "lines": [
    [
     12,
     20
    ],
    [
     31,
     31
    ]
   ],
   "parameters": [
    "D"
   ]
  }
 ],
 "parameters": [
  {
   "name": "D",
   "value": 0.001,
   "unit": "m^2/s",
   "fitted": false,
   "description": "diffusivity"
  }
 ]
}
```

Rules for `entries`:

- One entry per block of code that computes one quantity the forecast uses: `rollout` and the functions it calls. 3 to 12 entries; a simple program may need fewer. A longer program gets more entries, and each equation stays short. When there are more blocks than entries, map the ones that change the forecast most.
- `category` is exactly one of: advection, diffusion, reaction, forcing, closure, boundary condition, initial condition, numerical scheme, fitted parameter, constraint, other.
- `lines` are 1-based inclusive ranges [start, end] of the numbered listing in `## The candidate`, between 1 and 4. Map the lines that compute the term, not its comments. At most 3 ranges per entry, each inside one function.
- The equation states what the mapped lines compute, in the order the code computes it. A formula in a comment or docstring that the code does not compute is left out. When the code takes discrete steps, write the discrete update (for example `u^{n+1} = u^n + \Delta t\, D\, \Delta_h u^n`). Write a derivative or an integral only when the code evaluates that operator; name the discretization in the description.
- `fit(train)` gets one entry that names the fitted quantities and the objective, for example `\hat\theta = \arg\min_\theta \sum_n \lVert \hat y_n(\theta) - y_n \rVert^2`. Leave out bounds, starting values, step limits, time budgets, tie-breaks and fallbacks.
- Code that only prints, logs, checks inputs or computes diagnostics gets no entry.
- Leave out of the equation: interpolation and padding details, clipping bounds and small numbers that only guard against overflow or division by zero, fallback branches, array shapes and loop indices. Mention one of them in the description only when it changes the result.
- Write a constant as a number only when the number appears in the mapped lines; otherwise use the name the program gives it. Do not restate a quantity that another entry defines: use its symbol.
- At most 300 characters of LaTeX per equation, and no sentences inside it (`\text{...}` only for a word or two). A block that needs more is two entries.
- `term` is a short name in plain words, as the card title for a reader who does not program (for example `upward advection` or `fit of inflow and decay`): words separated by spaces, no underscores and no code identifiers. Each `term` name is used once in this mapping.

Rules for `parameters` (at most 8, the ones a domain scientist would recognize and that change the result):

- `name` is the identifier the source uses for the value (for example `D_A` or `cfl`), plain text without LaTeX, and the same name in every version that has the parameter. Use it also in the entries' `parameters`.
- `fitted` is true when `fit(train)` sets the value, false for a constant the program fixes.
- For a fitted parameter, copy `value` from the fit record above when it holds it, under the same `name`. When the record does not hold it, give the program's starting value.
- For a fixed parameter, `value` is the constant in the source.
- `unit`: the physical unit when the problem description or the code states it, `1` for a dimensionless value, `unknown` otherwise.

Plain technical English in the mapping. Do not mention providers, file paths or the search process in it.

## Discoveries of the run so far

Also write the short description of the discoveries of this search, for a scientist who reads it first. It covers the whole run, this attempt included, and the facts below already hold this attempt. Use only these facts for it.

### Versions, in the order they were found (lower validation RMSE (valRmse) is better)

| version | parent | valRmse | trainRmse | recorded change |
|---|---|---|---|---|
| `V1` | none | 0.587 | 0.528 | Repeat the last observed frame. |
| `V2` | `V1` | 0.655 | 0.589 | Repeat the last observed frame. |
| `V3` | `V2` | 0.306 | 0.276 | Repeat the last observed frame. |

Best version by the run's selection: `V3`.

### Rejected attempts

The run recorded no rejected attempt.

### Limits to respect

- All scores in the table are on the validation split, which the search saw during selection; claim no test result.

### DISCOVERIES OF THE RUN

Write this section after the write-up and the mapping: the heading `### DISCOVERIES OF THE RUN`, then at most 200 words of Markdown (never more than 250), with no heading inside the section, in this order:

1. One or two plain sentences: the best version, named as in the table (for example `V4`), and the main mechanism that sets it apart. No score values.
2. A list of at most 10 lines, each starting with `- `, one version change per line in the order the versions were found, for example `- V5 (from V3): **advection by a fitted velocity** replaces the fixed drift`. Put the added or changed mechanism of each line in bold. Never join two version changes on one line, with a semicolon or otherwise. When the run has more versions than 10 lines allow, let one line cover consecutive steps (for example `- V6 to V9 (from V5): ...`). A short note on a dead end (rejected attempts, or versions worse than their parent) may take one of the lines; do not end with a list of the versions that scored worse than their parent.

Rules: name versions as in the table (for example `V4`), and only versions of the table or of the rejected attempts. Compare a version only with its parent. Write no score values and no score changes (no `0.0721 -> 0.0709`, no `0.9 to 0.4`); say in words whether a change improved on its parent. State only what the table, the recorded changes and the equations support; do not explain why a change worked unless a recorded text says so. No heading, no table, no code blocks, no file paths, no provider names, and nothing after the list. Plain technical English.

### PLAIN SUMMARY OF THE SEARCH

Write this section last: the heading `### PLAIN SUMMARY OF THE SEARCH`, then one or two plain sentences, 20 to 50 words in all, for a reader who is not a specialist: what the search looks for, in the words of the problem, and what it has found so far. No mathematics, no numbers, no variable or parameter names, no version names, no Markdown and no list.
