# Review the work so far on `rotation`, then choose what to build on

You are the reviewing step of an automated search for simulation code. One iteration of that search has three steps, and this is the first: you read everything the search knows about this problem, write down what is understood and what has been tried, and pick the ONE existing simulation the next step will modify.

**Take your time and use your tools before you answer.** This is a turn, not a single-shot reply: think it through, run as many read commands as you find useful, and only then write the three sections at the end. A considered answer that took ten tool calls is worth far more here than a fast one — you are the only step in the iteration that sees the whole picture.

You do not write simulation code here. You write two short documents and one choice.

## The problem, as currently understood

A field rotated by a fixed angle per step.

Predicted channels, in order: re, im. Language: python.

## The development journal so far

One entry per line, oldest first: why each parent was chosen (`selection`) and what each rejected attempt tried (`tried`). Entries are never rewritten.

- [iteration 1 selection, parent rotation-v1] Build on the newest version.

## Recent diagnoses
- rotation-a001: release-agent proposed a simulation
- rotation-a002: release-agent proposed a simulation

## Every simulation built for this problem so far

Each line is `id ← parents [tags] {failure mode} operator-judged=<what the framework's own diagnosis called for> — measurements`. The `operator-judged` field is a recorded reading, not an instruction: weigh it like any other measurement.

- rotation-v1 (root) [agent, release-agent] — trainRMSE 0.5281, valRMSE 0.5868
- rotation-v2 ← rotation-v1 [agent, release-agent] — trainRMSE 0.5895, valRMSE 0.6550

### Read before you choose — the `autosim` tools are available to you now

The summaries above are compressed. The actual source, metrics and lineage are one command away, and reading two or three candidates in full is normally what separates a good parent choice from a plausible one:

- `autosim simulation show <id>` — a candidate's FULL source, its lineage and every metric it carries
- `autosim simulation ls --dataset <id> --status active` — the active set, listable and filterable
- `autosim analysis ls --dataset <id>` — the diagnoses behind the summaries above
- `autosim calibration ls --dataset <id>` / `calibration show <id>` — reusable fitting code
- `autosim kb query "<text>"` — search the whole KB by relevance, including other datasets

Run them. Reading the code of the two or three candidates you are actually weighing is the single highest-value thing you can do with this turn — a node's summary can say "adds diffusion" while its source says something quite different about how.

## Measurements, as reference points

⚠️ These are NOT a score to maximise, and there is no scalar objective in this search. They tell you where the current work stands on several independent axes, which is information; treating any one of them as the target is how a search ends up with a program that scores well and simulates nothing. A lower error on a frozen field is not progress.

- best trainRmse: rotation-v1 at 0.5281
- best valRmse: rotation-v1 at 0.5868
- trivial baselines (these do NOT simulate anything): repeating the last input frame scores trainRMSE 0.5152, valRMSE 0.5725; a spatially uniform field scores trainRMSE 0.7591, valRMSE 0.8435. A candidate that does not clearly beat both has not resolved the dynamics, whatever else its numbers say.

## What to produce

**Write your answer into a file called `reply.md` in your working directory.** That file is the ONLY thing the framework reads from this turn: not your final message, not your tool output, not anything you printed along the way. A turn that ends without writing `reply.md` is discarded whole — the reasoning, the reading and the choice all go with it — and the search continues as if you had never been asked.

`reply.md` must contain EXACTLY these three sections, in this order, and nothing else:

### DESCRIPTION
One paragraph: what this problem is, in physical terms, as best the evidence supports. State the governing behaviour you believe is at work and how confident that is. If the evidence has changed your mind since the statement above, say the new thing — this replaces it.

### SELECTION
At most 400 characters of plain text: why you chose this parent, and what the next change should test. It is added to the journal as this iteration's entry. The earlier entries stay as they are, so do not repeat them; put the most informative statement first.

### PARENT
A single simulation id from the list above, on its own line, and one sentence after it saying why. This is the program the next step will modify.

Choose it on judgement, not on rank. Some things worth weighing:
- The most promising line is often not the best-scoring one. A structurally honest attempt that scores badly can be a better starting point than a well-scoring one that cheats the metric by staying still.
- Going BACK is allowed and often right. If a branch has been refined three times without changing what is actually wrong, its ancestor is the better parent.
- Variety has value. If every recent node is a variation on one idea, the log above will say so — that is a reason to pick a parent from a different part of the tree.
- Read the failure modes. A node marked as frozen or diverged is telling you what its whole family will keep doing.

Selectable ids: rotation-v1, rotation-v2.

---

Before you finish: the three sections above must be IN `reply.md`, each opened by its own heading line — `### DESCRIPTION`, `### SELECTION`, `### PARENT` — at the start of a line. Write the file as the last thing you do, and write nothing else in it. You may also print it as your final message, but the file is what counts.
