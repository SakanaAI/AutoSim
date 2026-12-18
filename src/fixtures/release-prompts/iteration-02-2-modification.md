# Task: build a simulation for the dataset "rotation"

## STEP 1 — inspect the train-only visual dataset observation (REQUIRED)
Open `dataset_observation.png` with your image-viewing tool (for example `view_image` or an image-capable Read tool) NOW, before writing code. It shows informative measured fields at several permitted training frames plus a last-minus-first difference panel. Each row uses its own robust color scale, so compare spatial pattern and motion within a row, not colors across rows. State one concrete visual observation about spatial structure or evolution, then make the simulator account for it. Do not infer amplitude relationships from unmatched row color scales.

## Dataset description
A field rotated by a fixed angle per step.

## Reference implementation(s) — ADAPT into the `rollout` below
Existing source for this problem (often a data GENERATOR, not a forward rollout).
Adapt it into the rollout contract; do NOT assume it runs as-is.

ADAPTING means carrying its PHYSICS across, not its file structure:
- take its **scheme** — which operators it applies, in what order, with what splitting;
- take its **boundary** handling and its treatment of any immersed body or obstacle;
- take its stability constraints (timestep restriction, projection / divergence cleanup).
Reimplementing the reference's equations from memory, or writing a generic solver that
ignores it, discards the one thing this run gives you that a cold run does not have.
If you depart from the reference, say so in your `fit` findings and say why.
### reference 1
exact rotation reference
```python
import numpy as np
def rollout(data, scalars, dt, n_steps):
    re = data[-1, :, :, 0]; im = data[-1, :, :, 1]
    th = scalars[0] * dt; c = np.cos(th); s = np.sin(th)
    out = []
    for _ in range(int(n_steps)):
        nxt = np.stack([c*re + s*im, -s*re + c*im], axis=-1)
        out.append(nxt); re = nxt[..., 0]; im = nxt[..., 1]
    return np.stack(out, axis=0)

```

## Reference files in your working directory (optional reading)
`AGENTS.md` (already in your context) plus `autosim/SKILL.md` and `autosim/references/` hold the run-stable detail: `contract.md` (full signature, time semantics, the `fit` hook, the wall cap), `environment.md` (which libraries and packages actually load HERE, positively and negatively), `kb.md` (the exact `autosim` commands this run permits), `evaluation.md` (splits, what counts as evaluated, the admission gate), `observation.md` (the workbench tools and the `proposal.json` field contract), `capabilities.md` (the inline/configure/fork/author operations). Open one when you have a specific question — they are REFERENCE, NOT PREREQUISITES, and you can emit a complete candidate from this prompt alone. Before you emit, re-read `autosim/references/contract.md` and check your signature and return shape against it.

## rollout contract
Write a Python function with this exact signature:

    def rollout(initial_window, scalars, dt, n_steps):
        # initial_window: [T, LX, LY, F]  (T observed frames; the last is the most recent)
        # scalars:        [S]     per-trajectory constants
        # dt:             float   the stored-frame time interval
        # n_steps:        int     how many future frames to produce
        # returns:        [n_steps, LX, LY, F_dynamic]  the predicted trajectory

You OWN the time loop: wrap a real solver or write the scheme, and emit the state at t0 + k·dt for k = 1..n_steps. `dt` is the spacing between OUTPUT frames in the dataset's own time units, NOT your solver's internal step — SUBDIVIDE it internally to satisfy CFL and emit only at the `dt` cadence. Full time semantics: `autosim/references/contract.md`.

You MAY also define an optional, data-driven calibration hook, `def fit(train)`.

WHY IT IS WORTH YOUR TOKENS. `fit` receives the TRAIN split *with* ground-truth targets — fitting on
it is the point, and it is the ONLY place you are handed labelled data. A scheme with the right form
and wrong constants scores worse than persistence, and you cannot read those constants off the input
window alone, because the window has no targets. Two further returns: the string `fit` returns is
carried forward as dataset knowledge to the NEXT iteration (so a measurement you make survives even
if this candidate is rejected), and an admitted `fit` is harvested as a reusable calibration another
candidate can adapt. The val / test / ood splits stay hidden and are how you are scored, so a
simulation that merely memorises train will not generalise.

THE RULE, in one sentence: Fit constants and coefficients from `train`; do not fit the update rule to the metric.

The train-split `fit(train)` hook is one place to fit. Calibrating coefficients inside `rollout` from the observed input window is ALWAYS legal: it is part of the rollout contract. "No `fit` hook" therefore never means "nothing was fitted".

`train` is a list of {"data_in":[T,LX,LY,F], "data_out":[R,LX,LY,F], "scalars":[S], "dt":float}
records WITH targets. `fit` is called ONCE, before `rollout`; store what you learn in module-level
state and read it from `rollout`. PROBE the data here: measure spectra, dominant balances, which
operators explain dt-derivatives, conservation. RETURN a short string of findings (e.g.
"advection-dominated; C_xx slaved to grad(u); energy conserved").

A COMPLETE, RUNNABLE ONE in Python — copy the shape, not the physics:

    _C = {"nu": 0.0}

    def fit(train):   # rollout already encodes u_t = nu*lap(u); fit supplies nu
        import numpy as np
        num = den = 0.0
        for s in train:
            u = np.asarray(s["data_in"])[-1, ..., 0]
            d = (np.asarray(s["data_out"])[0, ..., 0] - u) / float(s["dt"])
            L = np.roll(u,1,0)+np.roll(u,-1,0)+np.roll(u,1,1)+np.roll(u,-1,1)-4*u
            num += float((L*d).sum()); den += float((L*L).sum())
        _C["nu"] = num/den if den > 0 else 0.0
        return f"nu={_C['nu']:.4g} from lstsq of du/dt on lap(u)"

You do NOT need to look anything up first — that example is self-contained, and on a dataset nobody
has fitted yet there is no stored calibration to consult.

## Solver choice
FIRST WRAP a real solver in your rollout — do NOT hand-roll an explicit step unless nothing else fits (it stalls at persistence on stiff/turbulent dynamics). Identify the physics family, configure the matching solver (BCs + grid from the input window), and return the trajectory. Which solver libraries actually load in THIS environment — and which explicitly do not — is in `autosim/references/environment.md`.


Verified importable in THIS env: numpy, scipy. Prefer these; treat any library NOT in this list as absent (it will fail to import).

The ranked fitting tools available here are in `autosim/references/environment.md`.

## Knowledge base tools (read + curate the WHOLE KB)
The `autosim` CLI is on your PATH against this run's shared KB (`$AUTOSIM_INTERNAL_KB`), which spans **all** datasets — use it to reuse prior art from related problems. The exact command set this run permits is in `autosim/references/kb.md`. NOTE: you do **not** set metrics — write your candidate and the framework evaluates and admits it.

## Observation workbench (inspect evidence before writing code)
Use the trusted `autosim observe` tools for the current dataset before choosing a model. They inspect permitted training data and return compact JSON; they do not expose raw val/test/OOD trajectories.
The framework already ran `autosim observe profile` once for this dataset. Automatic observation id(s): rotation-o-<id>. Its result is below:
```json
{"protocol":"autosim.observation/v1","status":"complete","datasetId":"rotation","toolName":"profile","toolVersion":"observation-profile/4","scope":"train","parameters":{"maxSamples":4,"maxFrames":32},"measurements":{"dimensions":{"layout":["time","space_0","space_1","field"],"spatialShape":[8,6],"spatialRank":2,"fieldCount":2,"inputFrames":[4],"outputFrames":[3]},"fields":[{"index":0,"name":"re","role":{"kind":"scalar_field","group":"re","component":null,"rank":0},"range":{"min":-3.309606,"p05":-1.615359,"median":-0.1285347,"p95":1.553863,"max":2.945955},"scale":{"standardDeviation":0.9900281,"robustP95MinusP05":3.169221,"rms":0.9948951},"temporal":{"variationRms":0.1353645,"stepDeltaRms":0.08527841,"normalizedStepDelta":0.02690831,"movingSpatialFraction":1},"spatialSpectral":{"applicability":"valid","neighborCorrelation":-0.0362322,"correlationLengthCells":0,"gradientRmsPerCell":1.400325,"spectralCentroidCyclesPerCell":0.4263433,"highFrequencyEnergyFraction":0.8554601,"dominantWavelengthCells":1.96969},"spectralEvolution":{"applicability":"valid","wavenumbersCyclesPerCell":[0.03535534,0.106066,0.1767767,0.2474874,0.3181981,0.3889087,0.4596194,0.5303301,0.6010408,0.6717514],"unit":"modal amplitude sqrt(mean |F(k)|^2) per radial band, mean-removed frame","frameIndices":[0,3,6],"amplitudes":[[1.11022302463e-16,6.78668741672,6.0657716086,4.09537880845,8.3464452898,5.64635624461,null,6.89842917302,7.72701714652,6.85897552082],[1.11022302463e-16,6.78668741672,6.0657716086,4.09537880845,8.3464452898,5.64635624461,null,6.89842917302,7.72701714652,6.85897552082],[0,4.68469460909,6.10611916861,5.82964080505,8.34024141904,5.6654496792,null,7.38211748231,7.74582326799,9.22822087845]],"impliedRatePerFrame":[null,-0.140393260027,-0.00345546478528,0.0912556201989,0.00102639315779,-0.00137306330005,null,0.0112023318982,0.000898293778849,0.074782056427],"sampleCount":4}},{"index":1,"name":"im","role":{"kind":"scalar_field","group":"im","component":null,"rank":0},"range":{"min":-3.811987,"p05":-1.439193,"median":-0.02078394,"p95":1.665047,"max":3.184393},"scale":{"standardDeviation":1.013414,"robustP95MinusP05":3.10424,"rms":1.014553},"temporal":{"variationRms":0.1334665,"stepDeltaRms":0.08428506,"normalizedStepDelta":0.02715159,"movingSpatialFraction":1},"spatialSpectral":{"applicability":"valid","neighborCorrelation":-0.04880828,"correlationLengthCells":0,"gradientRmsPerCell":1.50452,"spectralCentroidCyclesPerCell":0.4081566,"highFrequencyEnergyFraction":0.8588171,"dominantWavelengthCells":2},"spectralEvolution":{"applicability":"valid","wavenumbersCyclesPerCell":[0.03535534,0.106066,0.1767767,0.2474874,0.3181981,0.3889087,0.4596194,0.5303301,0.6010408,0.6717514],"unit":"modal amplitude sqrt(mean |F(k)|^2) per radial band, mean-removed frame","frameIndices":[0,3,6],"amplitudes":[[1.66533453694e-16,5.86548758055,6.65015534485,7.89726342753,7.63557875954,6.69634117997,null,6.49899579237,8.00430305944,7.97369545652],[1.66533453694e-16,5.86548758055,6.65015534485,7.89726342753,7.63557875954,6.69634117997,null,6.49899579237,8.00430305944,7.97369545652],[1.66533453694e-16,7.65823048966,6.50634426507,6.587148826,7.62138903339,6.69191527305,null,5.88606420888,7.75201532478,5.04631595121]],"impliedRatePerFrame":[-0.183102048111,0.0496616409202,-0.00326028595088,-0.0350681339502,-0.00245375103423,0.00177291308295,null,-0.0185489612333,-0.00315281469601,-0.125196889162],"sampleCount":4}}],"scalars":[{"index":0,"name":"scalar_0","role":"constant_scalar","min":0.3,"max":0.3,"median":0.3,"standardDeviation":0}],"constraints":[],"correlations":[],"visual":{"artifact":"dataset_observation.png","mediaType":"image/png","toolVersion":"observation-visual/2","sha256":"<sha256>","bytes":<bytes>,"width":1470,"height":588,"fields":["re","im"],"fieldIndices":[0,1],"frameIndices":[0,2,4,6],"sampleIndex":0,"inputFrameCount":4,"outputFrameCount":3,"selection":"complete vector components first, then pressure, then relative temporal variation; mask excluded","normalization":[{"field":"re","kind":"per-field robust p02-p98","min":-1.83099,"max":1.83099,"differenceMin":-0.7091223,"differenceMax":0.7091223},{"field":"im","kind":"per-field robust p02-p98","min":-1.975397,"max":1.975397,"differenceMin":-0.725818,"differenceMax":0.725818}],"differencePanel":"last selected train frame minus first selected train frame"}},"summary":"2 named fields on a 2D grid [8, 6]; 2/2 fields vary over time; 0 directly observed constraints","applicability":{"status":"valid","reason":"finite train samples available"},"artifactRefs":["dataset_observation.png"],"provenance":{"datasetId":"rotation","split":"train","sampleCount":4,"sampleIdsExposed":false,"sampledFrameCount":28,"fieldNames":["re","im"],"dt":{"min":0.4,"max":0.4,"meaning":"stored-frame cadence"},"sampling":"deterministic bounded stride","maxValuesPerField":200000,"scalarNameSource":"positional"}}
```
**Scoring contract:** All 2 named fields are scored and must be emitted in the observed order.

Durable prior observations exposed to this attempt:
```json
[{"id":"rotation-o-<id>","simulationId":null,"toolName":"profile","toolVersion":"observation-profile/4","scope":"train","summary":"2 named fields on a 2D grid [8, 6]; 2/2 fields vary over time; 0 directly observed constraints","applicability":{"status":"valid","reason":"finite train samples available"},"measurements":{"dimensions":{"layout":["time","space_0","space_1","field"],"spatialShape":[8,6],"spatialRank":2,"fieldCount":2,"inputFrames":[4],"outputFrames":[3]},"fields":[{"index":0,"name":"re","role":{"kind":"scalar_field","group":"re","component":null,"rank":0},"range":{"min":-3.309606,"p05":-1.615359,"median":-0.1285347,"p95":1.553863,"max":2.945955},"scale":{"standardDeviation":0.9900281,"robustP95MinusP05":3.169221,"rms":0.9948951},"temporal":{"variationRms":0.1353645,"stepDeltaRms":0.08527841,"normalizedStepDelta":0.02690831,"movingSpatialFraction":1},"spatialSpectral":{"applicability":"valid","neighborCorrelation":-0.0362322,"correlationLengthCells":0,"gradientRmsPerCell":1.400325,"spectralCentroidCyclesPerCell":0.4263433,"highFrequencyEnergyFraction":0.8554601,"dominantWavelengthCells":1.96969},"spectralEvolution":{"applicability":"valid","wavenumbersCyclesPerCell":[0.03535534,0.106066,0.1767767,0.2474874,0.3181981,0.3889087,0.4596194,0.5303301,0.6010408,0.6717514],"unit":"modal amplitude sqrt(mean |F(k)|^2) per radial band, mean-removed frame","frameIndices":[0,3,6],"amplitudes":[[1.11022302463e-16,6.78668741672,6.0657716086,4.09537880845,8.3464452898,5.64635624461,null,6.89842917302,7.72701714652,6.85897552082],[1.11022302463e-16,6.78668741672,6.0657716086,4.09537880845,8.3464452898,5.64635624461,null,6.89842917302,7.72701714652,6.85897552082],[0,4.68469460909,6.10611916861,5.82964080505,8.34024141904,5.6654496792,null,7.38211748231,7.74582326799,9.22822087845]],"impliedRatePerFrame":[null,-0.140393260027,-0.00345546478528,0.0912556201989,0.00102639315779,-0.00137306330005,null,0.0112023318982,0.000898293778849,0.074782056427],"sampleCount":4}},{"index":1,"name":"im","role":{"kind":"scalar_field","group":"im","component":null,"rank":0},"range":{"min":-3.811987,"p05":-1.439193,"median":-0.02078394,"p95":1.665047,"max":3.184393},"scale":{"standardDeviation":1.013414,"robustP95MinusP05":3.10424,"rms":1.014553},"temporal":{"variationRms":0.1334665,"stepDeltaRms":0.08428506,"normalizedStepDelta":0.02715159,"movingSpatialFraction":1},"spatialSpectral":{"applicability":"valid","neighborCorrelation":-0.04880828,"correlationLengthCells":0,"gradientRmsPerCell":1.50452,"spectralCentroidCyclesPerCell":0.4081566,"highFrequencyEnergyFraction":0.8588171,"dominantWavelengthCells":2},"spectralEvolution":{"applicability":"valid","wavenumbersCyclesPerCell":[0.03535534,0.106066,0.1767767,0.2474874,0.3181981,0.3889087,0.4596194,0.5303301,0.6010408,0.6717514],"unit":"modal amplitude sqrt(mean |F(k)|^2) per radial band, mean-removed frame","frameIndices":[0,3,6],"amplitudes":[[1.66533453694e-16,5.86548758055,6.65015534485,7.89726342753,7.63557875954,6.69634117997,null,6.49899579237,8.00430305944,7.97369545652],[1.66533453694e-16,5.86548758055,6.65015534485,7.89726342753,7.63557875954,6.69634117997,null,6.49899579237,8.00430305944,7.97369545652],[1.66533453694e-16,7.65823048966,6.50634426507,6.587148826,7.62138903339,6.69191527305,null,5.88606420888,7.75201532478,5.04631595121]],"impliedRatePerFrame":[-0.183102048111,0.0496616409202,-0.00326028595088,-0.0350681339502,-0.00245375103423,0.00177291308295,null,-0.0185489612333,-0.00315281469601,-0.125196889162],"sampleCount":4}}],"scalars":[{"index":0,"name":"scalar_0","role":"constant_scalar","min":0.3,"max":0.3,"median":0.3,"standardDeviation":0}],"constraints":[],"correlations":[],"visual":{"artifact":"dataset_observation.png","mediaType":"image/png","toolVersion":"observation-visual/2","sha256":"<sha256>","bytes":<bytes>,"width":1470,"height":588,"fields":["re","im"],"fieldIndices":[0,1],"frameIndices":[0,2,4,6],"sampleIndex":0,"inputFrameCount":4,"outputFrameCount":3,"selection":"complete vector components first, then pressure, then relative temporal variation; mask excluded","normalization":[{"field":"re","kind":"per-field robust p02-p98","min":-1.83099,"max":1.83099,"differenceMin":-0.7091223,"differenceMax":0.7091223},{"field":"im","kind":"per-field robust p02-p98","min":-1.975397,"max":1.975397,"differenceMin":-0.725818,"differenceMax":0.725818}],"differencePanel":"last selected train frame minus first selected train frame"}},"provenance":{"datasetId":"rotation","split":"train","sampleCount":4,"sampleIdsExposed":false,"sampledFrameCount":28,"fieldNames":["re","im"],"dt":{"min":0.4,"max":0.4,"meaning":"stored-frame cadence"},"sampling":"deterministic bounded stride","maxValuesPerField":200000,"scalarNameSource":"positional","attemptId":"<uuid>"}},{"id":"rotation-o-<id>","simulationId":"rotation-v1","toolName":"parent_delta","toolVersion":"parent-delta/1","scope":"val_sanitized","summary":"Prediction check: 0 supported, 0 contradicted, 1 unmeasured.","applicability":{"status":"conditional","reason":"1 declared metrics lacked parent/child coverage"},"measurements":{"predictions":{"valRmse":{"expected":"decrease","parent":null,"child":0.586784,"delta":null,"status":"unmeasured","reason":"root proposal has no parent measurement"}},"coverage":{"rolloutHorizon":4,"scoredInitialConditions":null,"totalInitialConditions":null,"finite":true,"shapeOk":true}},"provenance":{"attemptId":"<uuid>","split":"val_sanitized","simulationId":"rotation-v1","parentSimulationId":null,"horizon":4}},{"id":"rotation-o-<id>","simulationId":"rotation-v2","toolName":"parent_delta","toolVersion":"parent-delta/1","scope":"val_sanitized","summary":"Prediction check: 0 supported, 1 contradicted, 0 unmeasured.","applicability":{"status":"valid","reason":"all declared metrics measured"},"measurements":{"predictions":{"valRmse":{"expected":"decrease","parent":0.586784,"child":0.654965,"delta":0.068181,"status":"contradicted","reason":"observed change did not match 'decrease' within a 1% relative tolerance"}},"coverage":{"rolloutHorizon":4,"scoredInitialConditions":null,"totalInitialConditions":null,"finite":true,"shapeOk":true}},"provenance":{"attemptId":"<uuid>","split":"val_sanitized","simulationId":"rotation-v2","parentSimulationId":"rotation-v1","horizon":4}}]
```
Base the candidate on exposed observations. Alongside the simulation, write `proposal.json` — its exact field contract, and the workbench tool list, are in `autosim/references/observation.md`. The framework validates it before numerical evaluation.

## Make ONE incremental change
Build on ONE chosen node with a SINGLE incremental change; complexify step by step — do NOT rewrite the whole simulator each iteration.

**One exception — ADOPTING A SOLVER LIBRARY counts as ONE increment.** Replacing this lineage's hand-rolled core with a real solver library (build its Simulation/discretisation, step it, return the trajectory) is a SANCTIONED single change, not a forbidden rewrite — even though it discards most of the parent's body. Declare it on its own header line beside `# PARENT:`:

    # ADOPT: <Package>

The declared package must actually be loaded by your file (`using`/`import`), and an adopting candidate is exempt from the workbench source byte cap. This is available ONCE per lineage: if the node you build on already has an adopting ancestor, the lineage has its library and an `# ADOPT:` there earns no exemption. Keep improving with ordinary increments after it.

## Trivial-baseline reference points (beat BOTH to be worth anything)
persistence (repeat the last observed frame): train RMSE=0.515213, val RMSE=0.572459
homogenizer (that frame's per-channel spatial mean, constant): train RMSE=0.759133, val RMSE=0.843481
These are parameter-free controls scored the SAME way your candidate is. If your val RMSE is not clearly below both, you are not resolving spatial structure — a lower number than the homogenizer's is the floor for a real solution, not a success. They are reference points, not a target to tune toward.

## Best-so-far per metric (reference points — NOT a target to optimize)
- lowest train RMSE: 0.528106 on rotation-v1
- lowest val RMSE: 0.586784 on rotation-v1
These are separate leaders on different axes — no single node is 'the best'. Read them to judge whether your recent direction is improving or regressing; do not optimize any one.

## Parent simulation for this iteration (improve on it)
rollout RMSE — feedback(train)=0.589469, val(selection)=0.654965, generalization gap(val-train)=0.06550
```python
import numpy as np

def rollout(w, s, dt, n):
    return np.repeat(np.asarray(w)[-1:], n, axis=0)
```

## Related simulations in the KB
- rotation-v2 [agent, release-agent]
- rotation-v1 [agent, release-agent]

## Optional simulator-capability implementation
Every result is still a simulation and is scored by the same hidden evaluator. Choose exactly one implementation operation — `inline`, `configure`, `fork` or `author`; when uncertain, choose `inline`. Independently, `uses` IMPORTS listed capabilities into whatever you write. What each means, the directory layout and the copy recipe are in `autosim/references/capabilities.md`. The framework—not you—owns storage, validation, and promotion.
No reusable capability is available yet; choose `inline` or `author`.

## Analyses — why prior simulations on this dataset erred (learn from these)
Diagnoses of where earlier attempts went wrong. Don't repeat these failure modes:
- rotation-a001: release-agent proposed a simulation
- rotation-a002: release-agent proposed a simulation

## Development log for this problem (what has been tried, and what to do next)
The journal of the search on this dataset, oldest first: why each parent was chosen and what each rejected attempt tried. Read it before you decide what to change.

- [iteration 1 selection, parent rotation-v1] Build on the newest version.
- [iteration 2 selection, parent rotation-v2] Build on the newest version.

## Consult the KB before you write
The calibrations, analyses, prior art, and reference(s) above are your building blocks. Before writing your `rollout`, review them and ADAPT what transfers — a reusable `fit()`, a discretization that worked on a related problem, a failure mode to avoid — rather than starting from scratch. Use `autosim calibration show <id>` / `autosim analysis ls` only if you need more than what is already shown above.

## Output
Write `candidate.json` and exactly one matching implementation artifact:
- Inline: `{"schema":"autosim.candidate-choice/v1","kind":"inline"}` plus `simulation.py`; do not write `capability/`.
- Configure: copy a listed directory to `capability/` (`cp -R … capability && chmod -R u+w capability`), change only `instance.json`, and write `{"schema":"autosim.candidate-choice/v1","kind":"configure","baseCapabilityHash":"<listed hash>"}`; do not write a separate simulation file.
- Fork: copy a listed directory to `capability/` and make the copy writable, change reusable source/manifest, set manifest provenance to `origin=agent_forked` with the listed `parentCapabilityHash`, and write `candidate.json` with `kind=fork` and that `baseCapabilityHash`; do not write a separate simulation file.
- Author: create `capability/manifest.json`, `capability/instance.json`, and every declared source file; set provenance to `origin=agent_authored` and `parentCapabilityHash=null`; write `{"schema":"autosim.candidate-choice/v1","kind":"author"}`; do not write a separate simulation file.
- Import (orthogonal to the four operations above): add `"uses":["<listed hash>", …]` to `candidate.json`. Each used capability's source root goes on the evaluator's `sys.path`, so you can `import` its modules by file name from your own `simulation.py`; no entry point is imported and `configure()` is not called. An `inline` candidate with `uses` still writes its own simulation file.
A capability entry point must define the same rollout contract above. The manifest must use `autosim.simulator-capability/v1`; the instance must use `autosim.capability-instance/v1`. Malformed, ambiguous, undeclared, or unavailable-base output fails before numerical evaluation.

**Inspect the observation profile, then emit the chosen candidate artifact promptly.**
Base it on the contract, dataset description, and context above.
**scientific libraries listed** — reach for a proper solver (implicit / spectral /
ODE integrator) rather than a hand-rolled explicit step when the physics is stiff or
turbulent. Validation and test dataset files stay held out; keep any local checks bounded and emit a correct, runnable simulation cleanly.
(You may also print it in a
```python code block.)
A workbench iteration is accepted for evaluation only when both the candidate artifact and valid `proposal.json` exist. Keep the proposed edit bounded; missing/malformed output receives one preflight correction attempt; after it, a `proposal.json` that still fails is set aside when the program passes every other check, and a program that still fails ends the iteration without spending the numerical evaluation budget.