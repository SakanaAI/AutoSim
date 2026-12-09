# The observation workbench

Trusted `autosim observe` tools inspect PERMITTED TRAINING DATA and return compact JSON. They
never expose raw val/test/ood trajectories. The automatic profile is already in your prompt —
read that first; rerun it only if you need its JSON in the shell.

- `autosim observe profile` — the bounded train-only profile: scales, dynamics, spectra, correlations
- `autosim observe operator` — the per-mode linear symbol the data's own dt-derivatives imply
- `autosim observation ls [--dataset <id>] [--simulation <id>]` — list durable exposed evidence
- `autosim observation show <id>` — one observation with its applicability and provenance

## PROBE the data: spectra, dominant balances, which operators explain dt-derivatives

`observe operator` answers the third of those directly. On a periodic grid a transport operator
is diagonal in Fourier space, so per mode `d ĉ/dt = M(k) ĉ + N̂`. Subtract the nonlinearity YOU
declare, regress what is left on `ĉ` over the time axis, and `M(k)` falls out — the growth rate
and frequency the data implies at each wavenumber. It imposes NO family: no Laplacian, no integer
order, no isotropy. It reports what your declared ansatz implies, and nothing else.

```sh
cat > nonlinearity.json <<'JSON'
{"complexPair": [0, 1],
 "terms": [{"target": "A", "coefficient": {"re": [-1], "im": [0, -1]},
            "absPowers": {"A": 2}, "powers": {"A": 1}}]}
JSON
autosim observe operator --nonlinearity nonlinearity.json --reduction both
```

That declares `N = -(1 + i·s₀)|A|²A` on a Re/Im channel pair, with `s₀` the first per-trajectory
scalar: `coefficient` is a linear form over `[1, *scalars]`, `powers` multiplies channels,
`absPowers` multiplies `|channel|`, `conjugatePowers` multiplies conjugates, and an optional
`denominator` covers a saturating rational term. It is DATA, not code — nothing you write is
executed against the arrays.

What the output carries that no scalar summary can:

- `radial[].eigenvalues` — growth rate (`re`) and frequency (`im`) per `|k|`. A rate that is
  NON-MONOTONIC in `|k|`, or negative at `k=0` and positive at some finite `k`, is a structural
  fact about the medium, and it falsifies whole model classes before any constant is fitted.
- `powerLaw.leadingEigenvalueReal` — `offset + coefficient·|k|^exponent`, with a standard error
  and an R², the same shape of reading the harness makes on the time axis. Exponent 2 is an
  ordinary Laplacian; any other value is a different operator. A poor R² is a RESULT — it says
  the symbol is not a power law in `|k|` — not a failed fit.
- `map2d` — the `(kx, ky)` plane, never radially averaged. `--reduction=radial` averages over the
  DIRECTION of `k`: right for an isotropic medium, and it destroys a direction-dependent one
  exactly, at any resolution. If direction could matter, ask for `map2d` or `both`.
- `derivativeStress` — `|λ|·dt` per shell. Above ~0.5 the stored cadence does not resolve that
  mode and its symbol is biased low; fit below it.

Read `caveats`. With no `--nonlinearity` the tool measures the EFFECTIVE symbol, whose real part
collapses toward zero on a saturated state and carries no operator order at all.

### If you do NOT know the reaction: `--reaction-basis 2,3,4`

The reaction is POINTWISE and the transport is linear, so once the operators are applied by FFT
the balance is LINEAR in its unknowns: one least squares per channel returns the transport with
the reaction FITTED from a polynomial basis rather than declared.

It is reported at every degree you ask for, and that is the point. A polynomial basis is a
deliberate misspecification of a reaction that is not polynomial, and too poor a basis is
measured to return a confident WRONG SIGN of the decisive coefficient, on every trajectory, with
nothing but a lower `r2` to warn of it. Read the highest-`r2` row; if `signStableAcrossBasis` is
false, quote none of them.

- `dominantBalance.byDegree[].channels[].symbolK2` — the `|k|²` coefficient OF THE SYMBOL. Note
  the sign convention: `symbol(∇²) = −|k|²`, so this is MINUS the fitted Laplacian coefficient.
- `dominantBalance.byDegree[].traceSymbolK2` — its trace, with `sign` and a count of the windows
  it was positive on. For a two-channel medium with any diagonal non-negative diffusion matrix,
  `tr L(k) = −|k|² tr D` whatever the kinetics — so a POSITIVE trace coefficient falsifies that
  entire class before a single constant is fitted. Signs survive much more than magnitudes here.
- `angularHarmonics` — the split of the angular symbol. For ANY constant positive-definite tensor
  the angular dependence has EXACTLY harmonics 0 and 2, so `a2OverA0` is ASPECT content (a tensor
  can make it) and `a4OverA0` is SHAPE content (none can). A large `|A4|` with `|A2|` at the
  control floor means the medium is directionally structured and NO tensor model will help —
  which is the opposite of what trying an axis-aligned tensor, gaining a fraction of a percent
  and recording a dead end would tell you.
- `angularHarmonics.control` — the same reading on an ISOTROPIC surrogate through the identical
  pipeline. Neither harmonic number means anything without it: it is the floor the estimator
  manufactures on its own. It does NOT bound reaction misspecification; the degree sweep does.

The same probe belongs inside `fit(train)`, which receives the train split WITH targets:
measure spectra, dominant balances, which operators explain the dt-derivatives, and what is
conserved. Put what you measure in the findings string — it is carried to the next iteration
even if this candidate is rejected.

## The `proposal.json` contract

Alongside the candidate, write `proposal.json` with exactly these fields:

- `parentSimulationIds` — zero entries for a v0, otherwise the id of the parent you are
  building on (your `# PARENT:` header id where this prompt asks for that header, else the
  parent simulation shown in this prompt)
- `observationIds` — one or more observation ids that were exposed IN THIS PROMPT
- `hypothesis` — falsifiable, in one sentence
- `change` — one bounded change
- `expectedChanges` — metric name → `increase` | `decrease` | `toward_1` | `unchanged`

Test and OOD metrics are forbidden in `expectedChanges`. The framework validates this BEFORE any
numerical evaluation: an iteration is accepted only when both the candidate artifact and a valid
`proposal.json` exist. Missing or malformed output gets one preflight correction attempt. After it,
an invalid `proposal.json` is set aside if the candidate passes; a failing candidate is not evaluated.
