# Capability artifacts

Every result is still a simulation and is scored by the same hidden evaluator. Choose EXACTLY one
implementation operation. When uncertain, choose `inline`.

- **inline** — one-off experimental code. Write the ordinary simulation file; do not write
  `capability/`.
- **configure** — only a listed capability's typed parameters/bindings change. Copy its directory
  to `capability/`, change ONLY `instance.json`. The capability hash is PRESERVED.
- **fork** — reusable source must change. Copy, edit source/manifest, set manifest provenance to
  `origin=agent_forked` with the listed `parentCapabilityHash`. The capability hash CHANGES.
- **author** — a new independently testable reusable component: write `capability/manifest.json`,
  `capability/instance.json` and every declared source file, with `origin=agent_authored` and
  `parentCapabilityHash=null`.

## Layout and the copy recipe

Available capabilities are materialised READ-ONLY at `available_capabilities/<capabilityHash>/`.
The inventory for THIS iteration is listed in your prompt (hash, id, parameter names). Copy before
editing, and make the copy writable — the source tree is mode 0444:

```sh
cp -R available_capabilities/<hash> capability && chmod -R u+w capability
```

The shelf spans THIS dataset only, so every listed capability was already used here;
each prompt line still names the dataset it came from.
It is CAPPED at 8 entries, RANKED by reuse evidence (most admitted
simulations implementing or importing it first, newest-competitive as the tiebreak), and is NOT a
complete catalogue: a capability you were not shown may still exist.

## Authoring a manifest: the `runtime` block

`manifest.runtime` is the part a new capability cannot be written without, and it is validated
STRICTLY — an unknown key is rejected, not ignored. Every field it accepts:

- `language` — **required**. `"python"` or `"julia"`.
- `entrypoint` — **required**. The source file, relative to `capability/`, defining the symbols
  below; it must also appear in `sourceFiles`.
- `rollout` — the rollout symbol's name. Defaults to `"rollout"`.
- `fit` — the fit symbol's name. Defaults to `null`; see below.
- `configure` — the configure symbol's name, if it takes typed parameters. Defaults to `null`.
- `projectLockSha256` — an environment lock digest. Defaults to `null`; leave it out.

A complete `runtime` for THIS run, which is a python run:

```json
{
  "runtime": {
    "language": "python",
    "entrypoint": "solver.py",
    "rollout": "rollout",
    "fit": "fit",
    "configure": "configure"
  }
}
```

`language` MUST be `"python"` here. It is not a hint and there is no
coercion: the evaluator compares it against the run's language and REFUSES a mismatch before any
numerical work, so the attempt is lost with no score. The same check applies to every capability
you `uses`-import. A capability on your shelf always matches this run — the shelf is scoped to
its language — but one you write yourself is only as right as what you type. `entrypoint` must
end `.py`.

## Importing a listed capability (`uses`)

`uses` is ORTHOGONAL to the operation above: it does not replace your program, it puts shared
utility code on your import path. Add the hashes to `candidate.json` and keep writing your own
simulation file:

```json
{"schema":"autosim.candidate-choice/v1","kind":"inline","uses":["<hash>"]}
```

Each used capability's source root is put on the evaluator's `sys.path`, so a source file
`solver.py` is reachable with `import solver`. No entry point is imported and `configure()` is
NOT called — importing a module is not instantiating a solver. Read the source under
`available_capabilities/<hash>/` to see what it exports. You still own `rollout`.

## Fail-closed preflight

`candidate.json` must declare the operation; the manifest must use `autosim.simulator-capability/v1`
and the instance `autosim.capability-instance/v1`. A capability entry point must define the same
rollout contract as `contract.md`. Malformed, ambiguous, undeclared or unavailable-base output
fails BEFORE numerical evaluation — you lose the attempt without a score.

## Declaring a `fit` in a manifest

`manifest.runtime.fit` names the entry point's fit symbol. It defaults to `null`, and `null`
means THIS BUNDLE DOES NOT FIT — the framework will not stage a train split for it and your
`fit` will never be called, silently. If your capability fits, you MUST say so:

```json
  "runtime": { "language": "python", "entrypoint": "solver.py", "rollout": "rollout", "fit": "fit" }
```

It is a SYMBOL NAME, not source: the framework looks the name up in the loaded entry point,
so it is spelled the same way in either language.

Capability source is untrusted and receives exactly the ordinary rollout inputs. It cannot set
metrics or admission. Do not put dataset ids, score thresholds or hidden-target assumptions into a
reusable definition.
