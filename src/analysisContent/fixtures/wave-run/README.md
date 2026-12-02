# Wave run for the analysis-content tests

A minimal run directory with two admitted versions (`wave-s001`, `wave-s002`, child of `wave-s001`)
and one rejected attempt:

- `trace.jsonl` and `candidates/<version id>.py`: the run's records. The test builds the knowledge
  base from them (a `.sqlite` file is not kept in the repository).
- `replies/`: what the fake agent of `../../generate.test.ts` writes for each call.
  `s002.bad.json` is its first reply for `wave-s002`; it fails the checks (a line range after the
  last line, a category outside the list) and triggers the repair round.
- `analysis-content/`: the files the generation writes for this run, in the formats the analysis
  notebook reads. `parameters.json` holds the fitted value of `gain` from the run's fit record
  (0.85), not the value the reply gave (0.9).

The notebook package can open this directory with its run reader and check the same files (its
`check_mapping` returns no problem for both mappings). After a change of the generation, rewrite
the expected files with `UPDATE_ANALYSIS_FIXTURE=1 npx vitest run src/analysisContent/generate.test.ts`
and review the diff.
