# Run-view protocol

`autosim viz export <run-dir> --output <path>|-` emits a versioned `autosim.run-view/v1` JSON snapshot for external viewers. The normative schema is `src/protocol/runView.ts`, and `fixtures/run-view-v1-current.json` is an example output.

The snapshot contains presentation-ready datasets, simulations, analyses, calibrations, discovered facts, the lineage graph with each dataset's reported version, run metadata, optional candidate code (omit with `--omit-code`), and allowlisted relative media paths. It excludes dataset access code, absolute paths, SQLite internals, raw rollouts, and target arrays. Unknown v1 fields are tolerated; unknown major versions are rejected.

The exporter reads an isolated temporary copy of `kb.sqlite` (and any existing `-wal`/`-shm` files) so the live KB is never touched, validates the output, and writes files via atomic rename.
