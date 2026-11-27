"""The data-plane decode precision — one constant, one era.

Every dataset access code decodes stored fields into ``DECODE_DTYPE`` arrays, and every npz that
carries those arrays across the parent/child eval boundary transports them at the same dtype. It is
``float32``, which is what the underlying storage commonly holds (the_well HDF5 is float32), so
decoding does not widen the data on the way in.

Why it matters operationally: the decoded arrays are the whole content of the two large node-local
storage families — the per-run split-decode cache (``autosim-split-cache-*``, see ``scratch.py``) and the
eval sandbox (``request.npz`` + ``train_fit.npz`` + ``response.npz``). Halving the element width
halves both.

🔴 HARD ERA BOUNDARY
Recordings made at pins BEFORE the commit that introduced this module decoded at float64. A
float32-era run is NOT digit-exact reproducible against a float64-era recording, and is not intended
to be: the inputs differ in the last ~8 significant digits, so every downstream score differs. Any
cross-era comparison is LABEL-ONLY — same dataset, same candidate, different measurement.

The era is recorded machine-readably so a gate miss can be CLASSIFIED rather than guessed at:
  * the seed file emits ``decodeDtype``;
  * ``autosim run --seed`` stores it in the KB as ``kb_meta.decodeDtype``;
  * ``run.json`` carries a ``dataDecode`` block with the KB's ``seedDtype`` and this build's
    ``transportDtype``.
ABSENCE of any of those fields means the float64 era. See README "Data decode precision".

SCOPE — this is the DATA path, not a precision policy for the numerics.
  * Scalars and ``dt`` stay float64. They are a handful of physical control parameters per sample:
    ~0 bytes, and a candidate solver integrates with them.
  * The scorer (``seed/rollout_rmse.py``) still upcasts to float64, so every metric DEFINITION is
    unchanged — only the data going into it moved.
  * A candidate simulation may still compute in float64; the child hands ``rollout()`` a float64
    working window and only the on-disk transport is narrowed.
"""

from __future__ import annotations

import numpy as np

#: Dtype every access code decodes stored field arrays into, and every eval npz transports them at.
DECODE_DTYPE = np.float32

#: The same value as a stable string, for provenance records (seed file, kb_meta, run.json).
DECODE_DTYPE_NAME = "float32"

#: The RMSE floor an EXACT reproduction can reach once the data is decoded at ``DECODE_DTYPE``.
#:
#: A candidate that reproduces the truth analytically — the hermetic rotation solver, a K=16 lead
#: table replaying its own fit horizon — still differs from the decoded targets by the decode
#: rounding, so "this solver is exact" cannot be spelled as a float64-era ``< 1e-9`` any more.
#: DERIVED: float32 eps is 1.2e-7 relative; the exact-rollout RMSE measured across the hermetic
#: suite on O(1)-normalised fields is 2.3e-8 to 4.3e-8. 1e-6 leaves ~23x headroom over the measured
#: floor while staying several orders of magnitude below any physically meaningful error, so it
#: still fails loudly if a solver stops being exact. Datasets whose fields are not O(1)-normalised
#: need their own bound derived the same way — do not stretch this one to cover them.
EXACT_RMSE_FLOOR = 1e-6
