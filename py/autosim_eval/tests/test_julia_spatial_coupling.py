"""The julia spatial-coupling read, pinned on every subscript layout autosim actually produces.

WHY THIS FILE EXISTS. `_julia_has_spatial_coupling` is the AND-condition that separates `genuine`
from `julia-decoupled`, and `julia-decoupled` is `metrics.codeGenuine = 0`, which is
`passesDynamicsGate == false`. A false `julia-decoupled` therefore
does not merely mislabel a candidate — it silently removes a working solver from the pool of
selection carriers, and nothing in the run log says so.

A read that matches neighbour arithmetic only in the FIRST slot of a bracket, and throws a first-slot
offset away as a frame index whenever the subscript has three or more slots, has a blind spot over
autosim's commonest julia layouts:

    state[i+1, j]         COUPLED     (the only shape that worked)
    state[i, j+1]         decoupled   <- never matched: the offset is not in slot 1
    state[i+1, j, c]      decoupled   <- matched, then discarded as "time"
    state[i, j+1, c]      decoupled   <- never matched
    input[t, i+1, j, c]   decoupled   <- never matched

Under that read a textbook centred-difference acoustics solver and a semi-Lagrangian advection both
read `julia-decoupled`; both are reproduced verbatim below as fixtures. Multi-channel datasets are
written as hand-rolled `[i, j, c]` stencils, which is exactly the shape that read cannot see.

WHAT THE FIRST-SLOT GUARD PROTECTS, and why it is kept. `w[t+1, i, j, c]` is a read of the next
INPUT FRAME, not a neighbour cell; without an exclusion, a per-cell complex rotation that reads the
window only to estimate its phase would be promoted to `genuine`. Slot position cannot tell that apart
from `state[i+1, j, c]` — the subscripts have the same shape. The ARRAY can: the framework's observed
window is time-first `[T, LX, LY, F]` while a state field is `[LX, LY, F]` and has no time axis at
all. So the exclusion applies to slot 1 of a time-major array. Both polarities are asserted here;
deleting either half of the rule fails this file.

AND THE GAP THAT LEAVES. "Slot 1 counts UNLESS the array is known time-major" still counts slot 1 on
an array recognised as NOTHING, and
`sequence = cat(data_in, data_out; dims=1)` is exactly that: a time axis stitched together by a
constructor none of the three bindings above cover. A pure per-cell temporal AR(2), whose own `fit`
return says "spatial material coupling is deferred to the next iteration", would read `genuine`
and be admitted as a selection carrier. Two rules close it,
each sufficient on its own, and both are asserted below:

  1. a concatenation of anything time-major is time-major in slot 1 (`_julia_time_major_arrays`);
  2. a slot-1 offset counts only on an array whose leading axis is known SPATIAL
     (`_julia_spatial_arrays`) — an unknown leading axis is not evidence of a neighbour.

Rule 2 costs the reader acoustic solvers whose ONLY bracket arithmetic is a time read and whose real
coupling is a precomputed `ip`/`jp` index, so a third rule reads that idiom directly
(`_julia_neighbour_index_names`). Such a solver is a fixture here for exactly that reason.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from autosim_eval.code_genuineness import (
    GENUINE,
    JULIA_DECOUPLED,
    _julia_time_major_arrays,
    _strip_julia_source,
    classify_rollout_sources,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "julia_coupling"

# Candidate programs, verbatim. Each was hand-read line by line before being
# recorded here, so the expectation is a statement about the PHYSICS the source implements, not a
# transcription of whatever the classifier happened to say.
MEASURED_CASES = [
    pytest.param(
        "acoustic-centred-difference.jl",
        GENUINE,
        # Centred-difference `div_v` / `grad_px` / `grad_py` assembled into an `ODEProblem` and
        # integrated with `Tsit5()`. Its coupling is spelled `state[i, j+1, 3]` and
        # `input[last_t, i+1, j, 2]` — a slot-2 offset on a 3-slot field and on a 4-slot window.
        # Read `julia-decoupled` before the fix: a first-order acoustics solver excluded from
        # selection.
        id="acoustic-centred-difference-is-genuine",
    ),
    pytest.param(
        "shear-semi-lagrangian.jl",
        GENUINE,
        # Semi-Lagrangian advection: `_advect_tracer!` back-traces characteristics and samples with
        # `_periodic_bilerp`, whose neighbour indices are PRECOMPUTED (`i1 = i0 == nx ? 1 : i0 + 1`)
        # so the subscripts read `a[i1, j0]` with no arithmetic in them at all. Visible only through
        # the operator NAME, which is why the julia vocabulary has to carry the same PDE-operator
        # words the python one does. Its only bracket offset, `initial_window[nt-1, :, :, 1]`, is a
        # genuine frame read and must stay excluded.
        id="semi-lagrangian-advection-is-genuine",
    ),
    pytest.param(
        "gray-scott-per-cell-ar.jl",
        JULIA_DECOUPLED,
        # A per-cell autoregression on `data_in[t-1, i, j, f]` / `data_in[t-2, i, j, f]`. Every
        # offset it has is in slot 1 of a time-major array bound from the train split
        # (`data_in = sample["data_in"]`), and no neighbour is ever read. This is the class the label
        # exists to catch, and widening the subscript reader must not swallow it.
        id="per-cell-ar-stays-decoupled",
    ),
    pytest.param(
        "gray-scott-single-pattern.jl",
        JULIA_DECOUPLED,
        # One spatial pattern (the window's least-squares trend) scaled by a damped scalar
        # coefficient — per-cell by construction, with no index arithmetic anywhere.
        id="single-pattern-scaling-stays-decoupled",
    ),
    pytest.param(
        "acoustic-cat-window-ar2.jl",
        JULIA_DECOUPLED,
        # THE `cat` FALSE POSITIVE, verbatim from an acoustic run. 103 lines
        # holding `next[:, :, f] = a*current[:, :, f] + b*previous[:, :, f]` and not one neighbour
        # token — its own `fit` string says "spatial material coupling is deferred to the next
        # iteration". Its only bracket offsets are `sequence[t ± 1, :, :, f]` on
        # `sequence = cat(data_in, data_out; dims=1)`, which is a TIME axis.
        id="cat-built-window-ar2-is-decoupled",
    ),
    pytest.param(
        "acoustic-precomputed-neighbours.jl",
        GENUINE,
        # The candidate that keeps the two new rules honest. A real centred-difference acoustic
        # solver whose neighbours are PRECOMPUTED (`jp = j == ny ? 1 : j + 1`, then `u[i, jp, 1]`),
        # so its only subscript ARITHMETIC is the time read `data[t + 1, i, j, 1]`. A first-slot
        # read calls it `genuine` off that time read (the right verdict from the wrong evidence).
        # It must read `genuine` off the index idiom instead.
        id="precomputed-neighbour-indices-are-genuine",
    ),
]

# ── an INDEPENDENT oracle for the real fixtures ────────────────────────────────────────────────────
#
# Every expectation above is a hand read, but a reviewer cannot check a hand read. This census is a
# SECOND, detector-free instrument over the same six files: a literal token search for the spellings
# julia uses to name a neighbour. It shares no code with `code_genuineness` — if the detector's rules
# were rewritten wholesale tomorrow, this would still say which files coupled cells and which did
# not, and the assertion below is that the two instruments agree file by file.
_NEIGHBOUR_TOKEN = re.compile(
    r"""(
        \[[^]\n]*\b[ijxyk]\w*\s*[+-]\s*\d      |   # an offset spatial index inside a subscript
        \b[ij][pm]\d?\b                        |   # the precomputed `ip`/`im`/`jp`/`jm` idiom
        circshift | advect | \blap | laplac | gradient | divergence | stencil | \bmod1\b |
        poisson | helmholtz | biharm | diffuse | \bfft
    )""",
    re.VERBOSE | re.IGNORECASE,
)


@pytest.mark.parametrize("filename,expected", MEASURED_CASES)
def test_the_candidate_programs_classify_as_hand_read(filename: str, expected: str):
    source = (FIXTURES / filename).read_text()
    assert classify_rollout_sources([source]) == expected


def test_the_fixture_corpus_carries_both_polarities():
    """A corpus that drifted to one verdict would make the parametrisation above vacuous — the two
    false negatives are only meaningful next to the two true positives they must not disturb."""
    verdicts = {case.values[1] for case in MEASURED_CASES}
    assert verdicts == {GENUINE, JULIA_DECOUPLED}
    for case in MEASURED_CASES:
        assert (FIXTURES / case.values[0]).is_file(), f"fixture vanished: {case.values[0]}"


@pytest.mark.parametrize("filename,expected", MEASURED_CASES)
def test_an_independent_token_census_agrees_with_the_detector(filename: str, expected: str):
    """The gate-weakness check: a verdict audited by something that is not the detector.

    A file that names a neighbour must read `genuine`; a file that names none must read
    `julia-decoupled`. This is what the `cat`-window fixture fails under the slot-1-unless-time-major rule: the census
    finds ZERO neighbour tokens in it and the detector called it genuine — and it is deliberately
    NOT built on `classify_rollout_sources`'s own output, so it cannot be satisfied by the bug it is
    there to catch.
    """
    source = (FIXTURES / filename).read_text()
    couples = bool(_NEIGHBOUR_TOKEN.search(source))
    assert couples is (expected == GENUINE), (
        f"{filename}: token census says couples={couples}, hand read says {expected}"
    )
    assert classify_rollout_sources([source]) == expected


# ── synthetic minimal cases: one per subscript SHAPE ───────────────────────────────────────────────
#
# The real candidates above prove the fix on the sources that were actually misread. These pin the
# shape-by-shape rule so a future narrowing shows up as a named failure rather than as a corpus drift.


def _stencil(subscript: str, *, window_named: str = "w") -> str:
    """A minimal julia candidate whose ONLY possible coupling evidence is `subscript`.

    Deliberately names no operator (`lap`, `circshift`, `advect`, …) so the subscript reader is the
    only thing under test — the two halves of `_julia_has_spatial_coupling` are OR-ed, and a stray
    operator name would make every case below pass for the wrong reason.
    """
    return f"""
function rollout({window_named}, scalars, dt, n_steps)
    state = zeros(Float64, 8, 8, 3)
    acc = 0.0
    for k in 1:n_steps
        acc = acc + dt * {subscript}
    end
    return state
end
"""


@pytest.mark.parametrize(
    "subscript,expected",
    [
        # 2-slot, offset in slot 1 — the one shape that always worked.
        ("state[i+1, j]", GENUINE),
        # 2-slot, offset in slot 2 — never matched before: the regex was anchored to `[`.
        ("state[i, j+1]", GENUINE),
        # 3-slot `[x, y, c]`, offset in slot 1 — matched, then discarded as a frame index. `state` is
        # not a time-major array, so slot 1 is spatial and there is nothing to exclude.
        ("state[i+1, j, 2]", GENUINE),
        # 3-slot `[x, y, c]`, offset in slot 2.
        ("state[i, j+1, 3]", GENUINE),
        # 4-slot `[t, x, y, c]` on the WINDOW, offset in a spatial slot. The window's slot 1 is time;
        # its slots 2 and 3 are not, and an offset there is a neighbour like any other.
        ("w[t, i+1, j, 2]", GENUINE),
        ("w[t, i, j+1, 2]", GENUINE),
        # An index computed inside a call still reads as an offset — a wrapped or clamped neighbour
        # is the commonest way a periodic stencil is written.
        ("state[clamp(i+1, 1, 8), j, 2]", GENUINE),
    ],
)
def test_a_spatial_offset_counts_in_any_slot(subscript: str, expected: str):
    assert classify_rollout_sources([_stencil(subscript)]) == expected


@pytest.mark.parametrize(
    "subscript",
    [
        # THE GUARD. Slot 1 of the observed window is the frame axis, at every slot count: reading
        # the next input frame is not coupling two cells. `w` is `rollout`'s first parameter, which
        # is how the framework hands a time-major array to a candidate.
        "w[t+1, i, j]",
        "w[t+1, i, j, 2]",
        "w[t-1, i, j]",
    ],
)
def test_a_time_offset_on_the_window_is_not_coupling(subscript: str):
    assert classify_rollout_sources([_stencil(subscript)]) == JULIA_DECOUPLED


def test_the_guard_follows_the_array_and_not_the_slot_count():
    """The pair that proves the exclusion is scoped to the ARRAY: identical subscript shape,
    identical slot, opposite verdict, decided only by which array is being read."""
    assert classify_rollout_sources([_stencil("w[t+1, i, j]")]) == JULIA_DECOUPLED
    assert classify_rollout_sources([_stencil("state[i+1, j, 2]")]) == GENUINE


def test_a_renamed_window_is_still_the_window():
    """The window is whatever `rollout`'s first parameter is called; candidates name it
    `initial_window`, `input`, `w`, `data_in`. Pinning the exclusion to a literal name would reopen
    the hole on every candidate that picked a different one."""
    assert classify_rollout_sources([
        _stencil("initial_window[t+1, i, j]", window_named="initial_window")
    ]) == JULIA_DECOUPLED


def test_a_slice_of_the_window_is_not_time_major():
    """`u = Float64.(w[end, :, :, 1])` drops the time axis, so `u`'s slot 1 is spatial. Propagating
    time-majorness through a SLICE would re-blind the detector on exactly the idiom every candidate
    uses to take its last frame."""
    source = """
function rollout(w, scalars, dt, n_steps)
    u = Float64.(w[end, :, :, 1])
    acc = 0.0
    for k in 1:n_steps
        acc = acc + dt * u[i+1, j]
    end
    return u
end
"""
    assert classify_rollout_sources([source]) == GENUINE


def test_a_whole_array_rebinding_of_the_window_stays_time_major():
    """`win = w` and `win = copy(w)` carry the time axis with them, and a candidate that reads frames
    through the alias is still reading frames."""
    for rebinding in ("win = w", "win = copy(w)", "win = Float64.(w)"):
        source = f"""
function rollout(w, scalars, dt, n_steps)
    {rebinding}
    acc = 0.0
    for k in 1:n_steps
        acc = acc + dt * win[t+1, i, j]
    end
    return acc
end
"""
        assert classify_rollout_sources([source]) == JULIA_DECOUPLED, rebinding


def test_an_output_trajectory_buffer_is_time_major_too():
    """`out = zeros(Float64, n_steps, lx, ly)` is time-first by construction, so `out[k+1, i, j]` is
    the next frame of the output, not a neighbour. n_steps must be the FIRST dimension: an array
    whose LAST axis is time is a field, and its slot 1 is spatial."""
    time_first = """
function rollout(w, scalars, dt, n_steps)
    out = zeros(Float64, n_steps, 8, 8)
    acc = 0.0
    for k in 1:n_steps
        acc = acc + dt * out[k+1, i, j]
    end
    return out
end
"""
    assert classify_rollout_sources([time_first]) == JULIA_DECOUPLED
    assert classify_rollout_sources([time_first.replace("n_steps, 8, 8", "8, 8, n_steps")]) == GENUINE


# ── the `cat`-built time axis ────────────────────────────────────────────────────────


def _cat_window(builder: str, body: str) -> str:
    """A candidate that stitches its window together with `builder` and then reads `body`.

    `data_in` / `data_out` are bound from the train split, which is one of the three ways the
    framework hands out a time-major array, so whatever `builder` makes of them has a time axis in
    slot 1.
    """
    return f"""
function fit(train)
    total = 0.0
    for sample in train
        data_in = Array(sample["data_in"])
        data_out = Array(sample["data_out"])
        sequence = {builder}
        for t in 2:(size(sequence, 1) - 1)
            total += {body}
        end
    end
    return "fitted"
end

function rollout(initial_window, scalars, dt, n_steps)
    acc = 0.0
    for k in 1:n_steps
        acc = acc + dt * acc
    end
    return acc
end
"""


CAT_BUILDERS = [
    "cat(data_in, data_out; dims=1)",
    "vcat(data_in, data_out)",
    "hcat(data_in, data_out)",
    "cat(Array(data_in), data_out; dims=1)",
    "Float64.(cat(data_in, data_out; dims=1))",
]


@pytest.mark.parametrize("builder", CAT_BUILDERS)
def test_a_concatenated_window_keeps_its_time_axis(builder: str):
    """Slot 1 of a concatenation of time-major arrays is still time, at every `dims`: `vcat` and
    `cat(…; dims=1)` EXTEND that axis, `hcat` and `cat(…; dims≥2)` leave it alone. So the temporal
    offsets of a per-cell AR read as frames, not neighbours (the cat-window class)."""
    source = _cat_window(builder, "sum(sequence[t - 1, :, :, 1]) + sum(sequence[t + 1, :, :, 1])")
    assert classify_rollout_sources([source]) == JULIA_DECOUPLED, builder


@pytest.mark.parametrize("builder", CAT_BUILDERS)
def test_the_concatenation_rule_is_visible_in_the_time_major_set(builder: str):
    """Rule 1 asserted on its own, so it cannot be silently carried by rule 2's slot-1 refusal.
    Each rule alone is enough to kill the cat-window class; this pins that there really are two."""
    source = _cat_window(builder, "sum(sequence[t - 1, :, :, 1])")
    stripped = _strip_julia_source(source)
    assert "sequence" in _julia_time_major_arrays(stripped, source.split("\n")), builder


def test_a_concatenated_window_does_not_suppress_a_real_stencil():
    """The fix must not over-suppress. Same `cat`-built window, one genuine spatial offset added:
    slot 2 was never ambiguous and must still count."""
    source = _cat_window(
        "cat(data_in, data_out; dims=1)",
        "sum(sequence[t - 1, :, :, 1]) + sum(sequence[t, i + 1, j, 1])",
    )
    assert classify_rollout_sources([source]) == GENUINE


def test_an_unconcatenated_spatial_array_is_not_swept_up():
    """The rule is keyed on a time-major OPERAND, not on the word `cat`: concatenating two fields
    that carry no time axis leaves the result's slot 1 spatial, and an offset there still counts."""
    source = """
function rollout(w, scalars, dt, n_steps)
    left = zeros(Float64, 8, 8, 3)
    right = zeros(Float64, 8, 8, 3)
    joined = vcat(left, right)
    acc = 0.0
    for k in 1:n_steps
        acc = acc + dt * joined[i+1, j, 1]
    end
    return acc
end
"""
    assert classify_rollout_sources([source]) == GENUINE


# ── slot 1 on an array the reader does not recognise ───────────────────────────────────────────────


def test_a_slot_one_offset_on_an_unknown_array_is_not_coupling():
    """Defence in depth behind the rule above. `mystery` arrives from a helper and is bound by
    nothing this reader understands, so its leading axis is UNKNOWN — and an unknown axis is not
    evidence of a neighbour. A false `julia-decoupled` delays an admission; a false `genuine` puts a
    per-cell carrier into selection."""
    source = """
function rollout(w, scalars, dt, n_steps)
    mystery = _assemble(w)
    acc = 0.0
    for k in 1:n_steps
        acc = acc + dt * mystery[t+1, i, j, 1]
    end
    return acc
end
"""
    assert classify_rollout_sources([source]) == JULIA_DECOUPLED
    # ...and the same array read one slot over still couples: slots 2+ were never ambiguous.
    assert classify_rollout_sources([source.replace("[t+1, i, j, 1]", "[t, i+1, j, 1]")]) == GENUINE


def test_an_allocated_field_still_speaks_for_its_own_first_slot():
    """The positive half. An allocation that is not a trajectory buffer, and a slice that fixes the
    leading axis, both establish a SPATIAL slot 1 — without them the rule above would swallow every
    hand-rolled stencil."""
    allocated = """
function rollout(w, scalars, dt, n_steps)
    field = zeros(Float64, 8, 8, 3)
    acc = 0.0
    for k in 1:n_steps
        acc = acc + dt * field[i+1, j, 1]
    end
    return acc
end
"""
    sliced = """
function rollout(w, scalars, dt, n_steps)
    frame = @view w[end, :, :, :]
    acc = 0.0
    for k in 1:n_steps
        acc = acc + dt * frame[i+1, j, 1]
    end
    return acc
end
"""
    assert classify_rollout_sources([allocated]) == GENUINE
    assert classify_rollout_sources([sliced]) == GENUINE


# ── the precomputed periodic-neighbour index ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "binding",
    [
        "jp = j == ny ? 1 : j + 1",
        "jp = mod1(j + 1, ny)",
        "jp = clamp(j + 1, 1, ny)",
        "jp = min(j + 1, ny)",
    ],
)
def test_a_wrapped_neighbour_index_counts_as_an_offset(binding: str):
    """`u[i, jp, 1]` carries no arithmetic at all — the neighbour was computed one line earlier. This
    is how the precomputed-neighbours fixture couples, and with slot 1 no longer speaking for unknown arrays it is the only
    genuine evidence in that source."""
    source = f"""
function rollout(w, scalars, dt, n_steps)
    field = _state(w)
    acc = 0.0
    for j in 1:8
        {binding}
        acc = acc + dt * field[i, jp, 1]
    end
    return acc
end
"""
    assert classify_rollout_sources([source]) == GENUINE, binding


def test_an_unwrapped_time_index_is_not_a_neighbour_index():
    """The wrap is required. `tprev = t - 1` is a FRAME index, and reading it as a neighbour would
    put the whole AR class back through the gate."""
    source = """
function rollout(w, scalars, dt, n_steps)
    acc = 0.0
    for t in 2:n_steps
        tprev = t - 1
        acc = acc + dt * w[tprev, i, j, 1]
    end
    return acc
end
"""
    assert classify_rollout_sources([source]) == JULIA_DECOUPLED


def test_a_field_binding_that_merely_looks_wrapped_is_not_an_index():
    """A right-hand side that INDEXES an array is a field, not an index, however many ternaries and
    offsets it carries — this is the shape the cat-window fixture's own `previous = n_time >= 2 ? … : …` has."""
    source = """
function rollout(w, scalars, dt, n_steps)
    previous = n_time >= 2 ? Array(w[n_time - 1, :, :, :]) : copy(current)
    acc = 0.0
    for k in 1:n_steps
        acc = acc + dt * sum(previous)
    end
    return acc
end
"""
    assert classify_rollout_sources([source]) == JULIA_DECOUPLED


def test_a_lone_end_relative_index_is_still_a_frame_and_a_multi_axis_one_is_not():
    """Unchanged by the widening, and asserted here so it stays that way: `u[end-1]` on a 1-D
    subscript is the second-newest FRAME (the decoupled AR(2) signature), while an `end-` index in a
    multi-axis subscript is a spatial edge neighbour."""
    assert classify_rollout_sources([_stencil("hist[end-1]")]) == JULIA_DECOUPLED
    assert classify_rollout_sources([_stencil("state[end-1, j]")]) == GENUINE
