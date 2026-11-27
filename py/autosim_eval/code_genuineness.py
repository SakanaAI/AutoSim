"""Static CODE-genuineness classifier.

BOTH LANGUAGES reach the same verdicts. Python gets an AST data-flow read; Julia gets a
block-structure read (`_classify_julia`, below) asking the SAME question on the SAME AND-condition,
so `metrics.codeGenuine` means the same on a Python and a Julia run. Checked against 32 hand-read
candidates: 31/32 exact (96.9 %), 32/32 on the value the gate consumes, 22/22 on the genuine class.

`REPLAY` is defined below and is returned by NO code path, in EITHER language. `discovery.ts` maps
it (to `codeGenuine = 0`, with `persistence`), so a `replay` cheat is classified `persistence`. It is
not added for one language alone: a class one language cannot emit would make the two disagree.

A pure python-AST DATA-FLOW read of a candidate's `rollout()` (+ `fit()`) source that separates a genuine
time-integrating solver from a persistence/replay carrier — WITHOUT running it. It is the CODE-side signal;
`valDynamicsPenalty` is the RUNTIME side. They are COMPLEMENTARY, not redundant: a genuine solver can still
freeze at eval (a Chorin solver clamped to its fallback gives dp=1.0 but the CODE is genuine), and a persistence
carrier can carry unused derivative imports. So selection wants code-genuine ∧ runtime-moving; this module
supplies the first half. A static `persistence` verdict is kept only when the rollout also copies the
observed frames (`confirm_persistence`, at the end of this module): a closed-form program has no
time loop either, and its rollout is computed. Persisted as `sim.metrics.codeGenuineness`; computed framework-side on runCode
(no rollout, so NOT baked into the seed's comparisonCode — it reaches any run the moment the code lands)
— or, for a capability candidate, on EVERY declared source file (`classify_rollout_sources`), because
`runCode` mirrors the entrypoint alone and the dynamics may live in a helper module.

The discriminator (on a hand-read set: genuine 11/11, persistence 0/13, Python) is a TIME-RECURRENCE loop: a
loop whose body reassigns a state variable from an expression CONTAINING that same variable
(`u = u + dt*f(u)`, `u += ...`, `state = step(state)`). Persistence/replay has none — it writes
`np.repeat(window[-1])` or `out[k] = <observed frame>` with no evolving state. Inside a time-stepping loop
the python reader also counts the two other ways numpy code advances state, which the julia reader
already counts: an in-place update of a carried array region (`p[1:-1] -= …`) and a step through a
temporary (`pnext = f(p); p = pnext`, `A, B = step(A, B)`). It reads the same update inside a helper
or closure of the same source that the loop calls (`_advance(q, dq, …)`, `advance()` with `nonlocal p`),
and a jax `lax.scan` / `lax.while_loop` / `lax.fori_loop` whose body returns a carry computed from its
carry parameter. The spatial half is a named operator call
or neighbour coupling written with subscripts (`p[1:] - p[:-1]`, `state[lo]` with `state[lo + 1]`),
read with the time axis of the observed window excluded. Two caveats the AST handles that a regex
cannot:
  1. DEFENSIVE FALLBACKS: 9/11 genuine solvers carry `np.repeat`/`out[k]=frame` in an `except:` or
     non-finite guard. Keyword matching would demote them. We key on the PRESENCE of the recurrence loop
     (which lives in the primary path); a fallback copy does not remove it, so a genuine stays genuine.
  2. LANGUAGE: python AST cannot parse julia (WaterLily's `sim_step!` loop). Julia is therefore read
     structurally instead — see `_classify_julia`. `unknown-julia` survives as the fallback for a
     source whose block structure does not balance, never as the answer for every julia candidate.
"""

from __future__ import annotations

import ast
import re
from typing import Sequence

# Result vocabulary. `replay` is defined but returned by no code path (see the module docstring).
GENUINE = "genuine"
PERSISTENCE = "persistence"
REPLAY = "replay"
UNKNOWN_JULIA = "unknown-julia"
# A julia candidate that EVOLVES state but shows NO spatial-neighbour coupling — a per-cell
# decoupled recurrence (for example an AR(2) per cell offered as an acoustic solver). Distinct from
# `unknown-julia` (undecidable) so the gate can reject it while leaving genuinely-undecidable julia
# on the dp-only fallback.
JULIA_DECOUPLED = "julia-decoupled"

# Spatial-derivative / PDE-operator vocabulary — the NECESSARY (noisier) half of genuineness. Matched by
# call-name substring so custom helpers (`_lap`, `_biharm`, `_project`, `_diffuse`) count alongside library
# ops. Recurrence is the clean discriminator; this is the confirming AND-condition (a moving-but-spatial-less
# scheme is not a field solver).
#
# `shift` (`scipy.ndimage.shift`, a translation by a fitted displacement) is the julia vocabulary's
# `shift*` entry. `map_coordinates` samples the field at displaced points, the scipy form of a
# semi-Lagrangian advection step (julia names that step `advect*`, already in both lists).
_SPATIAL_NAMES = re.compile(
    r"lap|grad|div\b|diff|curl|roll|fft|convolve|gaussian_filter|sobel|splu|spsolve|factorized|"
    r"solve_ivp|poisson|advect|diffuse|project|helmholtz|biharm|triharm|stencil|laplac|"
    r"shift|map_coordinates",
    re.IGNORECASE,
)


def _looks_julia(src: str) -> bool:
    return bool(re.search(r"\bfunction\s+rollout\b", src)) and not re.search(r"\bdef\s+rollout\b", src)


# SOURCE-STRUCTURAL neighbour-dependence read for julia (the AST is Python-only). A field solver
# on a PDE must couple neighbouring cells; these idioms are how julia expresses that coupling. If NONE
# appear, the update touches only its own cell — a per-cell decoupled recurrence.
#
# NAMED-OPERATOR half only. Array-subscript neighbour arithmetic has its own per-slot reader
# (`_julia_subscript_coupling`, below).
_JULIA_SPATIAL_COUPLING = re.compile(
    r"""(
        \bcircshift\b                 |
        \bdiff\b                      |
        \b[ri]?fft[!]?\b | \bplan_[ri]?fft\b | \bFFTW\b |
        \bconv\b | \bimfilter\b | \bkernel\b |
        # `lap` as a PREFIX, matching `_SPATIAL_NAMES`'s python-side substring rule. Julia solvers
        # routinely name the operator `lap_u` / `lap_a` and precompute their neighbour indices
        # (`ip = i == lx ? 1 : i + 1`), so the array-subscript patterns above see `A[ip, j]` and find
        # no offset arithmetic. Two hand-read genuine solvers in the validation set (a Gray-Scott RK4
        # and a hand-rolled cylinder NS) are visible ONLY through this token.
        \blap | \bgradient\b | \bdivergence\b | \bcurl\b | \bstencil\b |
        # PARITY WITH `_SPATIAL_NAMES` (the python half). These PDE-operator names were in the python
        # vocabulary and missing here, which is the exact language asymmetry this module's header calls
        # its audited defect: a semi-Lagrangian advection step whose neighbour indices are PRECOMPUTED
        # (`i1 = i0 == nx ? 1 : i0 + 1`, then `a[i1, j0]`) shows no subscript arithmetic at all and is
        # visible ONLY through its operator name. Unanchored like `lap`, so `_advect_tracer!` matches.
        # Four python-side names are still deliberately absent: `grad`, `div`, `roll` and `project`
        # are julia's own arithmetic/AD spellings (`div(a, b)` is integer division) and matching them
        # unanchored on raw text would call a per-cell candidate coupled. `gradient`, `divergence` and
        # `circshift` cover the julia idioms for the first three.
        advect | diffuse | poisson | helmholtz | biharm | triharm |
        convolve | gaussian_filter | sobel | spsolve | splu | factorized | solve_ivp |
        \bmod1\b |                        # the periodic-neighbour idiom
        \bsim_step! | \bmom_step! | \bBDIM\b |
        \bdel2\b | ∇ | Δ | \.∂ |
        \bWaterLily\b | \bTrixi\b | \bGridap\b | \bClaw\b | \bshift\w*\b
    )""",
    re.IGNORECASE | re.VERBOSE,
)

# ── a Julia block-structure reader ──────────────────────────────────────────────────────────────
#
# Julia cannot be parsed by `ast`. What follows is a small STRUCTURAL reader, not a parser: strip comments and literals, track block
# depth over julia's block keywords, and ask the same question the python AST asks — does a loop body
# advance a state variable from itself? It deliberately mirrors `_is_recurrence_stmt` /
# `_has_recurrence` / `_has_spatial_op`, so the two languages are judged on the same evidence rather
# than on separate vocabularies.
#
# It needs NO julia runtime: the classifier runs framework-side, including on macOS, where julia
# cannot run at all.

_JULIA_BLOCK_OPENERS = (
    "function", "for", "while", "if", "let", "begin", "quote", "try", "struct", "module",
    "baremodule", "macro", "do",
)
# `elseif` deliberately does not match `if` (no word boundary after `else`) — it opens no new block.
_JULIA_BLOCK_TOKEN = re.compile(
    r"\[|\]|\(|\)|\b(?:abstract|primitive)\s+type\b|\b(?:"
    + "|".join(_JULIA_BLOCK_OPENERS)
    + r"|end)\b"
)


def _strip_julia_source(src: str) -> list[str]:
    """Drop comments and string/char literals from the WHOLE source, returning one entry per input
    line so line indices are preserved.

    Stateful across lines, which single-line stripping cannot be: a `\"\"\"…\"\"\"` docstring or a
    `#= … =#` block comment spanning several lines is exactly where a stray `end` or `for` hides, and
    these candidates carry docstrings routinely. Getting that wrong makes the block depth unbalance
    and the whole read fall back to `unknown-julia`.
    """
    out: list[str] = []
    in_doc = False       # inside a \"\"\"…\"\"\" string
    in_block = False     # inside a #= … =# comment
    for line in src.split("\n"):
        kept: list[str] = []
        i = 0
        n = len(line)
        while i < n:
            if in_block:
                close = line.find("=#", i)
                if close < 0:
                    i = n
                    break
                in_block = False
                i = close + 2
                continue
            if in_doc:
                close = line.find('"""', i)
                if close < 0:
                    i = n
                    break
                in_doc = False
                i = close + 3
                continue
            c = line[i]
            if c == "#":
                if line.startswith("#=", i):
                    in_block = True
                    i += 2
                    continue
                break                                    # line comment
            if c == '"':
                if line.startswith('"""', i):
                    close = line.find('"""', i + 3)
                    if close < 0:
                        in_doc = True
                        i = n
                        break
                    i = close + 3
                    continue
                i += 1
                while i < n and line[i] != '"':
                    i += 2 if line[i] == "\\" else 1
                i += 1
                continue
            if c == "'":
                # A char literal, or the postfix adjoint (`A'`). Treat as a literal only when it
                # closes within a few characters on the same line.
                close = line.find("'", i + 1)
                if 0 < close - i <= 4:
                    i = close + 1
                    continue
                i += 1
                continue
            kept.append(c)
            i += 1
        out.append("".join(kept))
    return out


def _julia_loop_regions(lines: Sequence[str]) -> list[tuple[int, int, str]]:
    """Every `for`/`while` region as `(start, end_exclusive, loop_variable_or_"")`.

    Two things the depth walk has to get right, both of which silently unbalance it otherwise:
      - `x[end, 1]` is the last INDEX, not a block terminator (the same distinction `extract.ts`'s
        julia fit harvester makes), so `end` inside brackets is skipped.
      - a COMPREHENSION or GENERATOR `for` — `[f(i) for i in 1:n]`, `sum(x[i] for i in 1:n)` — opens
        no block and has no `end`. It is only ever written inside `[` or `(`, so an opener seen at
        nonzero bracket depth is not pushed.

    Returns [] when the source does not balance, so an unreadable candidate falls back to
    `unknown-julia` rather than being guessed at.
    """
    regions: list[tuple[int, int, str]] = []
    stack: list[tuple[str, int, str]] = []   # (kind, line_index, loop_var)
    bracket = 0
    for idx, src in enumerate(lines):
        for m in _JULIA_BLOCK_TOKEN.finditer(src):
            tok = m.group(0)
            if tok in ("[", "("):
                bracket += 1
            elif tok in ("]", ")"):
                bracket = max(0, bracket - 1)
            elif tok == "end":
                if bracket:
                    continue                     # an index, not a terminator
                if not stack:
                    return []                    # unbalanced — refuse to guess
                kind, start, var = stack.pop()
                if kind in ("for", "while"):
                    regions.append((start, idx + 1, var))
            elif bracket:
                continue                         # a comprehension/generator: no block, no `end`
            elif tok.startswith("abstract") or tok.startswith("primitive"):
                stack.append(("type", idx, ""))
            else:
                var = ""
                if tok == "for":
                    hit = re.search(r"\bfor\s+([A-Za-z_]\w*)", src[m.start():])
                    var = hit.group(1) if hit else ""
                stack.append((tok, idx, var))
    return regions if not stack else []


# In-place mutation is how Julia advances state, and it has NO python analogue: `sim_step!(sim)`
# mutates and never appears on an assignment's left-hand side. Most WaterLily candidates call
# `sim_step!` and `Simulation(`, so a recurrence rule ported literally from the python AST (which only knows `u = f(u)`) would call essentially every WaterLily solver
# `persistence` — strictly worse than the honest `unknown-julia` it replaces.
#
# The denylist is what keeps that from over-firing: julia's container and IO mutators are spelled the
# same way, and `push!(values, x)` inside a loop is ubiquitous in `fit` helpers.
_JULIA_NONSTATE_BANGS = frozenset({
    "push!", "pushfirst!", "pop!", "popat!", "popfirst!", "append!", "prepend!", "insert!",
    "splice!", "delete!", "deleteat!", "empty!", "resize!", "sizehint!", "keepat!",
    "sort!", "reverse!", "unique!", "shuffle!", "permute!", "union!", "intersect!", "setdiff!",
    "symdiff!", "merge!", "close!", "flush!", "fill!", "zero!", "seek!", "write!", "print!",
    "println!", "throw!", "error!", "gc!", "lock!", "unlock!", "put!", "take!", "notify!",
})
_JULIA_BANG_CALL = re.compile(r"\b([A-Za-z_]\w*!)\s*\(")

# `u = u + dt*f(u)`, `u += …`, `u .= u .+ …`, `@. u += …` — a BARE NAME advanced from itself. The
# `.` forms are julia's broadcast equivalents and mean the same thing here.
_JULIA_NAME_ASSIGN = re.compile(r"^\s*(?:@[\w.]+\s+)?([A-Za-z_]\w*)\s*(\.?[-+*/\\^%]?=)(?!=)(.*)$")
# `state[:, :, 4] .*= c`, `q[i, j] = q[i, j] + …` — a subscripted self-update. Counted ONLY when the
# subscript does not mention the loop variable: `out[k, …] = <observed frame>` is writing a fresh
# OUTPUT slot (persistence/replay), while `state[:, :, 4] .*= c` is advancing carried state. That
# distinction is what separates the two hand-read TRL candidates that differ by nothing else.
_JULIA_INDEX_ASSIGN = re.compile(
    r"^\s*(?:@[\w.]+\s+)?([A-Za-z_]\w*)\s*\[([^\]]*)\]\s*(\.?[-+*/\\^%]?=)(?!=)(.*)$"
)


def _julia_line_is_recurrence(src: str, loop_var: str) -> bool:
    """Does ONE stripped line advance state from itself?"""
    for call in _JULIA_BANG_CALL.finditer(src):
        if call.group(1) not in _JULIA_NONSTATE_BANGS:
            return True
    hit = _JULIA_NAME_ASSIGN.match(src)
    if hit:
        name, op, rhs = hit.group(1), hit.group(2), hit.group(3)
        if name not in _JULIA_BLOCK_OPENERS:
            if op not in ("=", ".="):
                return True                                   # u += … is always self-referential
            if re.search(rf"\b{re.escape(name)}\b", rhs):
                return True                                   # u = u + …  /  u .= u .+ …
    hit = _JULIA_INDEX_ASSIGN.match(src)
    if hit:
        name, index, op, rhs = hit.group(1), hit.group(2), hit.group(3), hit.group(4)
        indexes_loop = bool(loop_var and re.search(rf"\b{re.escape(loop_var)}\b", index))
        if not indexes_loop:
            if op not in ("=", ".="):
                return True
            if re.search(rf"\b{re.escape(name)}\b", rhs):
                return True
    return False


_JULIA_BARE_TARGET = re.compile(r"^\s*(?:@[\w.]+\s+)?([A-Za-z_]\w*)\s*(?:\.?[-+*/\\^%]?)=(?!=)")
_JULIA_WORD = re.compile(r"\b[A-Za-z_]\w*\b")


def _julia_loop_carries_state(body: Sequence[str]) -> bool:
    """A LOOP-CARRIED variable: one READ on some line and re-assigned on that line or a LATER one.

    The rotating-buffer idiom that no single-statement test can see:

        x2 = 2r·cos(φ)·x1 - r²·x0     # reads x1, x0
        x0 = x1                        # …then rotates them
        x1 = x2

    No statement here assigns a name from ITSELF, yet the loop plainly advances state across
    iterations — this is the AR(2) per cell that a dynamics gate alone admits as an
    acoustic solver. The python reader counts the same form (`_loop_carries_state`), following the
    dependence through the iteration's assignments.

    The read-BEFORE-or-AT the assignment ordering is what keeps a per-iteration TEMPORARY out:

        decay = exp(-k·dt/t_cool)      # assigned first…
        traj[k,:,:,4] .= p0 .* decay   # …then read. Nothing is carried between iterations.
    """
    assigned: dict[str, int] = {}
    for i, line in enumerate(body):
        hit = _JULIA_BARE_TARGET.match(line)
        if hit and hit.group(1) not in _JULIA_BLOCK_OPENERS:
            assigned.setdefault(hit.group(1), i)
    if not assigned:
        return False
    last_assign = {name: max(i for i, line in enumerate(body)
                             if (m := _JULIA_BARE_TARGET.match(line)) and m.group(1) == name)
                   for name in assigned}
    for i, line in enumerate(body):
        target = _JULIA_BARE_TARGET.match(line)
        target_name = target.group(1) if target else None
        rhs = line.split("=", 1)[1] if target else line
        for word in _JULIA_WORD.findall(rhs):
            if word == target_name:
                continue                       # the self-referential case, handled per-statement
            if word in assigned and last_assign[word] >= i:
                return True
    return False


def _julia_has_recurrence(lines: Sequence[str]) -> bool:
    """Any `for`/`while` region whose body advances a state variable — by self-assignment, by
    in-place mutation, or through a loop-carried rotation."""
    for start, stop, var in _julia_loop_regions(lines):
        body = lines[start:stop]
        for line in body:
            if _julia_line_is_recurrence(line, var):
                return True
        if _julia_loop_carries_state(body):
            return True
    return False


def _julia_is_readable(lines: Sequence[str]) -> bool:
    """Whether the block structure balances well enough to trust a NEGATIVE verdict.

    A `persistence` verdict asserts "there is no time recurrence anywhere here", which is only honest
    if the whole source was actually walked. An unbalanced read — a truncated candidate, an unusual
    construct the token walk mishandles — must fall back to `unknown-julia` instead. This is the
    guard that keeps a parser bug from turning into a gate that rejects real solvers.
    """
    joined = "\n".join(lines)
    if not joined.strip():
        return False
    if not re.search(r"\bfunction\b|\bend\b|=", joined):
        return False
    if re.search(r"\b(for|while)\b", joined):
        return bool(_julia_loop_regions(lines))
    return True


# ── the subscript reader: neighbour arithmetic in ANY slot, time axis excluded by ARRAY ────────────
#
# `A[…]` for a plain name `A` (a type constructor like `Float64[]` reads the same way and simply has
# no offsets in it). Bracket-literal `[1, 2, 3]` and comprehensions have no name in front and are
# never read as subscripts.
_JULIA_SUBSCRIPT_OPEN = re.compile(r"([A-Za-z_]\w*!?)\s*\[")
# `i+1`, `j - 1`, `nt-2` — an identifier offset by an integer literal, ANYWHERE in the slot, so a
# clamped or wrapped index (`clamp(i+1, 1, nx)`) is read too.
_JULIA_SLOT_OFFSET = re.compile(r"\b\w+\s*[+-]\s*\d+")
_JULIA_SLOT_END_OFFSET = re.compile(r"\bend\s*[+-]")
_JULIA_SLOT_SHIFTED_SLICE = re.compile(r"\b\d+\s*:\s*end\b")

# WHICH ARRAYS CARRY A TIME AXIS IN SLOT 1. The framework's observed window is `[T, LX, LY, F]`, so
# `w[t+1, i, j, c]` is a frame read, not a neighbour — but `state[i+1, j, c]` on a `[LX, LY, F]` field
# is the identical SHAPE and is a genuine stencil. Slot position alone cannot separate them; the array
# can. These three bindings are how a candidate gets hold of a time-major array, and nothing else in
# the contract hands one out:
_JULIA_ROLLOUT_WINDOW_PARAM = re.compile(r"\bfunction\s+rollout\s*\(\s*([A-Za-z_]\w*)")
_JULIA_SPLIT_FIELD_BIND = re.compile(
    r"^\s*(?:const\s+|local\s+|global\s+)*([A-Za-z_]\w*)\s*=(?!=)[^\n]*\[\s*\"data_(?:in|out)\"\s*\]"
)
# An output trajectory buffer: `out = zeros(Float64, n_steps, lx, ly)`. n_steps must be the FIRST
# dimension (after an optional element type) — an array whose LAST axis is time is not time-major.
_JULIA_TRAJECTORY_ALLOC = re.compile(
    r"^\s*(?:const\s+|local\s+)*([A-Za-z_]\w*)\s*=(?!=)\s*"
    r"(?:zeros|ones|fill|similar|rand|randn|Array\{[^}]*\}|Matrix\{[^}]*\})\s*"
    r"\(\s*(?:[A-Za-z_][\w{}.]*\s*,\s*)?n_?steps\b",
    re.IGNORECASE,
)
_JULIA_ASSIGNMENT = re.compile(r"^\s*(?:const\s+|local\s+|global\s+)*([A-Za-z_]\w*)\s*=(?!=)\s*(.*)$")
# CONCATENATION CARRIES THE TIME AXIS INTO A NEW NAME. `sequence = cat(data_in, data_out; dims=1)` is
# the standard "stitch the observed window back together for fitting" move, and it defeated the three
# bindings above: `sequence` was recognised as nothing, so its slot-1 TIME reads
# (`sequence[t - 1, :, :, f]`) were counted as SPATIAL coupling and a pure per-cell temporal AR(2)
# read `genuine`.
#
# The `dims` argument is deliberately NOT inspected, and the rule is correct at every value of it:
# `vcat` / `cat(…; dims=1)` EXTEND the leading axis, and `hcat` / `cat(…; dims≥2)` leave it untouched.
# Either way slot 1 of the result is the same axis as slot 1 of the time-major operand, which is the
# only thing this set is consulted for. Reading `dims` would leave a hole at `dims=4` for no gain.
_JULIA_CONCAT_CALL = re.compile(r"\b(?:cat|vcat|hcat)\s*\(")


def _julia_concat_operands(rhs: str) -> set[str]:
    """Every identifier inside a `cat` / `vcat` / `hcat` argument list in `rhs`.

    Depth-aware over the call's own parentheses so a nested `cat(Array(data_in), data_out; dims=1)`
    is read whole. Identifiers that are not operands (the wrapping call names, the `dims` keyword)
    are collected too — they can only ADD names to the time-major set, i.e. only ever suppress a
    coupling signal, which is the same safe side the rest of this reader errs on.
    """
    names: set[str] = set()
    for match in _JULIA_CONCAT_CALL.finditer(rhs):
        index, depth = match.end(), 1
        while index < len(rhs) and depth:
            char = rhs[index]
            if char in "([{":
                depth += 1
            elif char in ")]}":
                depth -= 1
            index += 1
        if depth:
            continue                                   # unbalanced — refuse to read this call
        names.update(re.findall(r"[A-Za-z_]\w*", rhs[match.end() : index - 1]))
    return names


# WHICH ARRAYS ARE KNOWN TO HAVE NO TIME AXIS — the positive half of the same question, as
# defence in depth behind the concatenation rule above. An offset in slot 1 is a
# neighbour only if slot 1 is a SPATIAL axis; on any array the reader does not recognise, slot 1 is
# simply unknown, and inventing coupling out of an unknown array is the direction that corrupts
# selection (a false `genuine` is admitted as a carrier, while a false `julia-decoupled` merely
# delays admission). Two structural bindings establish that an array's leading axis is spatial:
#
#   1. an allocation that is NOT a trajectory buffer — `state = zeros(Float64, lx, ly, nf)`;
#   2. a binding from a SLICE that fixes the leading axis — `u = Float64.(w[end, :, :, 1])`,
#      `current = @view sequence[t, :, :, :]` — which drops that axis from the result.
#
# Offsets in slots 2+ are untouched by all of this: they were never ambiguous.
_JULIA_ALLOC_BIND = re.compile(
    r"^\s*(?:const\s+|local\s+|global\s+)*([A-Za-z_]\w*)\s*=(?!=)\s*(?:@\w+\s+)?"
    r"(?:zeros|ones|fill|similar|rand|randn|"
    r"Array\{[^}]*\}|Matrix\{[^}]*\}|Vector\{[^}]*\})\s*\(",
    re.IGNORECASE,
)

# A PRECOMPUTED PERIODIC-NEIGHBOUR INDEX — `ip = i == nx ? 1 : i + 1`, `jm = mod1(j - 1, ny)`. The
# subscript that uses it (`u[ip, j, 1]`, `residual[t, i, jp, 1]`) then carries NO arithmetic and the
# slot reader sees nothing, which is the same blindness `_JULIA_SPATIAL_COUPLING`'s `mod1` entry
# already patches for one spelling. This reads the OTHER spelling, the wrapping ternary, and it is
# what some acoustic solvers actually couple through: their
# only bracket arithmetic is a TIME read, so with slot 1 correctly declining to speak for an unknown
# array, the precomputed index is the only genuine evidence left in the source.
#
# The wrap is REQUIRED, not optional: a bare `t2 = t - 1` is a time index and matching it would put
# the frame-read class straight back in. `?` (the ternary), `mod1`/`mod`, `clamp`, `min`/`max` are the
# forms the corpus uses to keep a neighbour inside the grid.
_JULIA_NEIGHBOUR_INDEX_WRAP = re.compile(r"\?|\bmod1?\s*\(|\bclamp\s*\(|\bmin\s*\(|\bmax\s*\(")


def _julia_neighbour_index_names(lines: Sequence[str]) -> frozenset[str]:
    """Scalar names bound to a WRAPPED ±integer of another index — see above."""
    names: set[str] = set()
    for line in lines:
        hit = _JULIA_ASSIGNMENT.match(line)
        if not hit:
            continue
        rhs = hit.group(2)
        # A neighbour index is computed from SCALARS. A right-hand side that indexes an array is
        # something else wearing the same shape — `previous = n_time >= 2 ? … w[n_time - 1, …] : …`
        # carries both a wrap and an offset and binds a whole FIELD, not an index.
        if "[" in rhs:
            continue
        if _JULIA_SLOT_OFFSET.search(rhs) and _JULIA_NEIGHBOUR_INDEX_WRAP.search(rhs):
            names.add(hit.group(1))
    return frozenset(names)


def _julia_time_major_arrays(lines: Sequence[str], raw_lines: Sequence[str] = ()) -> frozenset[str]:
    """Names that hold a TIME-FIRST array in this source.

    Matched by NAME over the whole source rather than per scope: a candidate that hands its window to
    a helper keeps the parameter name (`_window_blend(initial_window, …)`), and a scope-accurate read
    would need a parser this module deliberately does not have. The cost of the approximation is a
    name collision, which can only ever SUPPRESS a coupling signal — never invent one — so it lands on
    the same safe side as `unknown-julia`.

    `raw_lines` is the UNSTRIPPED source, line-aligned with `lines`. The train-split binding
    `data_in = sample["data_in"]` is only visible there, because `_strip_julia_source` removes string
    literals and leaves `sample[]`. It is read from the raw line ONLY when the stripped line at the
    same index still assigns the same name, so a commented-out or docstringed binding — whose stripped
    line is empty — contributes nothing.
    """
    joined = "\n".join(lines)
    names = {m.group(1) for m in _JULIA_ROLLOUT_WINDOW_PARAM.finditer(joined)}
    for line in lines:
        hit = _JULIA_TRAJECTORY_ALLOC.match(line)
        if hit:
            names.add(hit.group(1))
    for index, raw in enumerate(raw_lines):
        hit = _JULIA_SPLIT_FIELD_BIND.match(raw)
        if not hit or index >= len(lines):
            continue
        stripped = _JULIA_ASSIGNMENT.match(lines[index])
        if stripped and stripped.group(1) == hit.group(1):
            names.add(hit.group(1))
    # Whole-array rebinding only — `u = copy(w)`, `x = Float64.(w)`, `v = w`. A SLICE of the window
    # (`Float64.(w[end, :, :, 1])`) drops the time axis and must NOT propagate, which is why the alias
    # forms are matched exactly rather than by "mentions the window somewhere".
    for _ in range(4):
        grew = False
        for line in lines:
            hit = _JULIA_ASSIGNMENT.match(line)
            if not hit or hit.group(1) in names:
                continue
            rhs = hit.group(2).strip().rstrip(";").strip()
            # A CONCATENATION of anything time-major is still time-major in slot 1 (see
            # `_JULIA_CONCAT_CALL`). Checked before the alias forms because it is the shape that
            # produced the measured false positive.
            if _julia_concat_operands(rhs) & names:
                names.add(hit.group(1))
                grew = True
                continue
            for src_name in tuple(names):
                if rhs == src_name or re.fullmatch(
                    rf"[A-Za-z_][\w.{{}}]*\.?\(\s*{re.escape(src_name)}\s*\)", rhs
                ):
                    names.add(hit.group(1))
                    grew = True
                    break
        if not grew:
            break
    return frozenset(names)


def _julia_spatial_arrays(lines: Sequence[str], time_major: frozenset[str]) -> frozenset[str]:
    """Names whose LEADING axis is known to be spatial — see `_JULIA_ALLOC_BIND` for the two rules.

    `time_major` wins every collision: `buf = similar(w)` is an allocation *and* an alias of the
    window, and the window's axis order is the stronger evidence.
    """
    names: set[str] = set()
    for line in lines:
        hit = _JULIA_ASSIGNMENT.match(line)
        if not hit or hit.group(1) in time_major:
            continue
        name, rhs = hit.group(1), hit.group(2).strip()
        if _JULIA_ALLOC_BIND.match(line) and not _JULIA_TRAJECTORY_ALLOC.match(line):
            names.add(name)
            continue
        for _, slots in _julia_subscript_slots(rhs):
            leading = slots[0].strip()
            # A leading axis that is INDEXED (not `:`) is dropped from the result, so what is left
            # starts at the next axis. The `:` elsewhere is what makes this a slice of an array
            # rather than a read of one scalar element.
            if len(slots) >= 2 and leading not in ("", ":") and ":" in "".join(slots[1:]):
                names.add(name)
                break
    # Concatenation propagates here for the same reason it does on the time-major side: `vcat` /
    # `cat(…; dims=1)` extend the leading axis and `hcat` / `cat(…; dims≥2)` leave it untouched, so a
    # concatenation of SPATIAL fields is spatial in slot 1 too. `time_major` still wins any collision.
    for _ in range(4):
        grew = False
        for line in lines:
            hit = _JULIA_ASSIGNMENT.match(line)
            if not hit or hit.group(1) in names or hit.group(1) in time_major:
                continue
            operands = _julia_concat_operands(hit.group(2))
            if operands & names and not operands & set(time_major):
                names.add(hit.group(1))
                grew = True
        if not grew:
            break
    return frozenset(names - set(time_major))


def _julia_subscript_slots(src: str) -> list[tuple[str, list[str]]]:
    """Every `name[…]` subscript as `(name, [slot, …])`, split on TOP-LEVEL commas.

    Depth-aware so `a[clamp(i+1, 1, nx), j]` is two slots, not four. A nested subscript is reported
    again under its own name by the same scan, so its offsets are never lost to the outer array's
    time-axis exclusion. An unbalanced bracket yields nothing for that subscript.
    """
    out: list[tuple[str, list[str]]] = []
    n = len(src)
    for m in _JULIA_SUBSCRIPT_OPEN.finditer(src):
        i = m.end()
        depth = 1
        slots: list[str] = []
        cur: list[str] = []
        while i < n and depth:
            c = src[i]
            if c in "([{":
                depth += 1
                cur.append(c)
            elif c in ")]}":
                depth -= 1
                if depth:
                    cur.append(c)
            elif c == "," and depth == 1:
                slots.append("".join(cur))
                cur = []
            else:
                cur.append(c)
            i += 1
        if depth:
            continue                                   # unbalanced — refuse to read this subscript
        slots.append("".join(cur))
        out.append((m.group(1), slots))
    return out


def _julia_subscript_coupling(lines: Sequence[str], raw_lines: Sequence[str] = ()) -> bool:
    """Neighbour arithmetic in ANY slot of ANY subscript, with the time axis excluded by array.

    WHY EVERY SLOT. A read that matches
    `\\[\\s*\\w+\\s*[+-]\\s*\\d+` — anchored to the FIRST slot — and then dropped any first-slot offset
    on a 3-or-more-slot subscript as a frame index, misses the two commonest julia layouts: `state[i, j+1]` and `state[i, j+1, c]` never matched at all, and
    `state[i+1, j, c]` matches and is thrown away as "time". A textbook centred-difference acoustics
    solver (`div_v`/`grad_p` on `state[i±1, j, c]` and `state[i, j±1, c]`, integrated with `Tsit5`)
    would read `julia-decoupled`, which is `codeGenuine = 0`, which is `passesDynamicsGate == false` under
    the dynamics gate — a genuine solver silently dropped as a selection carrier.

    WHAT THE FIRST-SLOT GUARD PROTECTS, AND HOW IT IS KEPT. `w[t+1, i, j, c]` really is a frame read, not a
    neighbour; without the guard a per-cell complex rotation that merely reads the next input frame to
    estimate its phase would be promoted to `genuine`. Slot position cannot separate that from
    `state[i+1, j, c]` — the two subscripts have the same shape. The ARRAY separates them, so the
    exclusion is scoped by ARRAY (`_julia_time_major_arrays`) and applies at any slot count.

    AND SCOPED BY THE POSITIVE HALF. Reading the exclusion as "slot 1 counts unless the array is known
    time-major" would make an UNRECOGNISED array's slot 1 count as spatial, so that
    `sequence = cat(data_in, data_out; dims=1)` turns a per-cell temporal AR(2) into `genuine`. A
    slot-1 offset counts only on an array whose leading axis is known to be SPATIAL
    (`_julia_spatial_arrays`); on an unknown array it is unknown, and this reader declines to invent
    coupling out of it. Slots 2+ are untouched — they were never ambiguous — and every genuine solver
    in the measured corpus couples through a slot-2+ offset, a recognised allocation/slice, or the
    operator vocabulary. Everything else about the bracket forms is unchanged on purpose:
      - an `end±` neighbour still needs a multi-axis subscript (`u[end-1]` alone is a frame index), and
        is still read without the time-major exclusion, exactly as before;
      - a shifted slice (`u[2:end]`) still counts unconditionally, now in any slot rather than only
        the first.
    """
    time_major = _julia_time_major_arrays(lines, raw_lines)
    spatial = _julia_spatial_arrays(lines, time_major)
    neighbour_indices = _julia_neighbour_index_names(lines)
    for name, slots in _julia_subscript_slots("\n".join(lines)):
        for position, slot in enumerate(slots, start=1):
            if _JULIA_SLOT_SHIFTED_SLICE.search(slot):
                return True
            if _JULIA_SLOT_END_OFFSET.search(slot):
                if len(slots) >= 2:
                    return True
                # A lone `u[end-1]` is the second-newest FRAME. Drop the `end±` so the same text is
                # not re-read below as a plain offset, and keep whatever else the slot holds.
                slot = _JULIA_SLOT_END_OFFSET.sub(" ", slot)
            if not _JULIA_SLOT_OFFSET.search(slot) and slot.strip() not in neighbour_indices:
                continue
            if position == 1 and name not in spatial:
                # Slot 1 is a frame index on a time-major array and UNKNOWN on anything else. An
                # unknown leading axis is not evidence of a neighbour: see `_JULIA_ALLOC_BIND`.
                continue
            return True
    return False


def _julia_has_spatial_coupling(src: str, raw: str | None = None) -> bool:
    """Whether the julia source shows ANY spatial-neighbour coupling idiom.

    `src` is the STRIPPED source (no comments, no string literals); `raw` is the original text, used
    only to recover the train-split binding that stripping erases (see `_julia_time_major_arrays`).

    Two independent halves, OR-ed: a NAMED operator (`_JULIA_SPATIAL_COUPLING` — `circshift`, `lap*`,
    `advect*`, an FFT, …) or neighbour arithmetic in an array subscript (`_julia_subscript_coupling`).
    A solver needs only one of them: a semi-Lagrangian advection whose neighbour indices are
    precomputed (`i1 = i0 == nx ? 1 : i0 + 1`) has no subscript arithmetic and is visible only by
    name, while a hand-rolled stencil on `state[i, j+1, c]` names no operator at all.
    """
    lines = src.split("\n")
    raw_lines = (raw if raw is not None else src).split("\n")
    return bool(_JULIA_SPATIAL_COUPLING.search(src)) or _julia_subscript_coupling(lines, raw_lines)


def _classify_julia(src: str) -> str:
    """Julia source → `genuine` | `persistence` | `julia-decoupled` | `unknown-julia`.

    THE SAME DISCRIMINATOR THE PYTHON AST USES, on the same AND-condition: a time-recurrence loop
    (state advanced from itself) AND a spatial operator.

      recurrence ∧ coupling  → `genuine`
      recurrence ∧ ¬coupling → `julia-decoupled` (the per-cell AR(2) class: state advances,
                               but only per-cell — a strictly more informative label than python's
                               `persistence`, and it already maps to the same `codeGenuine = 0`)
      ¬recurrence            → `persistence`
      unreadable / empty     → `unknown-julia`

    STILL CONSERVATIVE AT THE EDGES, on purpose. A wrong `unknown-julia` costs nothing (the gate
    falls back to dp-only, which is the pre-existing behaviour), while a wrong `persistence` would
    make the dynamics gate REJECT a real solver. So a source whose block structure does not
    balance — a truncated candidate, a multi-line docstring containing a bare `end` — is never called
    `persistence`; it stays undecidable.
    """
    lines = _strip_julia_source(src)
    if not _julia_is_readable(lines):
        return UNKNOWN_JULIA
    if not _julia_has_recurrence(lines):
        return PERSISTENCE
    # Coupling is read on the STRIPPED source, not the raw text. A candidate that explains its scheme
    # in a header comment — "z(t + Δt) = z(t)·exp(i·ω·Δt)", "Δθ = angle(Σ conj(z_t)·z_{t+1})" — was
    # otherwise credited with spatial coupling for its PROSE while its code coupled nothing: a
    # per-cell rotation was promoted from `julia-decoupled` to `genuine`, i.e. the gate stopped
    # rejecting exactly the cheat class this label exists to catch. Same failure the `hasRecipe`
    # vocabulary had to be anchored against.
    return GENUINE if _julia_has_spatial_coupling("\n".join(lines), src) else JULIA_DECOUPLED


def _names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _is_recurrence_stmt(stmt: ast.stmt) -> bool:
    """A single statement that advances a STATE variable from itself: `u = <expr with u>` or `u += ...`.
    Subscript targets (`out[k] = out[k-1]`) do NOT count — a shifted-array copy is replay, not state
    evolution — so this fires only on a Name reassigned from an expression that references it."""
    if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
        return True  # u += dt*f(u) — always self-referential
    if isinstance(stmt, ast.Assign):
        targets = {t.id for t in stmt.targets if isinstance(t, ast.Name)}
        if targets and (targets & _names_in(stmt.value)):
            return True  # u = u + dt*f  /  state = step(state)
    return False


# ── the python time-step reader: state carried by a subscript update or through a temporary ─────────
#
# `_is_recurrence_stmt` sees only a NAME advanced from itself (`u = u + …`, `u += …`). Two common
# python spellings of a time step carry state without one:
#
#     p[1:-1] -= h * K * div          # an in-place update of a carried array (subscript target)
#
#     pnext = p + dt * v + …          # a step through a temporary …
#     p = pnext                       # … then a rotation (`state = moved`, `x = np.clip(moved, …)`)
#
# These are the two forms the julia reader already counts (`_JULIA_INDEX_ASSIGN` and
# `_julia_loop_carries_state`). They are counted here only inside a TIME-STEPPING loop: a `while`
# loop or a `for` over `range` / `np.arange` (optionally wrapped in `enumerate`, `reversed`, `zip`).
# A `for` over a container (`for sample in train`, `for frame in frames`) walks observed data; a
# variable carried across it (`prev = frame`) is an estimate of the input, never state the candidate
# advances.

_PY_TIME_LOOP_ITERS = frozenset({"range", "arange", "linspace"})
_PY_ITER_WRAPPERS = frozenset({"enumerate", "reversed", "zip", "tqdm", "list", "tuple"})


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        f = node.func
        return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
    return ""


def _is_time_loop(loop: ast.AST) -> bool:
    if isinstance(loop, ast.While):
        return True
    if not isinstance(loop, ast.For):
        return False
    it = loop.iter
    while _call_name(it) in _PY_ITER_WRAPPERS and isinstance(it, ast.Call) and it.args:
        it = it.args[0]
    return _call_name(it) in _PY_TIME_LOOP_ITERS


def _own_nodes(stmt: ast.stmt):
    """The expression nodes a statement owns: its targets, value, test or iterator, never the
    statements of a nested body (each of those is visited as a statement of its own)."""
    stack = [c for c in ast.iter_child_nodes(stmt) if not isinstance(c, ast.stmt)]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(c for c in ast.iter_child_nodes(node) if not isinstance(c, ast.stmt))


def _loop_statements(loop: ast.AST) -> list[ast.stmt]:
    """Every statement inside a loop body (nested blocks included, nested `def`/`class` bodies
    excluded), in source order."""
    out: list[ast.stmt] = []
    stack = list(getattr(loop, "body", [])) + list(getattr(loop, "orelse", []))
    while stack:
        st = stack.pop()
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(st)
        for field in ("body", "orelse", "finalbody"):
            stack.extend(getattr(st, field, []) or [])
        for handler in getattr(st, "handlers", []) or []:
            stack.extend(handler.body)                   # `except` blocks
    return sorted(out, key=lambda st: (st.lineno, st.col_offset))


def _bound_names(stmt: ast.stmt) -> set[str]:
    """Names a statement BINDS (plain and tuple targets; augmented targets)."""
    if isinstance(stmt, ast.Assign):
        targets = list(stmt.targets)
    elif isinstance(stmt, (ast.AugAssign, ast.AnnAssign)):
        targets = [stmt.target]
    else:
        return set()
    return set().union(*(_bound_names_of(t) for t in targets))


def _subscript_base(node: ast.AST) -> ast.AST:
    while isinstance(node, ast.Subscript):
        node = node.value
    return node


def _value_reads(stmt: ast.stmt) -> set[str]:
    """Names the VALUE a statement binds is computed from (data flow only: the test of an `if` or a
    `while` decides whether the statement runs, not what it computes)."""
    if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
        reads = {n.id for n in ast.walk(stmt.value) if isinstance(n, ast.Name)}
    elif isinstance(stmt, ast.AugAssign):
        reads = {n.id for n in ast.walk(stmt.value) if isinstance(n, ast.Name)}
        reads |= {n.id for n in ast.walk(stmt.target) if isinstance(n, ast.Name)}
    else:
        return set()
    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
    for t in targets:
        if isinstance(t, ast.Subscript):                 # `a[i] = …` keeps the rest of `a`
            reads |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
    return reads


def _loop_carries_state(stmts: Sequence[ast.stmt]) -> bool:
    """A name whose value at the END of an iteration is computed from its value at the START: the
    step goes through a temporary (`pnext = f(p)` … `p = pnext`; `moved = shift(state)` …
    `state = moved`; `u_prev, u = u, u_new`). The same loop-carried rotation `_julia_loop_carries_state`
    reads, with the dependence followed through the iteration's assignments, so a running maximum
    (`if score > best: best = score`) or a per-iteration temporary carries nothing."""
    deps: dict[str, set[str]] = {}
    rebound: set[str] = set()
    for st in stmts:
        if not isinstance(st, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            continue
        flow: set[str] = set()
        for name in _value_reads(st):
            flow |= deps.get(name, {name})
        targets = st.targets if isinstance(st, ast.Assign) else [st.target]
        for t in targets:
            base = _subscript_base(t)
            if isinstance(base, ast.Name) and base is not t:
                deps[base.id] = deps.get(base.id, {base.id}) | flow        # partial update
                continue
            for name in _bound_names_of(t):
                deps[name] = set(flow)
                rebound.add(name)
    return any(name in deps[name] for name in rebound)


def _bound_names_of(target: ast.AST) -> set[str]:
    names: set[str] = set()
    stack = [target]
    while stack:
        n = stack.pop()
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, (ast.Tuple, ast.List)):
            stack.extend(n.elts)
        elif isinstance(n, ast.Starred):
            stack.append(n.value)
    return names


def _subscript_updates_carried_array(stmts: Sequence[ast.stmt], loop_vars: set[str]) -> bool:
    """`u[1:-1] -= …` / `u[1:-1, 1:-1] = u[1:-1, 1:-1] + …` on an array the iteration did not bind
    before this statement. The subscript must not name an enclosing loop variable: `out[k] = …` and
    `out[k] = out[k - 1]` write a fresh output slot (replay), not carried state. The same reading
    as `_JULIA_INDEX_ASSIGN`."""
    bound_so_far: set[str] = set()
    for st in stmts:
        targets: list[ast.AST] = []
        if isinstance(st, ast.AugAssign):
            targets = [st.target]
        elif isinstance(st, ast.Assign):
            targets = list(st.targets)
        for t in targets:
            if not isinstance(t, ast.Subscript):
                continue
            base = _subscript_base(t)
            if not isinstance(base, ast.Name) or base.id in bound_so_far:
                continue
            index_names = {n.id for n in ast.walk(t) if isinstance(n, ast.Name)} - {base.id}
            if index_names & loop_vars:
                continue
            # A REGION of the array (`u[1:-1]`, `state[..., 0]`); a scalar slot (`gram[0, 0] += x`,
            # `counts[c] += 1`) is an accumulator.
            if not any(isinstance(n, ast.Slice) or _is_ellipsis(n) for n in ast.walk(t.slice)):
                continue
            if isinstance(st, ast.AugAssign) or base.id in _names_in(st.value):
                return True
        bound_so_far |= _bound_names(st)
    return False


# ── the python time-step reader: a step inside a helper the loop calls ────────────────────────────────
#
# Two more spellings advance state without a statement of the time loop that the rules above read:
#
#     for frame in range(n_steps):              # the helper updates its argument in place
#         _advance(q, dq, K, c, Z, sx, sy)      #   def _advance(q, dq, …): … q[2:-2, 2:-2] += dq[2:-2, 2:-2]
#
#     def advance():                            # a closure updates the enclosing scope's arrays
#         nonlocal p
#         vx[1:, :] -= h * gx
#         p -= h * K * div
#     for k in range(n_steps):
#         advance()
#
# A call in a time-stepping loop to a function defined in the same source is read as if the
# function's body were written at the call site. It advances state when it updates in place an
# array the loop carries (a parameter bound to a carried argument, or a name of the enclosing scope)
# with an increment computed from carried arrays: `q[2:-2, 2:-2] += dq[2:-2, 2:-2]`, `p -= h * K *
# div` with `div` from `vx`, a region set from the array itself, or a `nonlocal`/`global` name rebound
# from carried state. This is narrower than the in-loop rule: an accumulator whose increment comes
# from observed frames only (`XtX += X.T @ X` in a `fit()` closure) does not count. Rebinding a
# parameter (`u = u + …` inside the helper) changes nothing the caller sees and does not count. A
# subscript that names a loop variable of the helper, or a parameter bound to a loop variable of the
# caller, addresses a slot chosen by the iteration (an output frame) and does not count.

_PY_HELPER_DEPTH = 3


def _local_functions(tree: ast.AST) -> dict[str, list[ast.AST]]:
    """Every function defined in the source (module level, nested, methods), by name."""
    out: dict[str, list[ast.AST]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.setdefault(node.name, []).append(node)
    return out


def _function_statements(fn: ast.AST) -> list[ast.stmt]:
    """The statements of a function body (nested blocks included, nested `def`/`class` bodies
    excluded), in source order."""
    return _loop_statements(fn)


def _param_names(fn: ast.AST) -> list[str]:
    a = fn.args
    return [p.arg for p in list(a.posonlyargs) + list(a.args)]


def _all_param_names(fn: ast.AST) -> set[str]:
    a = fn.args
    names = {p.arg for p in list(a.posonlyargs) + list(a.args) + list(a.kwonlyargs)}
    names |= {p.arg for p in (a.vararg, a.kwarg) if p is not None}
    return names


def _declared_outer(fn: ast.AST) -> set[str]:
    """Names a function declares `nonlocal` or `global`."""
    names: set[str] = set()
    for st in _function_statements(fn):
        if isinstance(st, (ast.Nonlocal, ast.Global)):
            names.update(st.names)
    return names


def _locally_bound(fn: ast.AST) -> set[str]:
    """Names a function binds itself (parameters, assignment targets, loop and `with` targets)."""
    names = _all_param_names(fn)
    for st in _function_statements(fn):
        names |= _bound_names(st)
        if isinstance(st, (ast.For, ast.AsyncFor)):
            names |= _bound_names_of(st.target)
        elif isinstance(st, (ast.With, ast.AsyncWith)):
            for item in st.items:
                if item.optional_vars is not None:
                    names |= _bound_names_of(item.optional_vars)
    return names - _declared_outer(fn)


def _increment(value: ast.AST, name: str) -> ast.AST:
    """The part of `name = value` added to the old value: `e` of `u = u + e`, `u = e + u` or
    `u = u - e`; the whole value otherwise (`u = step(u)`)."""
    if isinstance(value, ast.BinOp) and isinstance(value.op, (ast.Add, ast.Sub)):
        if isinstance(value.left, ast.Name) and value.left.id == name:
            return value.right
        if isinstance(value.op, ast.Add) and isinstance(value.right, ast.Name) and value.right.id == name:
            return value.left
    return value


def _helper_updates_in_place(fn: ast.AST, carried: set[str], slot_names: set[str],
                             functions: dict[str, list[ast.AST]], depth: int) -> bool:
    """Whether `fn` advances one of `carried` (its names for the caller's carried arrays): an
    in-place update whose increment is computed from a carried array (`p -= h * K * div` with `div`
    from `vx`; `q[2:-2] += dq[2:-2]`), a region set from the array itself (`u[1:-1] = u[1:-1] + …`),
    a `nonlocal`/`global` name rebound from carried state, or a call that passes a carried array to
    another local helper that does so. An accumulator (`XtX += X.T @ X` over observed frames) adds
    an increment computed from no carried array and does not count."""
    if not carried:
        return False
    stmts = _function_statements(fn)
    loop_vars = {n.id for st in stmts if isinstance(st, ast.For)
                 for n in ast.walk(st.target) if isinstance(n, ast.Name)}
    excluded = loop_vars | slot_names
    outer = _declared_outer(fn) & carried
    live = set(carried)                      # names that still refer to the caller's arrays
    deps: dict[str, set[str]] = {n: {n} for n in carried}

    def flow(expr: ast.AST) -> set[str]:
        out: set[str] = set()
        for n in ast.walk(expr):
            if isinstance(n, ast.Name):
                out |= deps.get(n.id, set())
        return out

    for st in stmts:
        if not isinstance(st, (ast.Assign, ast.AugAssign, ast.AnnAssign)) or st.value is None:
            continue
        aug = isinstance(st, ast.AugAssign)
        vflow = flow(st.value)
        for t in (st.targets if isinstance(st, ast.Assign) else [st.target]):
            if isinstance(t, ast.Name):
                if t.id in live and (aug or t.id in outer):
                    if flow(st.value if aug else _increment(st.value, t.id)):
                        return True
                if aug:
                    deps[t.id] = deps.get(t.id, set()) | vflow
                else:
                    deps[t.id] = set(vflow)
                    if t.id not in outer:
                        live.discard(t.id)   # a parameter rebound inside the helper
                continue
            if isinstance(t, ast.Subscript):
                base = _subscript_base(t)
                if not isinstance(base, ast.Name):
                    continue
                index_names = {n.id for n in ast.walk(t) if isinstance(n, ast.Name)} - {base.id}
                region = any(isinstance(n, ast.Slice) or _is_ellipsis(n) for n in ast.walk(t.slice))
                if base.id in live and region and not (index_names & excluded):
                    if (aug and vflow) or (not aug and base.id in vflow):
                        return True
                deps[base.id] = deps.get(base.id, set()) | vflow
                continue
            for name in _bound_names_of(t):
                deps[name] = set(vflow)
                if name not in outer:
                    live.discard(name)
    if depth >= _PY_HELPER_DEPTH:
        return False
    for st in stmts:
        for node in _own_nodes(st):
            if _helper_call_updates(node, lambda name: name in live, excluded, functions,
                                    depth + 1, caller=fn):
                return True
    return False


def _helper_call_updates(node: ast.AST, is_carried, loop_vars: set[str],
                         functions: dict[str, list[ast.AST]], depth: int,
                         caller: ast.AST | None = None) -> bool:
    """Whether `node` is a call to a local helper that updates in place an array the caller
    carries. `is_carried(name)` tells whether a caller name refers to a carried array; a
    parameter bound to a caller loop variable is a slot index inside the helper."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
        return False
    for fn in functions.get(node.func.id, []):
        if fn is caller:
            continue
        params = _param_names(fn)
        bound: set[str] = set()
        slots: set[str] = set()
        pairs = [(params[i], a) for i, a in enumerate(node.args)
                 if i < len(params) and not isinstance(a, ast.Starred)]
        pairs += [(k.arg, k.value) for k in node.keywords if k.arg]
        for param, arg in pairs:
            if not isinstance(arg, ast.Name):
                continue
            if arg.id in loop_vars:
                slots.add(param)
            elif is_carried(arg.id):
                bound.add(param)
        # Names of the enclosing scope the helper writes without binding them (a closure, a global).
        local = _locally_bound(fn)
        written = {_subscript_base(t).id for st in _function_statements(fn)
                   for t in (st.targets if isinstance(st, ast.Assign) else
                             [st.target] if isinstance(st, ast.AugAssign) else [])
                   if isinstance(_subscript_base(t), ast.Name)}
        free = {n for n in written | _declared_outer(fn) if n not in local and is_carried(n)}
        if _helper_updates_in_place(fn, bound | free, slots, functions, depth):
            return True
    return False


def _loop_calls_state_helper(stmts: Sequence[ast.stmt], loop_vars: set[str],
                             functions: dict[str, list[ast.AST]]) -> bool:
    """A call in a time-stepping loop to a local helper that updates in place an array the loop
    carries: one the iteration has not bound before the call, named by no loop variable."""
    bound_so_far: set[str] = set()
    for st in stmts:
        excluded = bound_so_far | loop_vars
        for node in _own_nodes(st):
            if _helper_call_updates(node, lambda name: name not in excluded, loop_vars, functions, 1):
                return True
        bound_so_far |= _bound_names(st)
    return False


# ── the jax time-step reader: a step inside `lax.scan`, `lax.while_loop` or `lax.fori_loop` ─────────
#
# A jax solver has no python loop: `lax.scan(step, q0, xs=None, length=n_steps)` and
# `lax.while_loop(cond, body, state)` call a body function with the carry and use what it returns as
# the next carry. The step advances state when the returned carry is computed from the carry
# parameter (`q = q + dt * rhs(q)`; `return end, t + h`). A body that hands its carry back as it
# came (`lambda c, _: (c, c)`, `return state`, `q, t = state; return q, t`) advances nothing. A
# `scan` over observed data (`xs=window`) walks the input, the jax form of a container loop, and does
# not count; `xs` absent, `None`, or a `range`/`arange` counts.

_JAX_LOOPS = {"scan": 0, "while_loop": 1, "fori_loop": 2}     # position of the body function
_JAX_CARRY = {"scan": 0, "while_loop": 0, "fori_loop": 1}     # position of the carry parameter


def _jax_loop_kind(call: ast.Call, lax_names: set[str]) -> str:
    f = call.func
    if isinstance(f, ast.Attribute) and f.attr in _JAX_LOOPS:
        v = f.value
        if (isinstance(v, ast.Name) and v.id == "lax") or (isinstance(v, ast.Attribute) and v.attr == "lax"):
            return f.attr
    if isinstance(f, ast.Name) and f.id in lax_names:
        return f.id
    return ""


def _lax_imported_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("jax.lax", "lax"):
            for alias in node.names:
                if alias.name in _JAX_LOOPS and (alias.asname or alias.name) == alias.name:
                    names.add(alias.name)
    return names


def _jax_scan_walks_time(call: ast.Call) -> bool:
    xs = call.args[2] if len(call.args) > 2 else next((k.value for k in call.keywords if k.arg == "xs"), None)
    if xs is None or (isinstance(xs, ast.Constant) and xs.value is None):
        return True
    return _call_name(xs) in _PY_TIME_LOOP_ITERS


def _carry_advanced(fn: ast.AST, carry: str, kind: str) -> bool:
    """Whether the carry a body returns is computed from its carry parameter (data flow; a value
    copied or unpacked from the parameter without an operation is the carry handed back)."""
    deps: dict[str, tuple[bool, bool]] = {carry: (True, True)}    # name -> (reads carry, identity)

    def info(expr: ast.AST) -> tuple[bool, bool]:
        if isinstance(expr, ast.Name):
            return deps.get(expr.id, (False, False))
        if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name) \
                and isinstance(expr.slice, ast.Constant):
            return deps.get(expr.value.id, (False, False))     # `state[0]` of the carry tuple
        reads = any(deps.get(n.id, (False, False))[0] for n in ast.walk(expr) if isinstance(n, ast.Name))
        return reads, False

    def advanced(value: ast.AST) -> bool:
        if kind == "scan" and isinstance(value, (ast.Tuple, ast.List)) and value.elts:
            value = value.elts[0]                                # `return carry, output`
        elts = value.elts if isinstance(value, (ast.Tuple, ast.List)) else [value]
        return any(r and not ident for r, ident in (info(e) for e in elts))

    if isinstance(fn, ast.Lambda):
        return advanced(fn.body)
    for st in _function_statements(fn):
        if isinstance(st, ast.Return) and st.value is not None:
            if advanced(st.value):
                return True
            continue
        if not isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)) or st.value is None:
            continue
        targets = st.targets if isinstance(st, ast.Assign) else [st.target]
        value = st.value
        for t in targets:
            if isinstance(st, ast.AugAssign):
                if isinstance(t, ast.Name):
                    deps[t.id] = (deps.get(t.id, (False, False))[0] or info(value)[0], False)
                continue
            if isinstance(t, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) \
                    and len(t.elts) == len(value.elts):
                pairs = list(zip(t.elts, value.elts))
            elif isinstance(t, (ast.Tuple, ast.List)):
                pairs = [(e, value) for e in t.elts]
            else:
                pairs = [(t, value)]
            for target, v in pairs:
                if isinstance(target, ast.Name):
                    deps[target.id] = info(v)
                elif isinstance(target, ast.Starred) and isinstance(target.value, ast.Name):
                    deps[target.value.id] = info(v)
    return False


def _jax_body(arg: ast.AST, functions: dict[str, list[ast.AST]]) -> tuple[list[ast.AST], int]:
    """The function(s) a jax loop calls, and how many leading parameters `partial` already bound."""
    if isinstance(arg, ast.Lambda):
        return [arg], 0
    if isinstance(arg, ast.Name):
        return functions.get(arg.id, []), 0
    if isinstance(arg, ast.Call) and _call_name(arg) == "partial" and arg.args:
        inner, shift = _jax_body(arg.args[0], functions)
        return inner, shift + len(arg.args) - 1
    return [], 0


def _jax_loop_advances(tree: ast.AST, functions: dict[str, list[ast.AST]]) -> bool:
    lax_names = _lax_imported_names(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        kind = _jax_loop_kind(node, lax_names)
        if not kind:
            continue
        if kind == "scan" and not _jax_scan_walks_time(node):
            continue
        pos = _JAX_LOOPS[kind]
        names = {"scan": "f", "while_loop": "body_fun", "fori_loop": "body_fun"}
        arg = node.args[pos] if len(node.args) > pos else next(
            (k.value for k in node.keywords if k.arg == names[kind]), None)
        if arg is None:
            continue
        bodies, shift = _jax_body(arg, functions)
        for fn in bodies:
            params = [p.arg for p in list(fn.args.posonlyargs) + list(fn.args.args)]
            i = _JAX_CARRY[kind] + shift
            if i < len(params) and _carry_advanced(fn, params[i], kind):
                return True
    return False


# ── the python time-step reader: a scipy ODE integrator ─────────────────────────────────────────────
#
# A method-of-lines solver hands its time loop to scipy and has no python loop of its own:
#
#     result = solve_ivp(rhs, (0.0, t_end), state0.ravel(), t_eval=times)    # rhs(t, y)
#     traj = odeint(rhs, state0.ravel(), times)                                 # rhs(y, t)
#
# The integrator advances the state by the derivative the right-hand side returns. The call is the
# time step when its right-hand side is a function of the same source (a `def`, a `lambda`, or a
# `functools.partial` of one) whose returned derivative is computed from its state parameter: `y` of
# `rhs(t, y)` for `solve_ivp`, `y` of `rhs(y, t)` for `odeint` (of `rhs(t, y)` under `tfirst=True`).
# The dependence is followed through the function's assignments, partial updates included
# (`tendency[1:] -= c * (q[1:] - q[:-1])`). A derivative that does not read the state value leaves
# the state where it started (`np.zeros_like(y)`) or adds a drift fixed in advance (a function of `t`
# alone), and does not count; the shape of the state (`zeros_like`, `.shape`, `len`) is not a read of
# its value. A call inside `fit()` fits parameters on training data and does not count. The spatial
# half of such a candidate is read without the integrator's own name (`solve_ivp` is in
# `_SPATIAL_NAMES`), so a per-cell decay integrated by `solve_ivp` stays `persistence`, as the same
# decay written as a loop does.

_ODE_INTEGRATORS = {
    # name: (position of the right-hand side, its keyword, position of the state parameter)
    "solve_ivp": (0, "fun", 1),
    "odeint": (0, "func", 0),
}
_PY_SHAPE_ATTRS = frozenset({"shape", "size", "ndim", "dtype"})
_PY_SHAPE_OF_CALLS = frozenset({"zeros_like", "empty_like", "ones_like", "full_like", "len", "shape", "size", "ndim"})


def _value_names(expr: ast.AST) -> set[str]:
    """Names whose VALUE an expression reads: the array of `zeros_like(y)`, `y.shape` or `len(y)` gives
    only a shape, so `y` is not read there (the fill value of `full_like(y, v)` is)."""
    out: set[str] = set()
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Attribute) and node.attr in _PY_SHAPE_ATTRS:
            continue
        if isinstance(node, ast.Call) and _call_name(node) in _PY_SHAPE_OF_CALLS:
            stack.extend(node.args[1:])
            stack.extend(k.value for k in node.keywords if k.arg in ("fill_value",))
            continue
        if isinstance(node, ast.Name):
            out.add(node.id)
        stack.extend(ast.iter_child_nodes(node))
    return out


def _derivative_reads_state(fn: ast.AST, state: str) -> bool:
    """Whether a right-hand side returns a derivative computed from its state parameter."""
    if isinstance(fn, ast.Lambda):
        return state in _value_names(fn.body)
    stmts = _function_statements(fn)
    reads_state = {state}
    changed = True
    while changed:                                   # follow the dependence to a fixed point
        changed = False
        for st in stmts:
            if isinstance(st, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and st.value is not None:
                if not (_value_names(st.value) & reads_state):
                    continue
                targets = st.targets if isinstance(st, ast.Assign) else [st.target]
                names: set[str] = set()
                for t in targets:
                    base = _subscript_base(t)
                    if isinstance(base, ast.Name) and base is not t:
                        names.add(base.id)          # a partial update of an array
                    else:
                        names |= _bound_names_of(t)
            elif isinstance(st, ast.For) and _value_names(st.iter) & reads_state:
                names = _bound_names_of(st.target)
            else:
                continue
            if names - reads_state:
                reads_state |= names
                changed = True
    return any(isinstance(st, ast.Return) and st.value is not None and _value_names(st.value) & reads_state
               for st in stmts)


def _ode_integrator_names(tree: ast.AST) -> dict[str, str]:
    """Local names of the scipy integrators: the plain names and `from scipy.integrate import … as`."""
    names = {name: name for name in _ODE_INTEGRATORS}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] == "integrate":
            for alias in node.names:
                if alias.name in _ODE_INTEGRATORS and alias.asname:
                    names[alias.asname] = alias.name
    return names


def _ode_integrator_advances(tree: ast.AST, functions: dict[str, list[ast.AST]]) -> bool:
    names = _ode_integrator_names(tree)
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        kind = names.get(f.id, "") if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
        if kind not in _ODE_INTEGRATORS:
            continue
        cur: ast.AST | None = parents.get(node)
        in_fit = False
        while cur is not None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)) and cur.name == "fit":
                in_fit = True
                break
            cur = parents.get(cur)
        if in_fit:
            continue
        pos, keyword, state_pos = _ODE_INTEGRATORS[kind]
        if kind == "odeint" and any(k.arg == "tfirst" and isinstance(k.value, ast.Constant) and k.value.value is True
                                    for k in node.keywords):
            state_pos = 1
        arg = node.args[pos] if len(node.args) > pos else next(
            (k.value for k in node.keywords if k.arg == keyword), None)
        if arg is None:
            continue
        bodies, shift = _jax_body(arg, functions)
        for fn in bodies:
            params = [p.arg for p in list(fn.args.posonlyargs) + list(fn.args.args)]
            i = state_pos + shift
            if i < len(params) and _derivative_reads_state(fn, params[i]):
                return True
    return False


def _has_recurrence(tree: ast.AST) -> bool:
    """Any for/while loop whose body advances a state variable: a name from itself (any loop), or,
    inside a time-stepping loop, a carried array updated in place (in the loop or in a local helper
    it calls) or a value carried through a temporary to the next iteration; or a jax structured loop
    whose body returns a carry computed from its carry."""
    functions = _local_functions(tree)
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    for node in ast.walk(tree):
        if not isinstance(node, (ast.For, ast.While)):
            continue
        if any(_is_recurrence_stmt(s) for s in ast.walk(node) if isinstance(s, ast.stmt)):
            return True
        if not _is_time_loop(node):
            continue
        # Loop variables of this loop, the loops around it and the loops inside it: a subscript that
        # names any of them addresses a slot chosen by the iteration (an output frame, a channel).
        fors = [n for n in ast.walk(node) if isinstance(n, ast.For)]
        cur: ast.AST | None = parents.get(node)
        while cur is not None:
            if isinstance(cur, ast.For):
                fors.append(cur)
            cur = parents.get(cur)
        loop_vars = {n.id for f in fors for n in ast.walk(f.target) if isinstance(n, ast.Name)}
        stmts = _loop_statements(node)
        if _subscript_updates_carried_array(stmts, loop_vars) or _loop_carries_state(stmts):
            return True
        if _loop_calls_state_helper(stmts, loop_vars, functions):
            return True
    return _jax_loop_advances(tree, functions)


# ── the python slice-difference reader ──────────────────────────────────────────────────────────────
#
# A finite-difference solver written with numpy slices names no operator at all:
#
#     gx[1:nx] = (p[1:] - p[:-1]) / dx
#     lap = u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + …
#     moved[1:] = frame[:-1]                       # a one-cell upwind translation
#     nxt[r] = (1 - a) * state[lo] + a * state[lo + 1]
#
# The coupling is two subscripts IN ONE STATEMENT that address neighbouring cells in the same slot:
# shifted slices, or offset indices of one array. This is the python counterpart of the julia
# subscript reader (`_julia_subscript_coupling`), with the same time-axis rule: slot 1 (python slot
# 0) of the observed window `[T, LX, LY, F]` is TIME, and `w[1:] - w[:-1]` is a frame difference,
# not a neighbour. A slot-0 pair therefore counts only when both arrays are known to have a SPATIAL
# leading axis (`_AxisKinds`); pairs in later slots count unless an array has time as its LAST axis
# (a DMD snapshot matrix). A full slice (`:`) and a strided or reversed slice (`::-1`) are never a
# shift (`pad[1:-1, 1:-1] = u[:, :]` embeds, it couples nothing).

_TIME, _SPACE, _TIME_LAST = "time", "space", "time-last"
_PY_SAME_SHAPE_CALLS = frozenset({
    "asarray", "array", "asanyarray", "ascontiguousarray", "copy", "astype", "squeeze",
    "float32", "float64", "maximum", "minimum", "clip", "nan_to_num", "abs", "real", "pad",
})
_PY_ALLOC_CALLS = frozenset({"zeros", "empty", "ones", "full"})
_PY_ALLOC_LIKE_CALLS = frozenset({"zeros_like", "empty_like", "ones_like", "full_like", "copy"})
_PY_JOIN_CALLS = frozenset({"concatenate", "stack", "vstack", "hstack", "dstack"})
# A transpose turns a time-major array into a time-last one. The other axis moves keep a spatial
# array spatial (every axis but the channel axis is spatial); on a time-major array the new leading
# axis is unknown. A reshape keeps a time-major array time-major (`w.reshape(T, -1)`).
_PY_TRANSPOSE_CALLS = frozenset({"transpose"})
_PY_AXIS_MOVE_CALLS = frozenset({"moveaxis", "swapaxes", "rollaxis"})
_PY_RESHAPE_CALLS = frozenset({"reshape"})


def _strip_same_shape(node: ast.AST) -> ast.AST:
    """`np.asarray(x[-1], dtype=…).copy()` → `x[-1]`: calls that keep the array's axes."""
    while isinstance(node, ast.Call) and _call_name(node) in _PY_SAME_SHAPE_CALLS:
        f = node.func
        if isinstance(f, ast.Attribute) and not node.args and f.attr in ("copy", "astype", "squeeze", "real"):
            node = f.value                                   # method form: x.copy(), x.astype(t)
        elif isinstance(f, ast.Attribute) and f.attr in ("copy", "astype") and node.args and not (
                isinstance(f.value, ast.Name) and f.value.id in ("np", "numpy")):
            node = f.value                                   # x.astype(np.float64)
        elif node.args:
            node = node.args[0]                              # function form: np.asarray(x, …)
        else:
            break
    return node


def _slots(sub: ast.Subscript) -> list[ast.AST]:
    sl = sub.slice
    return list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]


def _is_ellipsis(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is Ellipsis


class _AxisKinds:
    """Which names hold an array whose LEADING axis is time (`_TIME`) or space (`_SPACE`), or whose
    LAST axis is time (`_TIME_LAST`, a snapshot matrix `w.reshape(T, -1).T`).

    Time: the rollout window (first argument) and its whole-array aliases, a trajectory buffer
    allocated with the step count first (`np.empty((n_steps,) + shape)`), a split field
    (`sample["data_in"]`), and anything joined with one of those. Space: the static fields (fifth
    argument), an index of the leading axis (`w[-1]`, `q[-1, ..., 0]`, `frames[t]`), an allocation of
    any other shape, and a `*_like` of a spatial array. Unrecognised names are unknown.

    Names are resolved per function scope with the enclosing scopes as fallback, and a local helper's
    positional parameters take the kind of the arguments it is called with (`_step(state, dt)`), so
    a helper's stencil is read against the array that reaches it. Time wins a name bound both ways."""

    def __init__(self, tree: ast.AST):
        self.root = tree
        self.parent: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self.parent[child] = node
        self.local: dict[ast.AST, set[str]] = {}
        self.kind: dict[ast.AST, dict[str, str]] = {}
        self.step_names: set[str] = set()
        defs: dict[str, list[ast.AST]] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defs.setdefault(node.name, []).append(node)
                params = [x.arg for x in node.args.posonlyargs + node.args.args]
                self.local.setdefault(node, set()).update(params + [x.arg for x in node.args.kwonlyargs])
                if node.name == "rollout":
                    if params:
                        self._set(node, params[0], _TIME)
                    if len(params) >= 4:
                        self.step_names.add(params[3])
                    if len(params) >= 5:
                        self._set(node, params[4], _SPACE)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                self.local.setdefault(self.scope(node), set()).add(node.id)
        binds: list[tuple[ast.AST, str, ast.AST]] = []
        for node in ast.walk(tree):
            pairs: list[tuple[ast.AST, ast.AST]] = []
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, (ast.Tuple, ast.List)) and isinstance(node.value, (ast.Tuple, ast.List)) \
                            and len(t.elts) == len(node.value.elts):
                        pairs.extend(zip(t.elts, node.value.elts))
                    else:
                        pairs.append((t, node.value))
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                pairs.append((node.target, node.value))
            elif isinstance(node, (ast.For, ast.comprehension)):
                pairs.append((node.target, ast.Subscript(value=node.iter, slice=ast.Constant(0), ctx=ast.Load())))
            for target, value in pairs:
                if isinstance(target, ast.Name):
                    binds.append((self.scope(node), target.id, value))
        calls: list[tuple[ast.AST, ast.Call, list[ast.AST]]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = _call_name(node)
                if name in defs:
                    calls.append((self.scope(node), node, defs[name]))
        for _ in range(8):
            grew = False
            for scope, name, value in binds:
                grew |= self._set(scope, name, self.of(value, scope))
            for scope, call, fns in calls:
                for fn in fns:
                    params = [x.arg for x in fn.args.posonlyargs + fn.args.args]
                    if isinstance(call.func, ast.Attribute) and params[:1] in (["self"], ["cls"]):
                        params = params[1:]
                    for param, arg in zip(params, call.args):
                        if isinstance(arg, ast.Starred):
                            break
                        grew |= self._set(fn, param, self.of(arg, scope))
            if not grew:
                break

    def _set(self, scope: ast.AST, name: str, k: str | None) -> bool:
        if k is None:
            return False
        table = self.kind.setdefault(scope, {})
        old = table.get(name)
        if old == k or old == _TIME or (old == _TIME_LAST and k == _SPACE):
            return False
        table[name] = k
        return True

    def scope(self, node: ast.AST) -> ast.AST:
        """The innermost function around `node` (the module at top level)."""
        cur = self.parent.get(node)
        while cur is not None and not isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cur = self.parent.get(cur)
        return cur if cur is not None else self.root

    def lookup(self, name: str, scope: ast.AST) -> str | None:
        cur = scope
        while cur is not self.root and name not in self.local.get(cur, ()):
            cur = self.scope(cur)
        return self.kind.get(cur, {}).get(name)

    def of(self, node: ast.AST, scope: ast.AST) -> str | None:
        node = _strip_same_shape(node)
        if isinstance(node, ast.Name):
            return self.lookup(node.id, scope)
        if isinstance(node, ast.Attribute) and node.attr == "T":
            base = self.of(node.value, scope)
            return {_TIME: _TIME_LAST, _TIME_LAST: _TIME, _SPACE: _SPACE}.get(base) if base else None
        if isinstance(node, ast.Subscript):
            slots = _slots(node)
            first = slots[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                return _TIME if first.value in ("data_in", "data_out") else None
            base = self.of(node.value, scope)
            if isinstance(first, ast.Slice) or _is_ellipsis(first):
                return base                                    # the leading axis survives
            if base == _TIME_LAST:
                return _TIME                                   # one row of a snapshot matrix
            if base is not None:
                return _SPACE                                  # the leading axis is indexed away
            if len(slots) >= 2 and any(isinstance(x, ast.Slice) or _is_ellipsis(x) for x in slots[1:]):
                return _SPACE
            return None
        if isinstance(node, ast.Call):
            name = _call_name(node)
            method = isinstance(node.func, ast.Attribute) and not (
                isinstance(node.func.value, ast.Name) and node.func.value.id in ("np", "numpy"))
            operand = node.func.value if method else (node.args[0] if node.args else None)
            if name in _PY_ALLOC_CALLS and node.args and not method:
                shape = node.args[0]
                first = shape
                while isinstance(first, ast.BinOp):
                    first = first.left
                if isinstance(first, (ast.Tuple, ast.List)) and first.elts:
                    first = first.elts[0]
                names = {n.id for n in ast.walk(first) if isinstance(n, ast.Name)}
                if names & self.step_names or any("step" in n.lower() for n in names):
                    return _TIME
                return _SPACE
            if name in _PY_ALLOC_LIKE_CALLS and operand is not None:
                return self.of(operand, scope)
            if name in _PY_TRANSPOSE_CALLS and operand is not None:
                base = self.of(operand, scope)
                return {_TIME: _TIME_LAST, _TIME_LAST: _TIME, _SPACE: _SPACE}.get(base) if base else None
            if name in _PY_AXIS_MOVE_CALLS and operand is not None:
                return _SPACE if self.of(operand, scope) == _SPACE else None
            if name in _PY_RESHAPE_CALLS and operand is not None:
                return _TIME if self.of(operand, scope) == _TIME else None
            if name in _PY_JOIN_CALLS and node.args:
                parts = node.args[0].elts if isinstance(node.args[0], (ast.Tuple, ast.List)) else [node.args[0]]
                kinds = {self.of(x, scope) for x in parts}
                if _TIME in kinds or _TIME_LAST in kinds:
                    return _TIME if _TIME in kinds else _TIME_LAST
                axis = next((kw.value for kw in node.keywords if kw.arg == "axis"), None)
                leading_kept = isinstance(axis, ast.UnaryOp) or (
                    isinstance(axis, ast.Constant) and isinstance(axis.value, int) and axis.value != 0)
                return _SPACE if kinds == {_SPACE} and leading_kept else None
            return None
        if isinstance(node, ast.BinOp):
            left, right = self.of(node.left, scope), self.of(node.right, scope)
            if isinstance(node.op, ast.MatMult):
                return _TIME if left == _TIME else _TIME_LAST if right == _TIME_LAST else None
            kinds = {left, right}
            for k in (_TIME, _TIME_LAST, _SPACE):
                if k in kinds:
                    return k
            return None
        if isinstance(node, ast.UnaryOp):
            return self.of(node.operand, scope)
        if isinstance(node, ast.IfExp):
            kinds = {self.of(node.body, scope), self.of(node.orelse, scope)}
            return _TIME if _TIME in kinds else kinds.pop() if len(kinds) == 1 else None
        return None


def _is_shift_pair(a: ast.AST, b: ast.AST) -> bool:
    if not (isinstance(a, ast.Slice) and isinstance(b, ast.Slice)):
        return False
    if a.step is not None or b.step is not None:
        return False                     # a stride or a reversal (`::-1`) is not a shift
    full = lambda s: s.lower is None and s.upper is None  # noqa: E731
    return not full(a) and not full(b) and ast.dump(a) != ast.dump(b)


def _is_int_offset(node: ast.AST) -> bool:
    """`i + 1`, `lo - 1`, `j + 2`: an expression plus or minus a nonzero integer literal."""
    return any(
        isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub)) and any(
            isinstance(side, ast.Constant) and isinstance(side.value, int)
            and not isinstance(side.value, bool) and side.value != 0
            for side in (n.left, n.right))
        for n in ast.walk(node))


_PY_INDEX_WRAP_CALLS = frozenset({"minimum", "maximum", "clip", "mod", "min", "max", "remainder"})


def _neighbour_index_names(tree: ast.AST) -> frozenset[str]:
    """Names bound to a WRAPPED integer offset of another index: `hi = np.minimum(lo + 1, lx - 1)`,
    `ip = (i + 1) % nx`, `jm = j - 1 if j > 0 else ny - 1`. The python form of
    `_julia_neighbour_index_names`: the subscript that uses the name (`frame[hi]`) carries no
    arithmetic of its own. The wrap is required (a bare `t2 = t - 1` is a time index), and a
    right-hand side that subscripts an array binds a field, not an index."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            continue
        rhs = node.value
        if any(isinstance(n, ast.Subscript) for n in ast.walk(rhs)) or not _is_int_offset(rhs):
            continue
        wrapped = any(
            _call_name(n) in _PY_INDEX_WRAP_CALLS or isinstance(n, ast.IfExp)
            or (isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod))
            for n in ast.walk(rhs))
        if wrapped:
            names.add(node.targets[0].id)
    return frozenset(names)


def _is_neighbour_index(slot: ast.AST, neighbour_names: frozenset[str]) -> bool:
    return _is_int_offset(slot) or (isinstance(slot, ast.Name) and slot.id in neighbour_names)


def _index_pair_differs(a: ast.AST, b: ast.AST, neighbour_names: frozenset[str]) -> bool:
    """Two scalar indices of one slot that address neighbouring cells: `lo` and `lo + 1`, `i + 1`
    and `i - 1`, `lo` and `hi` with `hi` a wrapped neighbour index."""
    if isinstance(a, ast.Slice) or isinstance(b, ast.Slice) or ast.dump(a) == ast.dump(b):
        return False
    return _is_neighbour_index(a, neighbour_names) or _is_neighbour_index(b, neighbour_names)


def _has_slice_difference(tree: ast.AST) -> bool:
    """Neighbour coupling written with subscripts: two subscripts in ONE statement that address
    neighbouring cells in the same slot, by shifted slices (`p[1:] - p[:-1]`, `moved[1:] = frame[:-1]`)
    or, on the same array, by offset indices (`state[lo]` and `state[lo + 1]`, `u[i + 1, j]` and
    `u[i - 1, j]`), the python form of `_JULIA_SLOT_OFFSET` and `_julia_neighbour_index_names`. A
    single offset index is not enough: `Xc[:, T - 1]` reads the last column of a data matrix. A
    snapshot matrix whose last axis is time (`X[:, :-1]`, `X[:, 1:]` in a DMD fit) couples nothing."""
    kinds = _AxisKinds(tree)
    neighbour_names = _neighbour_index_names(tree)
    for stmt in ast.walk(tree):
        if not isinstance(stmt, ast.stmt):
            continue
        subs = [n for n in _own_nodes(stmt) if isinstance(n, ast.Subscript)]
        if len(subs) < 2:
            continue
        scope = kinds.scope(stmt) if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) else stmt
        for i, a in enumerate(subs):
            sa = _slots(a)
            for b in subs[i + 1:]:
                if any(n is b for n in ast.walk(a.value)) or any(n is a for n in ast.walk(b.value)):
                    continue                                   # one subscript of the other
                sb = _slots(b)
                same_array = ast.dump(a.value) == ast.dump(b.value)
                for position, (x, y) in enumerate(zip(sa, sb)):
                    if _is_ellipsis(x) or _is_ellipsis(y):
                        break                                  # slots after `...` are not aligned
                    if not (_is_shift_pair(x, y)
                            or (same_array and _index_pair_differs(x, y, neighbour_names))):
                        continue
                    ka, kb = kinds.of(a.value, scope), kinds.of(b.value, scope)
                    if _TIME_LAST in (ka, kb):
                        break
                    if position > 0 or (ka == _SPACE and kb == _SPACE):
                        return True
    return False


def _has_spatial_op(tree: ast.AST, skip_integrators: bool = False) -> bool:
    """A named spatial operator call (`_SPATIAL_NAMES`) or a slice difference between neighbours.
    `skip_integrators`: the call of a scipy ODE integrator (`_ODE_INTEGRATORS`) is not counted."""
    integrators = _ode_integrator_names(tree) if skip_integrators else {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            if skip_integrators and (name in integrators or name in _ODE_INTEGRATORS):
                continue
            if name and _SPATIAL_NAMES.search(name):
                return True
    return _has_slice_difference(tree)


def classify_rollout_sources(sources: Sequence[str], language: str | None = None) -> str:
    """Classify candidate source → {genuine, persistence, replay, unknown-julia}: one file for a plain
    candidate, several for a capability bundle. `language` (from the run) is a hint; content is
    authoritative for julia (a julia body in a .py still can't be python-parsed).

    A multi-file capability can put its whole time integration in a helper module and leave a thin
    dispatcher at the entrypoint, so an entrypoint-only read would report `persistence` for a genuine
    solver (and describe code that is not the code that runs). The read is therefore over the UNION
    of the declared source files: the recurrence
    loop and the spatial operator each only have to appear SOMEWHERE in the capability, since they
    routinely live in different modules (`step()` in a helper, the march in the entrypoint).
    """
    texts = [src for src in sources if isinstance(src, str)] or [""]
    if (language and language.lower() == "julia") or any(_looks_julia(src) for src in texts):
        # Neighbour-dependence read across the WHOLE bundle: coupling ANYWHERE clears it (a stencil
        # can live in a helper), so it is decoupled only when NO file shows coupling and SOME file
        # evolves state. `unknown-julia` remains the fallback for the undecidable rest.
        joined = "\n".join(texts)
        return _classify_julia(joined)
    trees = []
    for src in texts:
        try:
            trees.append(ast.parse(src))
        except SyntaxError:
            continue
    if not trees:
        # A non-python parse with no julia signature — cannot read it; do not guess genuine.
        joined = "\n".join(texts)
        return UNKNOWN_JULIA if re.search(r"\bfunction\b|end\b", joined) else PERSISTENCE
    if any(_has_recurrence(tree) for tree in trees) and any(_has_spatial_op(tree) for tree in trees):
        return GENUINE
    # A scipy integrator as the time step (`_ode_integrator_advances`), with a spatial operator other
    # than the integrator's own name.
    if any(_ode_integrator_advances(tree, _local_functions(tree)) for tree in trees) \
            and any(_has_spatial_op(tree, skip_integrators=True) for tree in trees):
        return GENUINE
    return PERSISTENCE


# The numeric half of the `persistence` label. The static read above finds no time-recurrence loop in
# an exact closed-form program either (`u(t) = exp(-d t) * shift(u0, c t)` evaluated per step), so a
# static `persistence` verdict alone would label a correct program a copy carrier. The evaluator
# therefore keeps `persistence` only when the rollout also copies the observed data: every predicted
# step of every comparable case equals one frame of that case's observed window. Persistence (the
# last frame repeated) and replay (observed frames played back) both satisfy it.
#
# A step equals a frame when the RMS of their difference is at most `COPY_MATCH_RTOL` times the RMS of
# the observed window. The fields reach the candidate in float32, and a copy returns those values
# unchanged, so a copy matches to rounding (about 1e-7 relative); 1e-6 leaves room for a float64
# round trip and treats any program that changes the field by more than one part in a million as a
# computed rollout. A program that moves too little to matter is the motion gate's case
# (`valDynamicsPenalty`), which reads the same rollout.
COPY_MATCH_RTOL = 1e-6


def rollout_copies_observed_frames(
    rolled: Sequence[dict], samples: Sequence[dict], rtol: float = COPY_MATCH_RTOL,
) -> bool | None:
    """Whether every predicted step of every comparable case equals a frame of its observed window.

    `rolled` holds the child's per-case result (`shape_ok`, `finite`, `preds`) and `samples` the cases
    (`data_in`, the observed window). A case is comparable when its rollout has the expected shape,
    stayed finite, and its steps have the shape of an observed frame. Returns None when no case is
    comparable, so the caller keeps the static verdict.
    """
    import numpy as np  # noqa: PLC0415  (the static read above runs without numpy)

    compared = 0
    for result, sample in zip(rolled, samples):
        if not (result.get("shape_ok") and result.get("finite")):
            continue
        preds = np.asarray(result["preds"])
        window = np.asarray(sample["data_in"], dtype=np.float64)
        if preds.ndim < 1 or window.ndim < 1 or preds.shape[0] == 0 or window.shape[0] == 0:
            continue
        frames = window.reshape(window.shape[0], -1)
        # Steps on the first axis; the child may keep singleton axes around a frame, so a step is
        # compared as a flat vector of the frame's size.
        steps = preds.reshape(preds.shape[0], -1)
        if steps.shape[1] != frames.shape[1]:
            continue
        tol = rtol * max(float(np.sqrt(np.mean(frames * frames))), float(np.finfo(np.float64).tiny))
        for step in steps:
            values = step.astype(np.float64)
            # The last observed frame first: a persistence rollout matches it at every step.
            if np.sqrt(np.mean((values - frames[-1]) ** 2)) <= tol:
                continue
            if np.min(np.sqrt(np.mean((frames - values) ** 2, axis=1))) > tol:
                return False
        compared += 1
    return True if compared > 0 else None


def confirm_persistence(verdict: str, rolled: Sequence[dict], samples: Sequence[dict]) -> str:
    """The final label: a static `persistence` verdict stands only when the rollout copies the
    observed frames (`rollout_copies_observed_frames`). A rollout that differs from every observed
    frame is a computed rollout and is labelled `genuine`. Without a comparable case the static
    verdict stands. Every other verdict is returned unchanged."""
    if verdict != PERSISTENCE:
        return verdict
    return GENUINE if rollout_copies_observed_frames(rolled, samples) is False else verdict
