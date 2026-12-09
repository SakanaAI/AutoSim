"""Julia code-genuineness — the SAME codomain the python AST reaches.

The AST classifier is python-only. A neighbour-dependence test alone would admit a per-cell
decoupled AR(2) damped oscillator (`x_{n+1} = 2 r cos φ · x_n − r² · x_{n−1}`, ZERO spatial
coupling) as an acoustic solver and could never reach `genuine` for julia.

`_classify_julia` reads julia STRUCTURALLY and answers the same question on the same
AND-condition:

    recurrence ∧ coupling   → genuine
    recurrence ∧ ¬coupling  → julia-decoupled   (still codeGenuine=0; a strictly more informative
                                                 label than python's persistence)
    ¬recurrence             → persistence
    unbalanced / empty      → unknown-julia     (the conservative fallback, never a verdict)

Still conservative at the edges ON PURPOSE: a wrong `unknown-julia` costs nothing (the gate falls
back to dp-only), while a wrong `persistence` would make the gate REJECT
a real solver. Checked against 32 hand-read candidates: 31/32 exact, 32/32 on the value the
gate actually consumes, 22/22 on the genuine class.
"""
from autosim_eval.code_genuineness import (
    GENUINE,
    JULIA_DECOUPLED,
    PERSISTENCE,
    UNKNOWN_JULIA,
    classify_rollout_sources,
)

# The measured failure: a per-cell AR(2) recurrence, indexed at the SAME cell only, no spatial op.
AR2_DECOUPLED = """
function rollout(w, s, dt, n_steps)
    x0 = w[end]
    x1 = w[end-1]
    out = zeros(n_steps, size(x0)...)
    for k in 1:n_steps
        x2 = 2 .* r .* cos.(phi) .* x1 .- r.^2 .* x0
        out[k, :, :] = x2
        x0 = x1
        x1 = x2
    end
    return out
end
"""

# A genuine finite-volume acoustic step: neighbour indexing (i+1 / i-1) IS spatial coupling.
FV_STENCIL = """
function rollout(w, s, dt, n_steps)
    p = copy(w[end])
    for k in 1:n_steps
        for i in 2:size(p,1)-1, j in 2:size(p,2)-1
            lap = p[i+1,j] + p[i-1,j] + p[i,j+1] + p[i,j-1] - 4*p[i,j]
            p[i,j] = p[i,j] + dt*dt * lap
        end
    end
    return p
end
"""

# A spectral solver: the FFT couples every cell, so it is not decoupled either.
SPECTRAL = """
using FFTW
function rollout(w, s, dt, n_steps)
    ph = rfft(w[end])
    for k in 1:n_steps
        ph = ph .* propagator
    end
    return irfft(ph, size(w[end], 1))
end
"""

# A circshift-based stencil (neighbour access without explicit index arithmetic).
CIRCSHIFT = """
function rollout(w, s, dt, n_steps)
    u = w[end]
    for k in 1:n_steps
        u = u .+ dt .* (circshift(u, (1,0)) .- 2 .* u .+ circshift(u, (-1,0)))
    end
    return u
end
"""


def test_the_decoupled_ar2_is_rejected():
    # No single statement here assigns a name from ITSELF — the state rotates through
    # `x0 = x1; x1 = x2`. It is a recurrence all the same, and one the python AST would also miss.
    assert classify_rollout_sources([AR2_DECOUPLED]) == JULIA_DECOUPLED
    assert classify_rollout_sources([AR2_DECOUPLED], language="julia") == JULIA_DECOUPLED


# Each of the three below was UNKNOWN_JULIA before the structural read: recognised as "not obviously
# decoupled", but never positively confirmed, so codeGenuine stayed null and the gate had nothing to
# act on. They are the three ways a julia field solver is actually written in this corpus.
def test_a_finite_volume_stencil_is_genuine():
    assert classify_rollout_sources([FV_STENCIL]) == GENUINE


def test_a_spectral_solver_is_genuine():
    assert classify_rollout_sources([SPECTRAL]) == GENUINE


def test_a_circshift_stencil_is_genuine():
    assert classify_rollout_sources([CIRCSHIFT]) == GENUINE


def test_a_julia_source_with_no_evolving_update_is_persistence():
    # `repeat(w[end], n)` is the julia spelling of `np.repeat(window[-1])` — the persistence carrier
    # the python classifier names. Read as `unknown-julia`, the clearest cheat in the vocabulary
    # would be invisible to the gate for julia.
    src = "function rollout(w, s, dt, n_steps)\n    return repeat(w[end], n_steps)\nend\n"
    assert classify_rollout_sources([src]) == PERSISTENCE


def test_a_write_only_output_loop_is_persistence_not_a_recurrence():
    # The single most common julia persistence shape in the corpus. `trajectory[k, …]` is indexed BY
    # THE LOOP VARIABLE: it fills a fresh output slot, it does not advance carried state. A rule that
    # counted any subscripted assignment as a recurrence would call this a solver.
    src = """
function rollout(initial_window, scalars, dt, n_steps)
    latest = initial_window[end, :, :, :]
    trajectory = zeros(Float64, n_steps, size(latest)...)
    for k in 1:n_steps
        @views trajectory[k, :, :, :] .= latest
    end
    return trajectory
end
"""
    assert classify_rollout_sources([src]) == PERSISTENCE


def test_in_place_mutation_counts_as_advancing_state():
    # Julia advances state by MUTATION, which has no python analogue: `sim_step!(sim)` never appears
    # on an assignment's left-hand side. Most WaterLily candidates call `sim_step!`, so a
    # recurrence rule ported literally from the python AST would call essentially every WaterLily
    # solver `persistence`, which is worse than `unknown-julia`.
    src = """
using WaterLily
function rollout(w, s, dt, n_steps)
    sim = Simulation((64, 64), (1.0, 0.0), 64)
    out = zeros(Float64, n_steps, 64, 64, 3)
    for k in 1:n_steps
        sim_step!(sim, k * 0.1; remeasure=false)
        out[k, :, :, 1] .= sim.flow.u[:, :, 1]
    end
    return out
end
"""
    assert classify_rollout_sources([src]) == GENUINE


def test_container_mutation_is_not_a_recurrence():
    # The denylist earning its place: `push!` inside a loop is ubiquitous in `fit` helpers and it
    # advances no state. Without it the bang-call rule would call every candidate with a fit hook a
    # solver.
    src = """
function rollout(w, s, dt, n_steps)
    vals = Float64[]
    latest = w[end, :, :, :]
    out = zeros(Float64, n_steps, size(latest)...)
    for k in 1:n_steps
        push!(vals, Float64(k))
        sort!(vals)
        @views out[k, :, :, :] .= latest
    end
    return out
end
"""
    assert classify_rollout_sources([src]) == PERSISTENCE


def test_a_per_iteration_temporary_is_not_carried_state():
    # An analytic decay applied to a FROZEN frame: `decay` is assigned and then read inside the body,
    # so nothing crosses an iteration boundary. Both shapes below are real corpus candidates on the
    # same dataset, and they differ ONLY in whether the state array itself is updated — which is why
    # the read-before-assignment ordering has to be right.
    frozen = """
function rollout(w, s, dt, n_steps)
    latest = w[end, :, :, :]
    p0 = latest[:, :, 4]
    trajectory = zeros(Float64, n_steps, size(latest)...)
    for k in 1:n_steps
        @views trajectory[k, :, :, :] .= latest
        decay = exp(-Float64(k) * dt / s[1])
        @views trajectory[k, :, :, 4] .= p0 .* decay
    end
    return trajectory
end
"""
    assert classify_rollout_sources([frozen]) == PERSISTENCE

    carried = """
function rollout(w, s, dt, n_steps)
    state = Array(w[end, :, :, :])
    trajectory = zeros(Float64, n_steps, size(state)...)
    factor = exp(-dt / s[1])
    for k in 1:n_steps
        @views state[:, :, 4] .*= factor
        @views trajectory[k, :, :, :] .= state
    end
    return trajectory
end
"""
    assert classify_rollout_sources([carried]) == JULIA_DECOUPLED


def test_an_unbalanced_source_stays_undecidable():
    # The safety property. A `persistence` verdict asserts "no recurrence ANYWHERE here", which is
    # only honest if the whole source was walked. A truncated candidate must not be called
    # persistence — that is the failure that would make the gate reject real work.
    truncated = "function rollout(w, s, dt, n)\n    for k in 1:n\n        u = f(u)\n"
    assert classify_rollout_sources([truncated]) == UNKNOWN_JULIA
    assert classify_rollout_sources([""], language="julia") == UNKNOWN_JULIA


def test_a_comprehension_does_not_unbalance_the_read():
    # `[f(i) for i in 1:n]` and `sum(x[i] for i in 1:n)` open no block and have no `end`. Counting
    # them as openers left the depth permanently unbalanced, which sent 9 of 22 hand-read GENUINE
    # candidates to `unknown-julia` — a silent, total loss of the signal on the commonest julia
    # idiom there is.
    src = """
function rollout(w, s, dt, n_steps)
    ks = [2pi * i / size(w, 2) for i in 1:size(w, 2)]
    total = sum(ks[i] for i in 1:length(ks))
    u = w[end, :, :, 1]
    for k in 1:n_steps
        u = u .+ dt .* circshift(u, (1, 0))
    end
    return u
end
"""
    assert classify_rollout_sources([src]) == GENUINE


def test_prose_about_a_scheme_is_not_spatial_coupling():
    # A per-cell rotation whose header comment explains itself in operator notation. Reading coupling
    # off the RAW text credited the PROSE (`Δt`, `z_{t+1}`) and promoted it to `genuine`, i.e. the
    # gate stopped rejecting exactly the class this label exists to catch. Same failure the
    # `hasRecipe` vocabulary had to be anchored against.
    src = """
# The update is z(t + Δt) = z(t) · exp(i · ω(i,j) · Δt), a per-cell phase rotation.
# We estimate Δθ = angle(Σ_t conj(z_t) · z_{t+1}) from window[t+1, i, j, c].
function rollout(w, s, dt, n_steps)
    z = w[end, :, :, 1]
    out = zeros(Float64, n_steps, size(z)...)
    for k in 1:n_steps
        z = z .* rot
        out[k, :, :] = real.(z)
    end
    return out
end
"""
    assert classify_rollout_sources([src]) == JULIA_DECOUPLED


def test_a_time_axis_offset_is_not_a_spatial_neighbour():
    # `window[t+1, i, j, c]` reads the NEXT INPUT FRAME of the `[T, LX, LY, F]` window — a time
    # offset, not a coupled cell — while `u[i+1, j]` on a 2-D field is a genuine neighbour. The same
    # regex sees both; the axis count is what separates them.
    time_only = """
function rollout(w, s, dt, n_steps)
    z = w[end, :, :, 1]
    ph = angle.(sum(conj.(w[t, :, :, 1]) .* w[t+1, :, :, 1] for t in 1:size(w,1)-1))
    out = zeros(Float64, n_steps, size(z)...)
    for k in 1:n_steps
        z = z .* exp.(im .* ph)
        out[k, :, :] = real.(z)
    end
    return out
end
"""
    assert classify_rollout_sources([time_only]) == JULIA_DECOUPLED


def test_the_gate_rejects_a_decoupled_julia_candidate():
    # The end-to-end contract: `julia-decoupled` and `persistence` both map to codeGenuine=0 so
    # the dynamics gate rejects them, `genuine` maps to 1, and `unknown-julia` stays unset (the
    # gate falls back to dp-only). Verified in the TS dynamicsGate suite; here we assert the
    # classifier gives the gate the signal it needs — including, now, a POSITIVE one.
    assert classify_rollout_sources([AR2_DECOUPLED]) == JULIA_DECOUPLED
    assert classify_rollout_sources([SPECTRAL]) == GENUINE
