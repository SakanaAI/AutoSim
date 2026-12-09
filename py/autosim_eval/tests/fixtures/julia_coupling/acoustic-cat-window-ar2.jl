using LinearAlgebra

# Minimal v0: a stable temporal wave baseline.  The zero intercept respects the
# linear acoustic system's exact amplitude scaling and quiescent zero state.
const _AR_A = Float64[0.99, 0.99, 0.99]
const _AR_B = Float64[0.0, 0.0, 0.0]
const _FIT_READY = Ref(false)

function _project_stable_ar2(a::Float64, b::Float64)
    if !(isfinite(a) && isfinite(b))
        return 0.99, 0.0
    end

    # For q[n+1] = a*q[n] + b*q[n-1], these strict Schur bounds keep
    # both characteristic roots inside the unit circle over long rollouts.
    margin = 0.995
    b_stable = clamp(b, -margin, margin)
    a_stable = clamp(a, b_stable - margin, margin - b_stable)
    return a_stable, b_stable
end

function fit(train)
    # Normal equations for target = a*current + b*previous, independently
    # for [pressure, velocity_x, velocity_y], with the physically required
    # zero intercept.  Ground-truth train outputs are used only here.
    m11 = zeros(Float64, 3)
    m12 = zeros(Float64, 3)
    m22 = zeros(Float64, 3)
    r1 = zeros(Float64, 3)
    r2 = zeros(Float64, 3)
    record_count = 0

    for sample in train
        data_in = Array(sample["data_in"])
        data_out = Array(sample["data_out"])
        sequence = cat(data_in, data_out; dims=1)
        n_time = size(sequence, 1)
        n_fields = min(3, size(sequence, 4))
        n_time < 3 && continue

        record_count += 1
        for t in 2:(n_time - 1)
            for f in 1:n_fields
                current = @view sequence[t, :, :, f]
                previous = @view sequence[t - 1, :, :, f]
                target = @view sequence[t + 1, :, :, f]

                m11[f] += Float64(dot(current, current))
                m12[f] += Float64(dot(current, previous))
                m22[f] += Float64(dot(previous, previous))
                r1[f] += Float64(dot(current, target))
                r2[f] += Float64(dot(previous, target))
            end
        end
    end

    for f in 1:3
        determinant = m11[f] * m22[f] - m12[f] * m12[f]
        scale = max(m11[f] * m22[f], 1.0)
        if abs(determinant) > 1.0e-12 * scale
            a = (r1[f] * m22[f] - r2[f] * m12[f]) / determinant
            b = (r2[f] * m11[f] - r1[f] * m12[f]) / determinant
            _AR_A[f], _AR_B[f] = _project_stable_ar2(a, b)
        else
            _AR_A[f], _AR_B[f] = 0.99, 0.0
        end
    end

    _FIT_READY[] = record_count > 0
    a_text = join([string(round(x; sigdigits=5)) for x in _AR_A], ",")
    b_text = join([string(round(x; sigdigits=5)) for x in _AR_B], ",")
    return "train one-step zero-intercept AR(2), stable roots: a=[$a_text], b=[$b_text]. " *
           "This minimal v0 follows the visual phase-changing wave bands but deliberately departs " *
           "from the reference Godunov flux solver; spatial material coupling is deferred to the next iteration."
end

function rollout(initial_window, scalars, dt, n_steps, static_fields)
    ndims(initial_window) == 4 || throw(ArgumentError("initial_window must have shape [T,LX,LY,F]"))
    n_time, lx, ly, n_fields = size(initial_window)
    n_time >= 1 || throw(ArgumentError("initial_window must contain at least one frame"))
    steps = Int(n_steps)
    steps >= 0 || throw(ArgumentError("n_steps must be nonnegative"))

    state_type = eltype(initial_window) <: AbstractFloat ? eltype(initial_window) : Float64
    current = state_type.(Array(@view initial_window[n_time, :, :, :]))
    previous = n_time >= 2 ?
        state_type.(Array(@view initial_window[n_time - 1, :, :, :])) : copy(current)
    trajectory = zeros(state_type, steps, lx, ly, n_fields)

    # One recurrence step is exactly one stored-frame interval dt, so output k
    # is t0 + k*dt.  No unstable internal explicit PDE step is taken in this v0.
    for k in 1:steps
        next_state = similar(current)
        for f in 1:n_fields
            a = state_type(f <= length(_AR_A) ? _AR_A[f] : 0.99)
            b = state_type(f <= length(_AR_B) ? _AR_B[f] : 0.0)
            @views next_state[:, :, f] .= a .* current[:, :, f] .+ b .* previous[:, :, f]
        end
        @views trajectory[k, :, :, :] .= next_state
        previous, current = current, next_state
    end

    return trajectory
end