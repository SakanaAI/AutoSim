using DifferentialEquations
using Statistics

# A deliberately small v0 model.  The observed filament boundaries move only a
# little between stored frames, so the field tendency is represented by one
# spatial pattern (the least-squares trend in the input window) multiplied by a
# damped coefficient integrated with an adaptive ODE solver.
const _DECAY_RATE = Ref{Float64}(0.0)
const _GAINS = Ref{Vector{Float64}}(Float64[])
const _TRAIN_LOW = Ref{Vector{Float64}}(Float64[])
const _TRAIN_HIGH = Ref{Vector{Float64}}(Float64[])

function _checked_shape(a)
    ndims(a) == 4 || throw(ArgumentError("initial_window must have shape [T, LX, LY, F]"))
    T, LX, LY, F = size(a)
    T > 0 || throw(ArgumentError("initial_window must contain at least one observed frame"))
    return Int(T), Int(LX), Int(LY), Int(F)
end

function _last_and_trend(w)
    T, LX, LY, F = _checked_shape(w)
    latest = zeros(Float64, LX, LY, F)
    trend = zeros(Float64, LX, LY, F)

    mean_t = 0.5 * (T + 1)
    trend_den = T > 1 ? sum((Float64(t) - mean_t)^2 for t in 1:T) : 1.0

    for f in 1:F, j in 1:LY, i in 1:LX
        zlast = Float64(w[T, i, j, f])
        latest[i, j, f] = isfinite(zlast) ? zlast : 0.0

        if T > 1
            acc = 0.0
            for t in 1:T
                z = Float64(w[t, i, j, f])
                if isfinite(z)
                    acc += (Float64(t) - mean_t) * z
                end
            end
            trend[i, j, f] = acc / trend_den
        end
    end

    # The visual residual consists mostly of paired positive/negative edge
    # lobes, so retain interface displacement while removing global mass drift.
    ncell = LX * LY
    if ncell > 0
        for f in 1:F
            m = sum(@view trend[:, :, f]) / ncell
            @views trend[:, :, f] .-= m
        end
    end

    return latest, trend
end

function _update_bounds!(low, high, a)
    ndims(a) == 4 || return
    TT, LX, LY, FF = size(a)
    use_f = min(length(low), Int(FF))
    for f in 1:use_f, t in 1:TT, j in 1:LY, i in 1:LX
        z = Float64(a[t, i, j, f])
        if isfinite(z)
            low[f] = min(low[f], z)
            high[f] = max(high[f], z)
        end
    end
    return
end

@inline function _geometric_horizon(rho::Float64, k::Int)
    if abs(rho - 1.0) < 1.0e-10
        return Float64(k)
    end
    return rho * (1.0 - rho^k) / (1.0 - rho)
end

"""
    fit(train)

Calibrate only two constants of the fixed update rule: a shared physical
velocity-decay rate and one amplitude gain per scored field.  The spatial
update pattern itself always comes from the rollout's observed input window.
"""
function fit(train)
    field_count = 0
    for s in train
        if haskey(s, "data_in")
            w = s["data_in"]
            if ndims(w) == 4 && size(w, 1) > 0
                field_count = Int(size(w, 4))
                break
            end
        end
    end

    if field_count == 0
        _DECAY_RATE[] = 0.0
        _GAINS[] = Float64[]
        _TRAIN_LOW[] = Float64[]
        _TRAIN_HIGH[] = Float64[]
        return "no valid training records; using persistence-compatible constant velocity defaults"
    end

    train_low = fill(Inf, field_count)
    train_high = fill(-Inf, field_count)
    summaries = Any[]
    positive_dts = Float64[]

    for s in train
        if !(haskey(s, "data_in") && haskey(s, "data_out") && haskey(s, "dt"))
            continue
        end

        w = s["data_in"]
        y = s["data_out"]
        if ndims(w) != 4 || ndims(y) != 4
            continue
        end

        T, LX, LY, F = size(w)
        R, YX, YY, YF = size(y)
        if T < 1 || R < 1 || LX != YX || LY != YY ||
           F != field_count || YF != field_count
            continue
        end

        sample_dt = Float64(s["dt"])
        if !isfinite(sample_dt) || sample_dt <= 0.0
            continue
        end

        latest, delta = _last_and_trend(w)
        cross = zeros(Float64, field_count, Int(R))
        delta2 = zeros(Float64, field_count)
        target2 = zeros(Float64, field_count, Int(R))

        for f in 1:field_count
            b = 0.0
            for j in 1:LY, i in 1:LX
                q = delta[i, j, f]
                b += q * q
            end
            delta2[f] = b

            for k in 1:R
                a = 0.0
                c = 0.0
                for j in 1:LY, i in 1:LX
                    z = Float64(y[k, i, j, f])
                    if isfinite(z)
                        d = z - latest[i, j, f]
                        a += delta[i, j, f] * d
                        c += d * d
                    end
                end
                cross[f, k] = a
                target2[f, k] = c
            end
        end

        _update_bounds!(train_low, train_high, w)
        _update_bounds!(train_low, train_high, y)
        push!(positive_dts, sample_dt)
        push!(summaries, (cross=cross, delta2=delta2, target2=target2,
                          horizons=Int(R), dt=sample_dt))
    end

    if isempty(summaries)
        _DECAY_RATE[] = 0.0
        _GAINS[] = ones(Float64, field_count)
        _TRAIN_LOW[] = train_low
        _TRAIN_HIGH[] = train_high
        return "training records had no compatible targets; using undamped recent-trend extrapolation"
    end

    reference_dt = median(positive_dts)
    best_score = Inf
    best_rho = 1.0
    best_gains = ones(Float64, field_count)

    # A small bounded one-parameter search is sufficient for this v0.  rho is
    # the retained interface velocity over one reference output interval.
    for rho_ref in range(0.50, 1.0; length=26)
        numerator = zeros(Float64, field_count)
        denominator = zeros(Float64, field_count)
        target_energy = zeros(Float64, field_count)

        for q in summaries
            rho = Float64(rho_ref)^(q.dt / reference_dt)
            for k in 1:q.horizons
                h = _geometric_horizon(rho, k)
                for f in 1:field_count
                    numerator[f] += h * q.cross[f, k]
                    denominator[f] += h * h * q.delta2[f]
                    target_energy[f] += q.target2[f, k]
                end
            end
        end

        gains = zeros(Float64, field_count)
        score = 0.0
        active_fields = 0
        for f in 1:field_count
            if denominator[f] > 1.0e-20 && target_energy[f] > 1.0e-20
                gains[f] = clamp(numerator[f] / denominator[f], 0.0, 2.0)
                residual = target_energy[f] -
                           2.0 * gains[f] * numerator[f] +
                           gains[f]^2 * denominator[f]
                score += max(residual, 0.0) / target_energy[f]
                active_fields += 1
            else
                gains[f] = 0.0
            end
        end

        if active_fields > 0 && score < best_score
            best_score = score
            best_rho = Float64(rho_ref)
            best_gains = gains
        end
    end

    _DECAY_RATE[] = best_rho < 1.0 ? -log(best_rho) / reference_dt : 0.0
    _GAINS[] = best_gains
    _TRAIN_LOW[] = train_low
    _TRAIN_HIGH[] = train_high

    gain_text = join([string(round(g, sigdigits=4)) for g in best_gains], ",")
    return "paired interface motion fit by damped trend ODE: rho=$(round(best_rho, sigdigits=4)) at dt=$(round(reference_dt, sigdigits=4)), gains=[$gain_text]"
end

function _damped_coefficient!(du, u, decay_rate, t)
    du[1] = u[2]
    du[2] = -decay_rate * u[2]
    return nothing
end

function _coefficient_path(decay_rate::Float64, frame_dt::Float64, n_steps::Int)
    coefficients = zeros(Float64, n_steps)
    n_steps == 0 && return coefficients

    rate = isfinite(decay_rate) ? max(decay_rate, 0.0) : 0.0
    rho = clamp(exp(-rate * frame_dt), 0.05, 1.0)
    initial_velocity = if rate < 1.0e-12 || abs(rho - 1.0) < 1.0e-10
        1.0 / frame_dt
    else
        rate * rho / (1.0 - rho)
    end

    save_times = [Float64(k) * frame_dt for k in 1:n_steps]
    problem = ODEProblem(
        _damped_coefficient!,
        [0.0, initial_velocity],
        (0.0, Float64(n_steps) * frame_dt),
        rate,
    )

    try
        solution = solve(
            problem,
            Tsit5();
            saveat=save_times,
            save_start=false,
            dense=false,
            abstol=1.0e-10,
            reltol=1.0e-8,
            dtmax=frame_dt / 4.0,
            maxiters=100_000,
        )
        if length(solution.u) == n_steps
            for k in 1:n_steps
                ck = Float64(solution.u[k][1])
                coefficients[k] = isfinite(ck) ? ck : _geometric_horizon(rho, k)
            end
            return coefficients
        end
    catch
        # The closed-form solution below is the safe fallback for this same ODE.
    end

    for k in 1:n_steps
        coefficients[k] = _geometric_horizon(rho, k)
    end
    return coefficients
end

function _rollout_bounds(w, latest)
    T, LX, LY, F = size(w)
    low = fill(Inf, Int(F))
    high = fill(-Inf, Int(F))

    for f in 1:F, t in 1:T, j in 1:LY, i in 1:LX
        z = Float64(w[t, i, j, f])
        if isfinite(z)
            low[f] = min(low[f], z)
            high[f] = max(high[f], z)
        end
    end

    lower = zeros(Float64, Int(F))
    upper = zeros(Float64, Int(F))
    for f in 1:F
        if !isfinite(low[f]) || !isfinite(high[f])
            low[f] = isempty(latest) ? 0.0 : minimum(@view latest[:, :, f])
            high[f] = isempty(latest) ? 0.0 : maximum(@view latest[:, :, f])
        end

        if length(_TRAIN_LOW[]) >= f && isfinite(_TRAIN_LOW[][f])
            low[f] = min(low[f], _TRAIN_LOW[][f])
        end
        if length(_TRAIN_HIGH[]) >= f && isfinite(_TRAIN_HIGH[][f])
            high[f] = max(high[f], _TRAIN_HIGH[][f])
        end

        span = max(high[f] - low[f], 0.0)
        margin = max(1.0e-6, 0.05 * span,
                     1.0e-4 * max(abs(low[f]), abs(high[f]), 1.0))
        lower[f] = low[f] - margin
        upper[f] = high[f] + margin
    end

    # The observation profile directly establishes nonnegativity of channel_0,
    # which is field 1 at the Julia boundary.
    if F >= 1
        lower[1] = max(lower[1], 0.0)
    end
    return lower, upper
end

"""
    rollout(initial_window, scalars, dt, n_steps)

Return `[n_steps, LX, LY, F]` at exactly `t0 + k*dt`.  The adaptive solver
subdivides each stored-frame interval internally; only the requested cadence is
emitted.
"""
function rollout(initial_window, scalars, dt, n_steps)
    N = try
        Int(n_steps)
    catch
        throw(ArgumentError("n_steps must be an integer"))
    end
    N >= 0 || throw(ArgumentError("n_steps must be nonnegative"))

    T, LX, LY, F = _checked_shape(initial_window)
    output = zeros(Float64, N, LX, LY, F)
    N == 0 && return output

    frame_dt = Float64(dt)
    isfinite(frame_dt) && frame_dt > 0.0 ||
        throw(ArgumentError("dt must be a finite positive stored-frame interval"))

    latest, trend = _last_and_trend(initial_window)
    (LX == 0 || LY == 0 || F == 0) && return output

    gains = length(_GAINS[]) == F ? copy(_GAINS[]) : ones(Float64, F)
    for f in 1:F
        if !isfinite(gains[f])
            gains[f] = 0.0
        end
        gains[f] = clamp(gains[f], 0.0, 2.0)
    end

    coefficients = _coefficient_path(_DECAY_RATE[], frame_dt, N)
    lower, upper = _rollout_bounds(initial_window, latest)

    for k in 1:N, f in 1:F, j in 1:LY, i in 1:LX
        prediction = latest[i, j, f] +
                     coefficients[k] * gains[f] * trend[i, j, f]
        output[k, i, j, f] = clamp(prediction, lower[f], upper[f])
    end

    return output
end