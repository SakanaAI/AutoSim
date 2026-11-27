using DifferentialEquations
using LinearAlgebra
using Statistics

# Minimal v0 for a pressure / velocity_x / velocity_y state.  The image shows
# smooth curved fronts shared by all three channels, so the dominant modeled
# balance is the first-order acoustic system
#
#   p_t  = -A(x,y) div(v) - gamma_p p
#   vx_t = -Bx(x,y) p_x   - gamma_x vx
#   vy_t = -By(x,y) p_y   - gamma_y vy.
#
# A, Bx, and By are affine functions of the two static fields.  Their
# coefficients and the damping rates are fitted once from train trajectories.

const _P_COEF = Ref{Vector{Float64}}([50.0, 0.0, 0.0])
const _X_COEF = Ref{Vector{Float64}}([50.0, 0.0, 0.0])
const _Y_COEF = Ref{Vector{Float64}}([50.0, 0.0, 0.0])
const _P_DAMP = Ref(0.0)
const _X_DAMP = Ref(0.0)
const _Y_DAMP = Ref(0.0)
const _STATIC_MU = Ref{Vector{Float64}}([0.0, 0.0])
const _STATIC_SIGMA = Ref{Vector{Float64}}([1.0, 1.0])
const _FITTED = Ref(false)

struct AcousticParams
    A::Matrix{Float64}
    Bx::Matrix{Float64}
    By::Matrix{Float64}
    gamma_p::Float64
    gamma_x::Float64
    gamma_y::Float64
end

@inline function _accum4!(
    G::Matrix{Float64},
    h::Vector{Float64},
    x1::Float64,
    x2::Float64,
    x3::Float64,
    x4::Float64,
    y::Float64,
)
    h[1] += x1 * y
    h[2] += x2 * y
    h[3] += x3 * y
    h[4] += x4 * y

    G[1, 1] += x1 * x1
    G[1, 2] += x1 * x2
    G[1, 3] += x1 * x3
    G[1, 4] += x1 * x4
    G[2, 2] += x2 * x2
    G[2, 3] += x2 * x3
    G[2, 4] += x2 * x4
    G[3, 3] += x3 * x3
    G[3, 4] += x3 * x4
    G[4, 4] += x4 * x4
    return nothing
end

function _finish_gram!(G::Matrix{Float64})
    @inbounds for i in 2:4
        for j in 1:(i - 1)
            G[i, j] = G[j, i]
        end
    end
    return G
end

function _solve4(G::Matrix{Float64}, h::Vector{Float64}, fallback::Vector{Float64})
    _finish_gram!(G)
    scale = max(tr(G) / 4.0, eps(Float64))
    M = copy(G)

    # Weak ridge on the base coupling/damping and a stronger ridge on the
    # two static-field interaction terms.
    M[1, 1] += 1.0e-8 * scale
    M[2, 2] += 1.0e-4 * scale
    M[3, 3] += 1.0e-4 * scale
    M[4, 4] += 1.0e-8 * scale

    c = try
        M \ h
    catch
        copy(fallback)
    end
    if length(c) != 4 || any(x -> !isfinite(x), c)
        return copy(fallback)
    end
    return Vector{Float64}(c)
end

function _as_static_array(x, nx::Int, ny::Int)
    if x === nothing
        return zeros(Float64, nx, ny, 0)
    end
    raw = Float64.(Array(x))
    if ndims(raw) == 2 && size(raw, 1) == nx && size(raw, 2) == ny
        return reshape(raw, nx, ny, 1)
    elseif ndims(raw) == 3 && size(raw, 1) == nx && size(raw, 2) == ny
        return raw
    end
    return zeros(Float64, nx, ny, 0)
end

function _sanitize_couplings!(
    pcoef::Vector{Float64},
    xcoef::Vector{Float64},
    ycoef::Vector{Float64},
    dt_ref::Float64,
)
    # The two first-order couplings must have the same sign for an oscillatory
    # (rather than exponentially growing) wave system.  Preserve the fitted
    # pressure convention and align both velocity equations with it.
    if !isfinite(pcoef[1]) || abs(pcoef[1]) < 1.0e-8
        pcoef[1] = 50.0
    end
    sgn = pcoef[1] >= 0.0 ? 1.0 : -1.0

    if !isfinite(xcoef[1]) || abs(xcoef[1]) < 1.0e-8
        xcoef[1] = 50.0 * sgn
    else
        xcoef[1] = sgn * abs(xcoef[1])
    end
    if !isfinite(ycoef[1]) || abs(ycoef[1]) < 1.0e-8
        ycoef[1] = 50.0 * sgn
    else
        ycoef[1] = sgn * abs(ycoef[1])
    end

    # Keep affine material modulation bounded in this deliberately simple v0.
    for c in (pcoef, xcoef, ycoef)
        base = abs(c[1])
        c[2] = clamp(c[2], -0.4 * base, 0.4 * base)
        c[3] = clamp(c[3], -0.4 * base, 0.4 * base)
    end

    # The train-frame cadence resolves fronts moving only a few cells per
    # frame.  Cap a noisy least-squares fit at three cells per stored frame.
    safe_dt = max(abs(dt_ref), 1.0e-8)
    speed = sqrt(abs(pcoef[1]) * max(abs(xcoef[1]), abs(ycoef[1])))
    speed_cap = 3.0 / safe_dt
    if isfinite(speed) && speed > speed_cap
        fac = speed_cap / speed
        pcoef .*= fac
        xcoef .*= fac
        ycoef .*= fac
    end
    return nothing
end

function fit(train)
    records = Any[]
    static_sum = zeros(Float64, 2)
    static_sumsq = zeros(Float64, 2)
    static_count = zeros(Int, 2)
    dt_values = Float64[]

    # Materialize each permitted train record once into native Julia arrays.
    for s in train
        data_in = Float64.(Array(s["data_in"]))
        data_out = Float64.(Array(s["data_out"]))
        data = cat(data_in, data_out; dims = 1)
        _, nx, ny, nf = size(data)
        nf < 3 && continue

        st = haskey(s, "static_fields") ?
             _as_static_array(s["static_fields"], nx, ny) :
             zeros(Float64, nx, ny, 0)
        dts = abs(Float64(s["dt"]))
        if !isfinite(dts) || dts <= 0.0
            continue
        end
        push!(dt_values, dts)
        push!(records, (data = data, static = st, dt = dts))

        for c in 1:min(2, size(st, 3))
            vals = @view st[:, :, c]
            static_sum[c] += sum(vals)
            static_sumsq[c] += sum(abs2, vals)
            static_count[c] += length(vals)
        end
    end

    mu = zeros(Float64, 2)
    sigma = ones(Float64, 2)
    for c in 1:2
        if static_count[c] > 0
            mu[c] = static_sum[c] / static_count[c]
            variance = max(static_sumsq[c] / static_count[c] - mu[c]^2, 0.0)
            sigma[c] = sqrt(variance)
            if !isfinite(sigma[c]) || sigma[c] < 1.0e-10
                sigma[c] = 1.0
            end
        end
    end
    _STATIC_MU[] = mu
    _STATIC_SIGMA[] = sigma

    Gp = zeros(Float64, 4, 4)
    Gx = zeros(Float64, 4, 4)
    Gy = zeros(Float64, 4, 4)
    hp = zeros(Float64, 4)
    hx = zeros(Float64, 4)
    hy = zeros(Float64, 4)

    for rec in records
        data = rec.data
        st = rec.static
        dts = rec.dt
        nt, nx, ny, _ = size(data)
        nstatic = size(st, 3)

        # The fields are very smooth (neighbor correlations about 0.96), so a
        # two-cell fitting stride retains the dominant balance while keeping
        # fit() inexpensive.
        stride = nx * ny >= 16384 ? 2 : 1

        @inbounds for t in 1:(nt - 1)
            for j in 1:stride:ny
                jm = j == 1 ? ny : j - 1
                jp = j == ny ? 1 : j + 1
                for i in 1:stride:nx
                    im = i == 1 ? nx : i - 1
                    ip = i == nx ? 1 : i + 1

                    z1 = nstatic >= 1 ?
                         clamp((st[i, j, 1] - mu[1]) / sigma[1], -4.0, 4.0) :
                         0.0
                    z2 = nstatic >= 2 ?
                         clamp((st[i, j, 2] - mu[2]) / sigma[2], -4.0, 4.0) :
                         0.0

                    p_mid = 0.5 * (data[t, i, j, 1] + data[t + 1, i, j, 1])
                    x_mid = 0.5 * (data[t, i, j, 2] + data[t + 1, i, j, 2])
                    y_mid = 0.5 * (data[t, i, j, 3] + data[t + 1, i, j, 3])

                    # Centered spatial derivatives evaluated at the temporal
                    # midpoint.  Grid spacing is one cell; fitted coefficients
                    # therefore carry cells / dataset-time units.
                    px = 0.25 * (
                        data[t, ip, j, 1] - data[t, im, j, 1] +
                        data[t + 1, ip, j, 1] - data[t + 1, im, j, 1]
                    )
                    py = 0.25 * (
                        data[t, i, jp, 1] - data[t, i, jm, 1] +
                        data[t + 1, i, jp, 1] - data[t + 1, i, jm, 1]
                    )
                    vx_x = 0.25 * (
                        data[t, ip, j, 2] - data[t, im, j, 2] +
                        data[t + 1, ip, j, 2] - data[t + 1, im, j, 2]
                    )
                    vy_y = 0.25 * (
                        data[t, i, jp, 3] - data[t, i, jm, 3] +
                        data[t + 1, i, jp, 3] - data[t + 1, i, jm, 3]
                    )
                    divv = vx_x + vy_y

                    dpdt = (data[t + 1, i, j, 1] - data[t, i, j, 1]) / dts
                    dxdt = (data[t + 1, i, j, 2] - data[t, i, j, 2]) / dts
                    dydt = (data[t + 1, i, j, 3] - data[t, i, j, 3]) / dts

                    _accum4!(
                        Gp,
                        hp,
                        -divv,
                        -z1 * divv,
                        -z2 * divv,
                        -p_mid,
                        dpdt,
                    )
                    _accum4!(
                        Gx,
                        hx,
                        -px,
                        -z1 * px,
                        -z2 * px,
                        -x_mid,
                        dxdt,
                    )
                    _accum4!(
                        Gy,
                        hy,
                        -py,
                        -z1 * py,
                        -z2 * py,
                        -y_mid,
                        dydt,
                    )
                end
            end
        end
    end

    cp = _solve4(Gp, hp, [50.0, 0.0, 0.0, 0.0])
    cx = _solve4(Gx, hx, [50.0, 0.0, 0.0, 0.0])
    cy = _solve4(Gy, hy, [50.0, 0.0, 0.0, 0.0])

    pcoef = cp[1:3]
    xcoef = cx[1:3]
    ycoef = cy[1:3]
    dt_ref = isempty(dt_values) ? 1.0 : mean(dt_values)
    _sanitize_couplings!(pcoef, xcoef, ycoef, dt_ref)

    _P_COEF[] = pcoef
    _X_COEF[] = xcoef
    _Y_COEF[] = ycoef
    _P_DAMP[] = clamp(isfinite(cp[4]) ? cp[4] : 0.0, 0.0, 0.5 / dt_ref)
    _X_DAMP[] = clamp(isfinite(cx[4]) ? cx[4] : 0.0, 0.0, 0.5 / dt_ref)
    _Y_DAMP[] = clamp(isfinite(cy[4]) ? cy[4] : 0.0, 0.0, 0.5 / dt_ref)
    _FITTED[] = !isempty(records)

    c_est = sqrt(
        abs(_P_COEF[][1]) *
        max(abs(_X_COEF[][1]), abs(_Y_COEF[][1])),
    )
    return "damped acoustic fit: A=$(round(_P_COEF[][1], sigdigits=4)), " *
           "Bx=$(round(_X_COEF[][1], sigdigits=4)), " *
           "By=$(round(_Y_COEF[][1], sigdigits=4)), " *
           "wave_speed_cells_per_time=$(round(c_est, sigdigits=4)), " *
           "damping=($(round(_P_DAMP[], sigdigits=3)), " *
           "$(round(_X_DAMP[], sigdigits=3)), " *
           "$(round(_Y_DAMP[], sigdigits=3))); affine static modulation fitted"
end

function _build_coefficient_map(
    static_fields,
    coef::Vector{Float64},
    nx::Int,
    ny::Int,
)
    out = Matrix{Float64}(undef, nx, ny)
    nstatic = size(static_fields, 3)
    base = coef[1]
    sgn = base >= 0.0 ? 1.0 : -1.0
    magnitude = max(abs(base), 1.0e-8)
    lo = 0.5 * magnitude
    hi = 1.5 * magnitude
    mu = _STATIC_MU[]
    sigma = _STATIC_SIGMA[]

    @inbounds for j in 1:ny
        for i in 1:nx
            z1 = nstatic >= 1 ?
                 clamp((static_fields[i, j, 1] - mu[1]) / sigma[1], -4.0, 4.0) :
                 0.0
            z2 = nstatic >= 2 ?
                 clamp((static_fields[i, j, 2] - mu[2]) / sigma[2], -4.0, 4.0) :
                 0.0
            raw = base + coef[2] * z1 + coef[3] * z2
            out[i, j] = sgn * clamp(sgn * raw, lo, hi)
        end
    end
    return out
end

function _acoustic_rhs!(du, u, par::AcousticParams, t)
    nx, ny, _ = size(u)
    @inbounds for j in 1:ny
        jm = j == 1 ? ny : j - 1
        jp = j == ny ? 1 : j + 1
        for i in 1:nx
            im = i == 1 ? nx : i - 1
            ip = i == nx ? 1 : i + 1

            px = 0.5 * (u[ip, j, 1] - u[im, j, 1])
            py = 0.5 * (u[i, jp, 1] - u[i, jm, 1])
            vx_x = 0.5 * (u[ip, j, 2] - u[im, j, 2])
            vy_y = 0.5 * (u[i, jp, 3] - u[i, jm, 3])

            du[i, j, 1] = -par.A[i, j] * (vx_x + vy_y) -
                          par.gamma_p * u[i, j, 1]
            du[i, j, 2] = -par.Bx[i, j] * px -
                          par.gamma_x * u[i, j, 2]
            du[i, j, 3] = -par.By[i, j] * py -
                          par.gamma_y * u[i, j, 3]
        end
    end
    return nothing
end

function _fallback_persistence(u0::Array{Float64,3}, n_steps::Int)
    nx, ny, nf = size(u0)
    out = Array{Float64,4}(undef, n_steps, nx, ny, nf)
    @inbounds for k in 1:n_steps
        out[k, :, :, :] .= u0
    end
    return out
end

function rollout(initial_window, scalars, dt, n_steps, static_fields)
    # initial_window is [T, LX, LY, F], with the last observed frame at `end`.
    window = Float64.(Array(initial_window))
    _, nx, ny, nf = size(window)
    nf < 3 && error("this dataset requires three dynamic fields")

    steps = Int(n_steps)
    steps < 0 && error("n_steps must be nonnegative")
    u0 = copy(@view window[end, :, :, 1:3])
    steps == 0 && return zeros(Float64, 0, nx, ny, 3)

    frame_dt = abs(Float64(dt))
    if !isfinite(frame_dt) || frame_dt <= 0.0
        return _fallback_persistence(u0, steps)
    end

    sf = _as_static_array(static_fields, nx, ny)
    A = _build_coefficient_map(sf, _P_COEF[], nx, ny)
    Bx = _build_coefficient_map(sf, _X_COEF[], nx, ny)
    By = _build_coefficient_map(sf, _Y_COEF[], nx, ny)
    par = AcousticParams(
        A,
        Bx,
        By,
        max(_P_DAMP[], 0.0),
        max(_X_DAMP[], 0.0),
        max(_Y_DAMP[], 0.0),
    )

    # dt is an output cadence.  Tsit5 owns smaller adaptive internal steps,
    # with dtmax also capped by a conservative cell-CFL estimate.
    max_rate = 0.0
    @inbounds for j in 1:ny
        for i in 1:nx
            local_rate = sqrt(
                abs(A[i, j]) * (abs(Bx[i, j]) + abs(By[i, j])),
            )
            max_rate = max(max_rate, local_rate)
        end
    end
    internal_dt = min(frame_dt / 2.0, 0.45 / max(max_rate, 1.0e-8))
    internal_dt = max(internal_dt, frame_dt / 128.0)

    save_times = [k * frame_dt for k in 1:steps]
    problem = ODEProblem(
        _acoustic_rhs!,
        u0,
        (0.0, save_times[end]),
        par,
    )

    try
        solution = solve(
            problem,
            Tsit5();
            saveat = save_times,
            save_start = false,
            save_everystep = false,
            dense = false,
            reltol = 2.0e-3,
            abstol = 1.0e-6,
            dtmax = internal_dt,
            maxiters = 10^7,
        )
        length(solution.u) == steps ||
            return _fallback_persistence(u0, steps)

        out = Array{Float64,4}(undef, steps, nx, ny, 3)
        for k in 1:steps
            state = solution.u[k]
            all(isfinite, state) || return _fallback_persistence(u0, steps)
            out[k, :, :, :] .= state
        end
        return out
    catch
        # A solver failure should degrade to a valid v0 rather than invalidate
        # the whole candidate.
        return _fallback_persistence(u0, steps)
    end
end