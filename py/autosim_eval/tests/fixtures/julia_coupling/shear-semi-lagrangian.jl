using Statistics

# The Dedalus reference uses a 1 x 2 periodic domain.  This deliberately bounded
# v0 carries across its periodic passive-tracer transport, but defers the full
# nonlinear Navier-Stokes/projection update to a later candidate.
const _DOMAIN_X = 1.0
const _DOMAIN_Y = 2.0
const _TRACER_ADVECT_BLEND = Ref{Float64}(1.0)

@inline function _periodic_bilerp(a::AbstractMatrix, x::Float64, y::Float64)
    nx, ny = size(a)

    # Coordinates are expressed in one-based grid-index units.  Values between
    # nx and nx+1 (or ny and ny+1) interpolate across the periodic seam.
    xw = mod(x - 1.0, Float64(nx)) + 1.0
    yw = mod(y - 1.0, Float64(ny)) + 1.0
    i0 = floor(Int, xw)
    j0 = floor(Int, yw)
    fx = xw - i0
    fy = yw - j0
    i1 = i0 == nx ? 1 : i0 + 1
    j1 = j0 == ny ? 1 : j0 + 1

    a00 = Float64(a[i0, j0])
    a10 = Float64(a[i1, j0])
    a01 = Float64(a[i0, j1])
    a11 = Float64(a[i1, j1])
    return (1.0 - fy) * ((1.0 - fx) * a00 + fx * a10) +
           fy * ((1.0 - fx) * a01 + fx * a11)
end

"""
    _advect_tracer!(dest, src, velocity_x, velocity_y, h)

Advance a scalar through one stored-frame interval with a periodic,
semi-Lagrangian step.  Midpoint (RK2) characteristic backtracing accounts for
the broad spatial variation in the observed velocity.  Semi-Lagrangian
transport is not subject to the explicit Euler CFL restriction, so `h` may be
the stored-frame cadence directly.
"""
function _advect_tracer!(
    dest::AbstractMatrix,
    src::AbstractMatrix,
    velocity_x::AbstractMatrix,
    velocity_y::AbstractMatrix,
    h::Float64,
)
    nx, ny = size(src)
    xcells_per_unit = Float64(nx) / _DOMAIN_X
    ycells_per_unit = Float64(ny) / _DOMAIN_Y

    @inbounds for j in 1:ny
        for i in 1:nx
            u0 = Float64(velocity_x[i, j])
            v0 = Float64(velocity_y[i, j])

            xmid = Float64(i) - 0.5 * h * u0 * xcells_per_unit
            ymid = Float64(j) - 0.5 * h * v0 * ycells_per_unit
            umid = _periodic_bilerp(velocity_x, xmid, ymid)
            vmid = _periodic_bilerp(velocity_y, xmid, ymid)

            xback = Float64(i) - h * umid * xcells_per_unit
            yback = Float64(j) - h * vmid * ycells_per_unit
            dest[i, j] = _periodic_bilerp(src, xback, yback)
        end
    end
    return dest
end

function _window_calibrated_blend(initial_window, h::Float64, prior::Float64)
    nt = size(initial_window, 1)
    nt < 2 && return prior

    previous = Float64.(initial_window[nt - 1, :, :, 1])
    current = Float64.(initial_window[nt, :, :, 1])
    velocity_x = Float64.(initial_window[nt - 1, :, :, 3])
    velocity_y = Float64.(initial_window[nt - 1, :, :, 4])
    predicted = similar(previous)
    _advect_tracer!(predicted, previous, velocity_x, velocity_y, h)

    nx, ny = size(previous)
    stride_x = max(1, nx ÷ 96)
    stride_y = max(1, ny ÷ 128)
    numerator = 0.0
    denominator = 0.0
    @inbounds for j in 1:stride_y:ny
        for i in 1:stride_x:nx
            model_delta = predicted[i, j] - previous[i, j]
            observed_delta = current[i, j] - previous[i, j]
            numerator += model_delta * observed_delta
            denominator += model_delta * model_delta
        end
    end

    if denominator <= 1.0e-20 || numerator <= 0.0
        return prior
    end
    local_blend = clamp(numerator / denominator, 0.0, 1.0)
    return clamp(0.75 * local_blend + 0.25 * prior, 0.0, 1.0)
end

"""
Fit the sole v0 calibration: how much of the one-step semi-Lagrangian tracer
increment is supported by labelled train transitions.  The update rule itself
remains fixed.
"""
function fit(train)
    numerator = 0.0
    denominator = 0.0
    persistence_sse = 0.0
    records_used = 0

    for record_index in 1:min(length(train), 8)
        sample = train[record_index]
        data_in = sample["data_in"]
        data_out = sample["data_out"]
        size(data_in, 1) < 1 && continue
        size(data_out, 1) < 1 && continue

        tracer = Float64.(data_in[end, :, :, 1])
        velocity_x = Float64.(data_in[end, :, :, 3])
        velocity_y = Float64.(data_in[end, :, :, 4])
        target = Float64.(data_out[1, :, :, 1])
        predicted = similar(tracer)
        _advect_tracer!(
            predicted,
            tracer,
            velocity_x,
            velocity_y,
            Float64(sample["dt"]),
        )

        nx, ny = size(tracer)
        stride_x = max(1, nx ÷ 64)
        stride_y = max(1, ny ÷ 128)
        @inbounds for j in 1:stride_y:ny
            for i in 1:stride_x:nx
                model_delta = predicted[i, j] - tracer[i, j]
                target_delta = target[i, j] - tracer[i, j]
                numerator += model_delta * target_delta
                denominator += model_delta * model_delta
                persistence_sse += target_delta * target_delta
            end
        end
        records_used += 1
    end

    blend = denominator > 1.0e-20 ?
            clamp(numerator / denominator, 0.0, 1.0) : 1.0
    _TRACER_ADVECT_BLEND[] = blend

    fitted_sse = max(
        0.0,
        persistence_sse - 2.0 * blend * numerator + blend * blend * denominator,
    )
    residual_ratio = persistence_sse > 1.0e-20 ?
                     sqrt(fitted_sse / persistence_sse) : 1.0

    return "broad periodic velocity/pressure lobes evolve slowly; fitted tracer-advection blend=$(round(blend, sigdigits=4)) on $(records_used) records, one-step residual/persistence=$(round(residual_ratio, sigdigits=4)); v0 deliberately defers the reference Navier-Stokes projection"
end

function rollout(initial_window, scalars, dt, n_steps)
    ndims(initial_window) == 4 ||
        throw(ArgumentError("initial_window must have shape [T, LX, LY, F]"))
    nt, nx, ny, nf = size(initial_window)
    nt >= 1 || throw(ArgumentError("initial_window must contain at least one frame"))
    nf >= 4 || throw(ArgumentError("shear_ds requires four dynamic fields"))

    steps = Int(n_steps)
    steps >= 0 || throw(ArgumentError("n_steps must be nonnegative"))
    h = Float64(dt)
    isfinite(h) || throw(ArgumentError("dt must be finite"))
    h >= 0.0 || throw(ArgumentError("dt must be nonnegative"))

    # Float32 matches the stored dataset precision and keeps deep rollouts within
    # a practical memory footprint.
    trajectory = Array{Float32}(undef, steps, nx, ny, nf)
    steps == 0 && return trajectory

    latest = Float32.(initial_window[end, :, :, :])
    tracer = Float64.(initial_window[end, :, :, 1])
    pressure = Float64.(initial_window[end, :, :, 2])
    velocity_x = Float64.(initial_window[end, :, :, 3])
    velocity_y = Float64.(initial_window[end, :, :, 4])

    # Periodic incompressible flow conserves tracer mean, and the stored
    # pressure uses the zero-mean gauge.
    tracer_mean = mean(tracer)
    pressure .-= mean(pressure)

    blend = _window_calibrated_blend(
        initial_window,
        h,
        _TRACER_ADVECT_BLEND[],
    )
    next_tracer = similar(tracer)

    # `scalars` (Re, Sc) enter only the omitted viscous/diffusive terms in this
    # intentionally single-dominant-term v0.
    _ = scalars

    for step in 1:steps
        _advect_tracer!(next_tracer, tracer, velocity_x, velocity_y, h)
        @inbounds for index in eachindex(tracer)
            next_tracer[index] =
                tracer[index] + blend * (next_tracer[index] - tracer[index])
        end
        next_tracer .+= tracer_mean - mean(next_tracer)
        tracer, next_tracer = next_tracer, tracer

        trajectory[step, :, :, :] .= latest
        trajectory[step, :, :, 1] .= tracer
        trajectory[step, :, :, 2] .= pressure
    end

    return trajectory
end