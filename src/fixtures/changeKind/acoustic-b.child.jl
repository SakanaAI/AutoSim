# PARENT: scatter_ds-s003
using OrdinaryDiffEq

# Adapted from the variable-coefficient acoustics generator:
# Copyright (c) 2024 Polymathic AI. BSD-3-Clause.
# Source: github.com/PolymathicAI/the_well, datasets/
# scatter_ds/generation/
# acoustics_2d_interface_random_medium.py
# Single increment: use rate 256/255 instead of the midpoint-fitted rate.
# This makes rate/(2/255) equal to 1/(2/256), the generator's cell spacing.
# Keep the parent's MC reconstruction, impedance solver, boundaries and Tsit5.
# Internal state: [pressure, velocity_y, velocity_x].
# Returned state: [pressure, velocity_x, velocity_y].

const _ACOUSTIC_V0_RATE = Ref(256.0 / 255.0)

function fit(train)
    xy = 0.0
    xx = 0.0
    yy = 0.0
    count = 0
    _ACOUSTIC_V0_RATE[] = 256.0 / 255.0
    for r in 1:min(length(train), 8)
        s = train[r]
        haskey(s, "static_fields") || continue
        w = s["data_in"]
        target = s["data_out"]
        medium = s["static_fields"]
        nt, nx, ny, _ = size(w)
        size(target, 1) > 0 || continue
        interval = Float64(s["dt"])
        interval > 0 || continue
        dy = 2.0 / max(ny - 1, 1)
        # Retain the parent's midpoint y-momentum measurement as a diagnostic;
        # it no longer overwrites the generator-consistent propagation rate.
        for j in 3:4:(ny - 2), i in 3:4:(nx - 2)
            rho = Float64(medium[i, j, 1])
            gp = (Float64(w[nt, i, j + 1, 1]) + Float64(target[1, i, j + 1, 1])
                - Float64(w[nt, i, j - 1, 1]) - Float64(target[1, i, j - 1, 1])) / (4.0 * dy)
            force = -gp / rho
            acceleration = (Float64(target[1, i, j, 3]) - Float64(w[nt, i, j, 3])) / interval
            xy += force * acceleration
            xx += force * force
            yy += acceleration * acceleration
            count += 1
        end
    end
    measured_rate = xx > 1.0e-20 ? xy / xx : NaN
    rate = _ACOUSTIC_V0_RATE[]
    residual = yy > 1.0e-20 ? max(0.0, yy - 2.0 * rate * xy + rate^2 * xx) / yy : 0.0
    measured_residual = xx > 1.0e-20 && yy > 1.0e-20 ? max(0.0, yy - xy^2 / xx) / yy : 0.0
    return "Single change: fixed rate=$(round(rate, sigdigits=7)) on spacing 2/(N-1), matching generator spacing 2/256 at N=256. Train midpoint y-momentum diagnostic: fitted rate=$(round(measured_rate, sigdigits=5)), normalized residual=$(round(measured_residual, sigdigits=4)); residual at fixed rate=$(round(residual, sigdigits=4)), n=$count. The diagnostic no longer sets propagation speed. Preserve MC characteristic reconstruction, impedance faces, low-wall/high-extrapolation boundaries and CFL. Retain the parent's departure from the classic generator: method-of-lines Tsit5 instead of its transverse-corrected update."
end

@inline function _acoustic_mc(a, b)
    if a * b <= 0.0
        return 0.0
    end
    return copysign(min(0.5 * abs(a + b), 2.0 * abs(a), 2.0 * abs(b)), a)
end

function _acoustic_slopes!(sx, sy, q, z)
    nx, ny, _ = size(q)
    fill!(sx, 0.0)
    fill!(sy, 0.0)
    # Limit increments in p +/- Z_local*v_normal, not differences of Z*v.
    # Thus constant pressure and normal velocity remain stationary even when
    # the impedance jumps. Density, sound speed and impedance are never smoothed
    # or reconstructed across a face. Boundary-cell slopes stay zero.
    @inbounds for j in 2:(ny - 1), i in 1:nx
        zi = z[i, j]
        dp_left = q[i, j, 1] - q[i, j - 1, 1]
        dp_right = q[i, j + 1, 1] - q[i, j, 1]
        dv_left = q[i, j, 2] - q[i, j - 1, 2]
        dv_right = q[i, j + 1, 2] - q[i, j, 2]
        plus = _acoustic_mc(dp_left + zi * dv_left, dp_right + zi * dv_right)
        minus = _acoustic_mc(dp_left - zi * dv_left, dp_right - zi * dv_right)
        sy[i, j, 1] = 0.5 * (plus + minus)
        sy[i, j, 2] = 0.5 * (plus - minus) / zi
    end
    @inbounds for j in 1:ny, i in 2:(nx - 1)
        zi = z[i, j]
        dp_left = q[i, j, 1] - q[i - 1, j, 1]
        dp_right = q[i + 1, j, 1] - q[i, j, 1]
        du_left = q[i, j, 3] - q[i - 1, j, 3]
        du_right = q[i + 1, j, 3] - q[i, j, 3]
        plus = _acoustic_mc(dp_left + zi * du_left, dp_right + zi * du_right)
        minus = _acoustic_mc(dp_left - zi * du_left, dp_right - zi * du_right)
        sx[i, j, 1] = 0.5 * (plus + minus)
        sx[i, j, 2] = 0.5 * (plus - minus) / zi
    end
    return nothing
end

function _acoustic_v0_rhs!(dq, q, m, t)
    nx, ny, _ = size(q)
    pf = m.pressure_face
    vf = m.velocity_face
    px = m.pressure_face_x
    ux = m.velocity_face_x
    z = m.impedance
    sx = m.slope_x
    sy = m.slope_y
    _acoustic_slopes!(sx, sy, q, z)
    @inbounds for i in 1:nx
        # Mirror normal velocity at the low-y wall; extrapolate high-y.
        pf[i, 1] = q[i, 1, 1] - z[i, 1] * q[i, 1, 2]
        vf[i, 1] = 0.0
        pf[i, ny + 1] = q[i, ny, 1]
        vf[i, ny + 1] = q[i, ny, 2]
    end
    @inbounds for j in 2:ny, i in 1:nx
        zl, zr = z[i, j - 1], z[i, j]
        pl = q[i, j - 1, 1] + 0.5 * sy[i, j - 1, 1]
        pr = q[i, j, 1] - 0.5 * sy[i, j, 1]
        vl = q[i, j - 1, 2] + 0.5 * sy[i, j - 1, 2]
        vr = q[i, j, 2] - 0.5 * sy[i, j, 2]
        denominator = zl + zr
        pf[i, j] = (zr * pl + zl * pr + zl * zr * (vl - vr)) / denominator
        vf[i, j] = (pl - pr + zl * vl + zr * vr) / denominator
    end
    @inbounds for j in 1:ny
        # Identical Riemann boundary treatment along x.
        px[1, j] = q[1, j, 1] - z[1, j] * q[1, j, 3]
        ux[1, j] = 0.0
        px[nx + 1, j] = q[nx, j, 1]
        ux[nx + 1, j] = q[nx, j, 3]
    end
    @inbounds for j in 1:ny, i in 2:nx
        zl, zr = z[i - 1, j], z[i, j]
        pl = q[i - 1, j, 1] + 0.5 * sx[i - 1, j, 1]
        pr = q[i, j, 1] - 0.5 * sx[i, j, 1]
        vl = q[i - 1, j, 3] + 0.5 * sx[i - 1, j, 2]
        vr = q[i, j, 3] - 0.5 * sx[i, j, 2]
        denominator = zl + zr
        px[i, j] = (zr * pl + zl * pr + zl * zr * (vl - vr)) / denominator
        ux[i, j] = (pl - pr + zl * vl + zr * vr) / denominator
    end
    @inbounds for j in 1:ny, i in 1:nx
        dq[i, j, 1] = -m.bulk[i, j] * (
            m.rate_over_dy * (vf[i, j + 1] - vf[i, j])
            + m.rate_over_dx * (ux[i + 1, j] - ux[i, j]))
        dq[i, j, 2] = -m.rate_over_dy * m.inverse_density[i, j] * (pf[i, j + 1] - pf[i, j])
        dq[i, j, 3] = -m.rate_over_dx * m.inverse_density[i, j] * (px[i + 1, j] - px[i, j])
    end
    return nothing
end

function rollout(initial_window, scalars, dt, n_steps, static_fields)
    nt, nx, ny, _ = size(initial_window)
    n = Int(n_steps)
    prediction = zeros(Float32, n, nx, ny, 3)
    n == 0 && return prediction

    q = zeros(Float64, nx, ny, 3)
    bulk = zeros(Float64, nx, ny)
    inverse_density = similar(bulk)
    impedance = similar(bulk)
    cmax = 0.0
    @inbounds for j in 1:ny, i in 1:nx
        rho = Float64(static_fields[i, j, 1])
        c = Float64(static_fields[i, j, 2])
        bulk[i, j] = rho * c^2
        inverse_density[i, j] = 1.0 / rho
        impedance[i, j] = rho * c
        cmax = max(cmax, c)
        q[i, j, 1] = Float64(initial_window[nt, i, j, 1])
        q[i, j, 2] = Float64(initial_window[nt, i, j, 3])
        q[i, j, 3] = Float64(initial_window[nt, i, j, 2])
    end

    interval = Float64(dt)
    dx = 2.0 / max(nx - 1, 1)
    dy = 2.0 / max(ny - 1, 1)
    rate = _ACOUSTIC_V0_RATE[]
    m = (bulk=bulk, inverse_density=inverse_density, impedance=impedance,
         pressure_face=zeros(Float64, nx, ny + 1),
         velocity_face=zeros(Float64, nx, ny + 1),
         pressure_face_x=zeros(Float64, nx + 1, ny),
         velocity_face_x=zeros(Float64, nx + 1, ny),
         slope_x=zeros(Float64, nx, ny, 2),
         slope_y=zeros(Float64, nx, ny, 2),
         rate_over_dy=rate / dy, rate_over_dx=rate / dx)
    # Unchanged two-dimensional CFL rule and output-time semantics.
    subdivisions = max(1, ceil(Int, interval * rate * cmax * (1.0 / dx + 1.0 / dy) / 0.6))
    save_times = [k * interval for k in 1:n]
    problem = ODEProblem(_acoustic_v0_rhs!, q, (0.0, save_times[end]), m)
    solution = solve(problem, Tsit5(); adaptive=false, dt=interval / subdivisions,
                     saveat=save_times, tstops=save_times, save_start=false,
                     save_everystep=false, dense=false)
    for k in 1:n
        state = solution.u[k]
        @inbounds for j in 1:ny, i in 1:nx
            prediction[k, i, j, 1] = state[i, j, 1]
            prediction[k, i, j, 2] = state[i, j, 3]
            prediction[k, i, j, 3] = state[i, j, 2]
        end
    end
    return prediction
end