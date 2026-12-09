# PARENT: scatter_ds-s001
# CHANGE: MC-limited characteristic spatial reconstruction only.
using OrdinaryDiffEq

# Adapted from the variable-coefficient acoustics and boundary treatment in
# the_well/datasets/scatter_ds/generation/
# acoustics_2d_interface_random_medium.py, Copyright (c) 2024 Polymathic AI.
# The training visual has curved moving fronts and a sharp velocity_y interface.
# The retained parent's step-32 pressure crests are broadened, especially at
# upper-left arcs and lower crossings; its step-1 fronts are much sharper.
# Restore MC spatial limiting while retaining the parent's unsplit method of
# lines, impedance solves, asymmetric walls, calibration and Tsit5 stepping.
# This is MUSCL reconstruction, not Clawpack's fully discrete transverse update.

const _ACOUSTIC_TIME_SCALE = Ref(1.0)

function _acoustic_frame(a, t)
    nx, ny = size(a, 2), size(a, 3)
    q = Array{Float64}(undef, nx, ny, 3)
    for f in 1:3, j in 1:ny, i in 1:nx
        q[i,j,f] = Float64(a[t,i,j,f])
    end
    return q
end

function _acoustic_materials(static_fields, nx, ny)
    c = Matrix{Float64}(undef, nx, ny)
    z = similar(c)
    bulk = similar(c)
    for j in 1:ny, i in 1:nx
        rho = Float64(static_fields[i,j,1])
        speed = Float64(static_fields[i,j,2])
        if !(isfinite(rho) && isfinite(speed) && rho > 0 && speed > 0)
            error("Acoustic density and speed must be finite and positive")
        end
        c[i,j] = speed
        z[i,j] = rho * speed
        bulk[i,j] = rho * speed^2
    end
    return c, z, bulk
end

@inline function _acoustic_mc(a, b)
    if (a > 0.0 && b > 0.0) || (a < 0.0 && b < 0.0)
        return copysign(min(2.0 * abs(a), 2.0 * abs(b),
                            0.5 * abs(a + b)), a)
    end
    return 0.0
end

@inline function _acoustic_characteristic_slope(dpm, dvm, dpp, dvp, z)
    # Project both differences using this cell's fixed impedance. Limiting
    # p +/- Z*v as whole fields would incorrectly differentiate the medium.
    wm = _acoustic_mc(0.5 * (dvm - dpm / z),
                      0.5 * (dvp - dpp / z))
    wp = _acoustic_mc(0.5 * (dvm + dpm / z),
                      0.5 * (dvp + dpp / z))
    return z * (wp - wm), wp + wm
end

function _acoustic_rhs!(dq, q, coefficients, t)
    c, z, bulk, sx, sy, slopes = coefficients
    nx, ny = size(c)

    # Cell slopes in [p_x, u_x, p_y, v_y], measured per grid cell.
    # Low ghosts reflect the normal velocity and copy pressure. High ghosts
    # extrapolate, making the high-edge MC slopes zero automatically.
    @inbounds for j in 1:ny, i in 1:nx
        pxm = i > 1 ? q[i,j,1] - q[i-1,j,1] : 0.0
        uxm = i > 1 ? q[i,j,2] - q[i-1,j,2] : 2.0 * q[i,j,2]
        pxp = i < nx ? q[i+1,j,1] - q[i,j,1] : 0.0
        uxp = i < nx ? q[i+1,j,2] - q[i,j,2] : 0.0
        spx, sux = _acoustic_characteristic_slope(pxm, uxm, pxp, uxp, z[i,j])
        pym = j > 1 ? q[i,j,1] - q[i,j-1,1] : 0.0
        vym = j > 1 ? q[i,j,3] - q[i,j-1,3] : 2.0 * q[i,j,3]
        pyp = j < ny ? q[i,j+1,1] - q[i,j,1] : 0.0
        vyp = j < ny ? q[i,j+1,3] - q[i,j,3] : 0.0
        spy, svy = _acoustic_characteristic_slope(pym, vym, pyp, vyp, z[i,j])
        slopes[i,j,1] = spx
        slopes[i,j,2] = sux
        slopes[i,j,3] = spy
        slopes[i,j,4] = svy

        # Reconstruction requires the within-cell total fluctuation A*Delta q
        # as well as the face fluctuations. Together these equal differences
        # of face Riemann pressure/velocity, with coefficients kept local.
        dq[i,j,1] = -bulk[i,j] * (sx * sux + sy * svy)
        dq[i,j,2] = -sx * (c[i,j] / z[i,j]) * spx
        dq[i,j,3] = -sy * (c[i,j] / z[i,j]) * spy
    end

    # The parent's exact variable-impedance Riemann fluctuations now act on
    # the reconstructed states at each face, rather than cell averages.
    @inbounds for j in 1:ny, i in 2:nx
        dp = q[i,j,1] - q[i-1,j,1] -
             0.5 * (slopes[i,j,1] + slopes[i-1,j,1])
        dv = q[i,j,2] - q[i-1,j,2] -
             0.5 * (slopes[i,j,2] + slopes[i-1,j,2])
        zl, zr = z[i-1,j], z[i,j]
        am = (zr * dv - dp) / (zl + zr)
        ap = (zl * dv + dp) / (zl + zr)
        dq[i-1,j,1] -= sx * bulk[i-1,j] * am
        dq[i-1,j,2] += sx * c[i-1,j] * am
        dq[i,j,1] -= sx * bulk[i,j] * ap
        dq[i,j,2] -= sx * c[i,j] * ap
    end
    @inbounds for j in 2:ny, i in 1:nx
        dp = q[i,j,1] - q[i,j-1,1] -
             0.5 * (slopes[i,j,3] + slopes[i,j-1,3])
        dv = q[i,j,3] - q[i,j-1,3] -
             0.5 * (slopes[i,j,4] + slopes[i,j-1,4])
        zl, zr = z[i,j-1], z[i,j]
        am = (zr * dv - dp) / (zl + zr)
        ap = (zl * dv + dp) / (zl + zr)
        dq[i,j-1,1] -= sy * bulk[i,j-1] * am
        dq[i,j-1,3] += sy * c[i,j-1] * am
        dq[i,j,1] -= sy * bulk[i,j] * ap
        dq[i,j,3] -= sy * c[i,j] * ap
    end

    # Apply the same wall reflection to the reconstructed low-side state.
    # Extrapolating high boundaries have zero slopes and zero ghost jumps.
    @inbounds for j in 1:ny
        uedge = q[1,j,2] - 0.5 * slopes[1,j,2]
        dq[1,j,1] -= sx * bulk[1,j] * uedge
        dq[1,j,2] -= sx * c[1,j] * uedge
    end
    @inbounds for i in 1:nx
        vedge = q[i,1,3] - 0.5 * slopes[i,1,4]
        dq[i,1,1] -= sy * bulk[i,1] * vedge
        dq[i,1,3] -= sy * c[i,1] * vedge
    end
    return nothing
end

function rollout(initial_window, scalars, dt, n_steps, static_fields)
    nx, ny = size(initial_window, 2), size(initial_window, 3)
    steps = Int(n_steps)
    trajectory = zeros(Float32, steps, nx, ny, 3)
    steps == 0 && return trajectory
    frame_dt = Float64(dt)
    frame_dt > 0 || error("dt must be positive")
    nx > 1 && ny > 1 || error("Acoustics requires two spatial axes")

    q0 = _acoustic_frame(initial_window, size(initial_window, 1))
    c, z, bulk = _acoustic_materials(static_fields, nx, ny)
    dx, dy = 2.0 / (nx - 1), 2.0 / (ny - 1)
    scale = _ACOUSTIC_TIME_SCALE[]
    slopes = zeros(Float64, nx, ny, 4)
    coefficients = (c, z, bulk, scale / dx, scale / dy, slopes)

    # dt is an OUTPUT interval. Keep the parent's fastest-wave CFL bound.
    rate = scale * maximum(c) * (1.0 / dx + 1.0 / dy)
    substeps = max(1, ceil(Int, frame_dt * rate / 0.8))
    times = [k * frame_dt for k in 1:steps]
    problem = ODEProblem(_acoustic_rhs!, q0, (0.0, times[end]), coefficients)
    solution = solve(problem, Tsit5(); adaptive=false,
                     dt=frame_dt / substeps, saveat=times,
                     save_start=false, save_end=true, save_everystep=false,
                     dense=false, maxiters=10^7)
    length(solution.u) == steps || error("Incomplete acoustic integration")
    for k in 1:steps
        state = solution.u[k]
        @inbounds for f in 1:3, j in 1:ny, i in 1:nx
            trajectory[k,i,j,f] = state[i,j,f]
        end
    end
    return trajectory
end

function fit(train)
    # Preserve the parent's calibration: fit the physical balance, not scores.
    # Endpoint averaging centers the observed derivative in time.
    numerator = 0.0
    denominator = 0.0
    target_energy = 0.0
    count = 0
    for record_index in 1:min(length(train), 8)
        s = train[record_index]
        haskey(s, "static_fields") || continue
        a, b = s["data_in"], s["data_out"]
        size(b, 1) > 0 || continue
        q0 = _acoustic_frame(a, size(a, 1))
        q1 = _acoustic_frame(b, 1)
        nx, ny = size(q0, 1), size(q0, 2)
        c, z, bulk = _acoustic_materials(s["static_fields"], nx, ny)
        rho = z ./ c
        midpoint = 0.5 .* (q0 .+ q1)
        derivative = (q1 .- q0) ./ Float64(s["dt"])
        idx, idy = (nx - 1) / 4.0, (ny - 1) / 4.0
        @inbounds for j in 3:3:(ny-2), i in 3:3:(nx-2)
            r = rho[i,j]
            # Do not use centered derivatives across material discontinuities.
            jump = max(abs(rho[i-1,j]-r), abs(rho[i+1,j]-r),
                       abs(rho[i,j-1]-r), abs(rho[i,j+1]-r))
            jump > 0.05 * r && continue
            rp = -bulk[i,j] * (
                idx * (midpoint[i+1,j,2]-midpoint[i-1,j,2]) +
                idy * (midpoint[i,j+1,3]-midpoint[i,j-1,3]))
            ru = -idx * (midpoint[i+1,j,1]-midpoint[i-1,j,1]) / r
            rv = -idy * (midpoint[i,j+1,1]-midpoint[i,j-1,1]) / r
            dp, du, dv = derivative[i,j,1], derivative[i,j,2], derivative[i,j,3]
            weightp = 1.0 / bulk[i,j]
            numerator += weightp * rp * dp + r * (ru * du + rv * dv)
            denominator += weightp * rp^2 + r * (ru^2 + rv^2)
            target_energy += weightp * dp^2 + r * (du^2 + dv^2)
            count += 1
        end
    end
    raw = denominator > 1e-20 ? numerator / denominator : 1.0
    scale = isfinite(raw) ? clamp(raw, 0.8, 1.2) : 1.0
    _ACOUSTIC_TIME_SCALE[] = scale
    residual = max(0.0, target_energy - 2scale*numerator + scale^2*denominator)
    fraction = target_energy > 1e-20 ? residual / target_energy : 0.0
    return "MC reconstruction increment; acoustic time scale=$(round(scale, sigdigits=5)), unconstrained=$(round(raw, sigdigits=5)); energy-weighted balance residual fraction=$(round(fraction, sigdigits=4)) on $count smooth train cells. Parent calibration, variable-impedance solves, low-wall/high-extrapolation BCs, spacing 2/(n-1), Tsit5 and CFL are retained. MC limits characteristic differences using fixed local impedance; within-cell fluctuations complete the reconstruction. Unlike the classic reference, this remains a semidiscrete unsplit operator with Tsit5 rather than its fully discrete transverse correction."
end

# BSD 3-Clause License for the cited reference adaptation:
# Copyright (c) 2024, Polymathic AI. All rights reserved.
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors
#    may be used to endorse or promote products derived from this software
#    without specific prior written permission.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.