using DifferentialEquations

const _ACOUSTIC_CAL = Dict{String,Float64}("time_scale" => 1.0)

@inline function _positive_coefficient(x, fallback::Float64)
    y = Float64(x)
    return isfinite(y) && y > 0.0 ? y : fallback
end

function fit(train)
    numerator = 0.0
    denominator = 0.0
    sample_count = 0

    for sample in train
        input = sample["data_in"]
        target = sample["data_out"]
        material = sample["static_fields"]
        frame_dt = Float64(sample["dt"])
        nx = size(input, 2)
        ny = size(input, 3)
        if nx < 3 || ny < 3 || !(isfinite(frame_dt) && frame_dt > 0.0)
            continue
        end

        last_t = size(input, 1)
        hx = 2.0 / (nx - 1)
        hy = 2.0 / (ny - 1)
        inv_2hx = 0.5 / hx
        inv_2hy = 0.5 / hy

        @inbounds for j in 2:(ny - 1), i in 2:(nx - 1)
            rho = _positive_coefficient(material[i, j, 1], 1.0)
            sound_speed = _positive_coefficient(material[i, j, 2], 0.0)

            div_v = (Float64(input[last_t, i + 1, j, 2]) -
                     Float64(input[last_t, i - 1, j, 2])) * inv_2hx +
                    (Float64(input[last_t, i, j + 1, 3]) -
                     Float64(input[last_t, i, j - 1, 3])) * inv_2hy
            grad_px = (Float64(input[last_t, i + 1, j, 1]) -
                       Float64(input[last_t, i - 1, j, 1])) * inv_2hx
            grad_py = (Float64(input[last_t, i, j + 1, 1]) -
                       Float64(input[last_t, i, j - 1, 1])) * inv_2hy

            rhs_p = -rho * sound_speed^2 * div_v
            rhs_vx = -grad_px / rho
            rhs_vy = -grad_py / rho
            observed_p = (Float64(target[1, i, j, 1]) -
                          Float64(input[last_t, i, j, 1])) / frame_dt
            observed_vx = (Float64(target[1, i, j, 2]) -
                           Float64(input[last_t, i, j, 2])) / frame_dt
            observed_vy = (Float64(target[1, i, j, 3]) -
                           Float64(input[last_t, i, j, 3])) / frame_dt

            numerator += rhs_p * observed_p + rhs_vx * observed_vx + rhs_vy * observed_vy
            denominator += rhs_p^2 + rhs_vx^2 + rhs_vy^2
        end
        sample_count += 1
    end

    raw_scale = denominator > eps(Float64) ? numerator / denominator : 1.0
    fitted_scale = clamp(isfinite(raw_scale) ? raw_scale : 1.0, 0.25, 2.0)
    _ACOUSTIC_CAL["time_scale"] = fitted_scale
    return "time_scale=$(round(fitted_scale, sigdigits=4)) from a train-only least-squares acoustic-RHS balance over $(sample_count) trajectories"
end

function rollout(initial_window, scalars, dt, n_steps, static_fields)
    nout = Int(n_steps)
    nx = size(initial_window, 2)
    ny = size(initial_window, 3)
    state0 = Array(initial_window[size(initial_window, 1), :, :, 1:3])
    trajectory = zeros(eltype(state0), max(nout, 0), nx, ny, 3)
    nout <= 0 && return trajectory

    frame_dt = Float64(dt)
    if !(isfinite(frame_dt) && frame_dt > 0.0) || nx < 3 || ny < 3
        for k in 1:nout
            @views trajectory[k, :, :, :] .= state0
        end
        return trajectory
    end

    rho_map = Matrix{Float64}(undef, nx, ny)
    sound_map = Matrix{Float64}(undef, nx, ny)
    @inbounds for j in 1:ny, i in 1:nx
        rho_map[i, j] = _positive_coefficient(static_fields[i, j, 1], 1.0)
        sound_map[i, j] = _positive_coefficient(static_fields[i, j, 2], 0.0)
    end

    hx = 2.0 / (nx - 1)
    hy = 2.0 / (ny - 1)
    inv_2hx = 0.5 / hx
    inv_2hy = 0.5 / hy
    time_scale = _ACOUSTIC_CAL["time_scale"]

    function acoustic_rhs!(du, u, parameters, time)
        state = reshape(u, nx, ny, 3)
        tendency = reshape(du, nx, ny, 3)
        fill!(du, zero(eltype(du)))

        @inbounds for j in 2:(ny - 1), i in 2:(nx - 1)
            rho = rho_map[i, j]
            sound_speed = sound_map[i, j]
            div_v = (state[i + 1, j, 2] - state[i - 1, j, 2]) * inv_2hx +
                    (state[i, j + 1, 3] - state[i, j - 1, 3]) * inv_2hy
            grad_px = (state[i + 1, j, 1] - state[i - 1, j, 1]) * inv_2hx
            grad_py = (state[i, j + 1, 1] - state[i, j - 1, 1]) * inv_2hy

            tendency[i, j, 1] = -time_scale * rho * sound_speed^2 * div_v
            tendency[i, j, 2] = -time_scale * grad_px / rho
            tendency[i, j, 3] = -time_scale * grad_py / rho
        end
        return nothing
    end

    max_sound = maximum(sound_map)
    max_frequency = time_scale * max_sound * sqrt(inv(hx^2) + inv(hy^2))
    cfl_dt = max_frequency > eps(Float64) ? 0.30 / max_frequency : frame_dt
    substeps = max(1, ceil(Int, frame_dt / cfl_dt))
    solver_dt = frame_dt / substeps
    save_times = frame_dt .* collect(1:nout)

    u0 = vec(copy(state0))
    problem = ODEProblem(acoustic_rhs!, u0, (0.0, save_times[end]))
    solution = solve(problem, Tsit5();
                     adaptive=false,
                     dt=solver_dt,
                     saveat=save_times,
                     save_start=false,
                     save_everystep=false,
                     dense=false)

    @inbounds for k in 1:nout
        predicted = reshape(solution.u[k], nx, ny, 3)
        @views trajectory[k, :, :, :] .= predicted
    end
    return trajectory
end