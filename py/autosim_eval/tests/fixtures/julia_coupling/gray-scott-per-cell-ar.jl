# Minimal v0: retain the measured local temporal trend of the two fields.
# The next iteration can replace this empirical balance with the full
# periodic Gray--Scott reaction-diffusion operator.

const _TREND_RETENTION = ones(Float64, 2)

function fit(train)
    numerator = zeros(Float64, 2)
    denominator = zeros(Float64, 2)

    for sample in train
        data_in = sample["data_in"]
        data_out = sample["data_out"]
        T, LX, LY, NF = size(data_in)
        R = size(data_out, 1)
        scored_fields = min(NF, 2)

        # Regress each stored-frame increment on its immediate predecessor.
        # Include both observed and labelled train frames, but never use a
        # validation or test target.
        @inbounds for f in 1:scored_fields
            for t in 3:T
                for j in 1:LY, i in 1:LX
                    previous_delta = Float64(data_in[t - 1, i, j, f]) -
                                     Float64(data_in[t - 2, i, j, f])
                    current_delta = Float64(data_in[t, i, j, f]) -
                                    Float64(data_in[t - 1, i, j, f])
                    numerator[f] += previous_delta * current_delta
                    denominator[f] += previous_delta * previous_delta
                end
            end

            if R > 0 && T > 1
                for j in 1:LY, i in 1:LX
                    previous_delta = Float64(data_in[T, i, j, f]) -
                                     Float64(data_in[T - 1, i, j, f])
                    current_delta = Float64(data_out[1, i, j, f]) -
                                    Float64(data_in[T, i, j, f])
                    numerator[f] += previous_delta * current_delta
                    denominator[f] += previous_delta * previous_delta
                end
            end

            for r in 2:R
                for j in 1:LY, i in 1:LX
                    if r == 2
                        previous_delta = Float64(data_out[1, i, j, f]) -
                                         Float64(data_in[T, i, j, f])
                    else
                        previous_delta = Float64(data_out[r - 1, i, j, f]) -
                                         Float64(data_out[r - 2, i, j, f])
                    end
                    current_delta = Float64(data_out[r, i, j, f]) -
                                    Float64(data_out[r - 1, i, j, f])
                    numerator[f] += previous_delta * current_delta
                    denominator[f] += previous_delta * previous_delta
                end
            end
        end
    end

    for f in eachindex(_TREND_RETENTION)
        if denominator[f] > eps(Float64)
            # This is a deliberately bounded v0: attenuation is allowed, while
            # an unstable train estimate cannot amplify indefinitely.
            _TREND_RETENTION[f] = clamp(numerator[f] / denominator[f], 0.0, 1.0)
        else
            _TREND_RETENTION[f] = 1.0
        end
    end

    rho_a = round(_TREND_RETENTION[1], sigdigits = 5)
    rho_b = round(_TREND_RETENTION[2], sigdigits = 5)
    return "local frame-increment retention fitted on train: A=$(rho_a), B=$(rho_b); visual changes are concentrated at filament edges and tips"
end

function rollout(initial_window, scalars, dt, n_steps)
    T, LX, LY, NF = size(initial_window)
    steps = Int(n_steps)
    trajectory = zeros(Float32, steps, LX, LY, NF)

    if steps == 0
        return trajectory
    end

    state = zeros(Float64, LX, LY, NF)
    rate = zeros(Float64, LX, LY, NF)
    frame_dt = Float64(dt)

    @inbounds for f in 1:NF, j in 1:LY, i in 1:LX
        state[i, j, f] = Float64(initial_window[T, i, j, f])
        if T > 1 && frame_dt != 0.0
            rate[i, j, f] = (Float64(initial_window[T, i, j, f]) -
                             Float64(initial_window[T - 1, i, j, f])) / frame_dt
        end
    end

    @inbounds for step in 1:steps
        for f in 1:NF
            retention = f <= length(_TREND_RETENTION) ?
                        _TREND_RETENTION[f] : 1.0
            for j in 1:LY, i in 1:LX
                rate[i, j, f] *= retention
                state[i, j, f] += frame_dt * rate[i, j, f]
                trajectory[step, i, j, f] = Float32(state[i, j, f])
            end
        end
    end

    return trajectory
end