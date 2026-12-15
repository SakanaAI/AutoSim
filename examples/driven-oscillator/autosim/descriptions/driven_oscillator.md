# driven_oscillator

Steady-state frequency response of a driven, damped linear oscillator in normalized units.

Each independent example gives two dimensionless driving inputs `driving_params = [omega_ratio, damping_ratio]`:
- `omega_ratio = omega / omega_0`: driving-to-natural angular frequency ratio in `[0.1, 3.0]`
- `damping_ratio = zeta`: dimensionless damping ratio in `[0.05, 1.0]` (log-uniform sampled)

The target `steady_response = [gain, phase_rad]` gives the steady-state displacement magnitude ratio `X / X_0` (`gain`) and phase lag in radians (`phase_rad`, wrapped in `[0, pi]`) under sinusoidal forcing with small independent multiplicative gain noise (2% std) and additive phase noise (0.02 rad std). There is no time axis; `predict(driving_params)` maps `[n, 2]` directly to `[n, 2]`, with optional `fit(train)` calibration of static gain or resonance parameters from the training split.
