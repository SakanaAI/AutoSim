# Turbulent Radiative Layer — 2D (The Well)

## Task

Advance a 2D compressible flow with radiative cooling and roll out stably.

```python
def rollout(initial_window, scalars, dt, n_steps):
    # initial_window : np.ndarray [T, 128, 384, 4]  (T=6 observed frames; index -1 = most recent)
    # scalars        : np.ndarray [1]  -> scalars[0] = t_cool (cooling timescale)
    # dt             : float           -> stored-frame interval (1.597033, dimensionless sim time)
    # returns        : np.ndarray [n_steps, 128, 384, 4]
    #                  channels [density, pressure, velocity_x, velocity_y]
    ...
```

You own the time loop: emit the state at `t0 + k*dt` for `k = 1..n_steps`. `dt` is the
stored-frame cadence, not necessarily a stable solver step — sub-step as the physics requires.

## Physical setup

Cold dense gas below, hot dilute gas above, shearing subsonically → Kelvin–
Helmholtz turbulence. Intermediate-temperature mixed gas cools faster than it is
heated, driving mass flux from hot to cold.

## Governing equations (2D compressible Euler + radiative cooling)

```
d(rho)/dt   + div(rho*v)            = 0
d(rho*v)/dt + div(rho*v⊗v + P*I)    = 0
dE/dt       + div((E+P)*v)          = -E / t_cool
E = P/(gamma-1),  gamma = 5/3
```

The **dominant, distinguishing signal** is radiative cooling: with advection and
compression neglected, pressure/energy decay exactly exponentially,
`P(t+dt) ≈ P(t) * exp(-dt / t_cool)`. Density is not directly cooled.

Other effects to capture: advective transport of all fields; adiabatic
pressure–dilatation coupling `dP/dt ≈ -gamma*P*div(v)`; and positivity
(`rho>0`, `P>0`). Boundaries: periodic in x (axis 1), zero-gradient (open) in
y (axis 2).

## Dataset layout

- Grid: 128 × 384, domain x∈[-0.5,0.5], y∈[-1,2] (so dx=1/128, dy=3/384).
- Channels: `[density, pressure, velocity_x, velocity_y]` (the_well delivers t0 fields
  `[density, pressure]` then the t1 `velocity` components — pressure is channel 2, NOT last).
- `scalars[0] = t_cool` ∈ {0.03, 0.06, 0.10, 0.18, 0.32, 0.56, 1.00, 1.78, 3.16}.
- This is a chaotic, high-order problem (generated with Athena++); exact
  reproduction is hard. Capturing cooling + advection + dilatation is the goal.
