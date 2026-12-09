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
stored-frame cadence, not a stable solver step: the simulation that produced the data advanced
with solver steps of 1.36e-2 (smallest `t_cool`) to 1.74e-2 (largest `t_cool`), so one stored
interval spans about 90 to 120 solver steps. Sub-step as the physics requires.

## Physical setup

Everywhere in astrophysical systems hot gas moves relative to cold gas, which leads to mixing,
and mixing populates intermediate-temperature gas that cools rapidly.

Cold, dense gas lies below and hot, dilute gas above. The two move relative to each other at
highly subsonic velocities. This setup is unstable to the Kelvin–Helmholtz instability, which is
seeded with small-scale noise that differs between simulations. The hot gas and the cold gas are
each in thermal equilibrium: heating and cooling are exactly balanced. Once the turbulence mixes
them, intermediate temperatures become populated. That gas is not in thermal equilibrium and
cooling beats heating, which drives a net mass flux from the hot phase to the cold phase. The
process occurs in the interstellar medium, and in the circumgalactic medium when cold clouds move
through the hot ambient medium.

## Governing equations (2D compressible Euler + radiative cooling)

```
d(rho)/dt   + div(rho*v)            = 0
d(rho*v)/dt + div(rho*v⊗v + P*I)    = 0
dE/dt       + div((E+P)*v)          = -E / t_cool
E = P/(gamma-1),  gamma = 5/3
```

`rho` is the density, `v` the 2D velocity, `P` the pressure, `E` the total energy, `t_cool` the
cooling time. Density is not directly cooled.

How to read the cooling term: The Well writes the sink as `-E/t_cool` and states that the energy
source term removes thermal energy fastest at intermediate temperatures between the hot and the
cold phase, while the pure phases are in thermal equilibrium. A sink `-E/t_cool` applied uniformly
to every cell is therefore not the process in the data. The source paper (Fielding et al. 2020,
3D runs of this setup) uses a cooling rate proportional to `rho^2 * Lambda(T)` with a log-normal
cooling curve `Lambda(T)` that peaks at the mixed temperature `T_mix = sqrt(T_hot * T_cold)` and is
about 100 times lower at `T_hot` and `T_cold`; there `t_cool` is the cooling time of gas at
`T_mix`. Temperature is `T = P / rho` in these units.

Other effects to capture: advective transport of all fields; adiabatic pressure–dilatation
coupling `dP/dt ≈ -gamma*P*div(v)`; and positivity (`rho>0`, `P>0`). Boundaries: periodic in x
(axis 1), zero-gradient (open) in y (axis 2).

## Initial conditions

Analytic, described in the source paper: the two phases start in pressure equilibrium, smoothly
connected across the interface, with a shear velocity along x. The Kelvin–Helmholtz instability is
seeded with grid-scale noise (and, in the paper's runs, a sinusoidal velocity perturbation normal
to the interface with a wavelength equal to the box width, amplitude `v_rel/25`, decaying away from
the interface). The noise seed is what varies between simulations with the same `t_cool`.

## Dataset layout

- Grid: 128 × 384, uniform Cartesian, domain x∈[-0.5,0.5], y∈[-1,2] (so dx=1/128, dy=3/384).
- Channels: `[density, pressure, velocity_x, velocity_y]` (the_well delivers t0 fields
  `[density, pressure]` then the t1 `velocity` components — pressure is channel 2, NOT last).
- `scalars[0] = t_cool` ∈ {0.03, 0.06, 0.10, 0.18, 0.32, 0.56, 1.00, 1.78, 3.16}.
- Time: 101 stored frames per trajectory, t from 0 to 159.7033, stored every 1.597033.
  All quantities are in dimensionless simulation units.
- Trajectories: 90 in the full dataset, 10 noise seeds for each of the 9 `t_cool` values.
- This is a chaotic, high-order problem (generated with Athena++, about 84 s on 48 CPU cores per
  simulation); exact reproduction is hard.

## What a good simulator reproduces

From The Well's dataset card: the mass flux from the hot phase to the cold phase, the turbulent
velocities, and the amount of mass per temperature bin (`T = pressure/density`). The source
paper's main result: the total volume-integrated radiative cooling is proportional to the net rate
of mass transfer from the hot to the cold phase, and both scale as `v_rel^(3/4) * t_cool^(-1/4)`.
Capturing cooling where the gas mixes, advection and dilatation is the goal.

Source: Fielding, Ostriker, Bryan & Jermyn (2020), "Multiphase gas and the fractal nature of
radiative turbulent mixing layers", ApJL 894, L24.
