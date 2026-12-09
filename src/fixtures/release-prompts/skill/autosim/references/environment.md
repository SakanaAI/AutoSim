# The environment this candidate runs in

Everything below was PROBED in the environment your candidate will execute in, once at the start
of this run. A library not named here was not probed: treat it as absent.

## Python libraries

Always available: `numpy`, `scipy.integrate.solve_ivp` (method-of-lines with a stiff BDF/Radau
integrator), `scipy.sparse[.linalg]` (implicit / IMEX), `scipy.fft` (spectral),
`scipy.ndimage` / `signal` / `linalg`.

Verified importable in THIS environment: numpy, scipy.
Treat any library NOT in that list as absent — it will fail to import.

Solver families, when the matching library is in the verified list: hyperbolic / Euler /
scattering → `clawpack`/pyClaw; spectral or grid PDEs → `dedalus`, `pde` (py-pde);
incompressible → `jax_cfd`; stiff + autodiff → `jax` + `diffrax`. Prefer wrapping one of these
to hand-rolling an explicit step, which stalls at persistence on stiff or turbulent dynamics.
`torch` belongs in a small learned residual, never as a black box.

Fitting tools for `fit`, ranked for the calibrate-don't-discover rule: `scipy.optimize` /
`scipy.linalg.lstsq` (calibrate YOUR scheme's physical constants — prefer this); `pysindy`
(sparse PDE identification, to CHECK the terms your derivation predicts); `pysr` (a closed-form
term you cannot derive); `optuna` (numerical constants of a scheme you already wrote).
Use finite differences across the input frames to estimate ∂ₜ.

## Hardware

CPU. numpy/scipy-class work; no GPU steer applies to this run.

Data-plane interpreter: `<python>`.

Your candidate runs in an isolated child process with the dataset directories replaced by empty
mounts and no network. You cannot read the data files, and you cannot download anything.
