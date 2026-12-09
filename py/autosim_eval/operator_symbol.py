"""Per-mode operator read: what linear symbol the data's own dt-derivatives imply.

This is a trusted, stateless data-plane capability, on the same contract as `observation.py`: it
executes the framework-owned dataset access snippet, keeps only train samples, and returns bounded
JSON.  It never opens the KB and it never executes candidate code.

## What it measures

On a periodic grid a transport operator is diagonal in Fourier space, so for a state ``c`` whose
dynamics are ``dc/dt = L[c] + N(c)`` with ``L`` linear and ``N`` the declared nonlinearity, each
Fourier mode obeys

    d ĉ(k)/dt  =  M(k) ĉ(k)  +  N̂(k)

with ``M(k)`` a ``C x C`` complex matrix (a scalar when there is one channel).  Subtracting the
declared ``N̂`` and regressing what is left on ``ĉ`` over the time axis returns ``M(k)`` directly:

    M(k) = argmin_M  Σ_t | (d ĉ/dt − N̂)(k, t) − M ĉ(k, t) |²

The eigenvalues of ``M(k)`` are the growth/decay rates and frequencies the data implies at that
wavenumber.  Nothing here assumes an operator family: no Laplacian, no integer order, no isotropy.
The output is the measured symbol, its uncertainty, and — separately and labelled as one READING of
the curve rather than a claim about it — a power-law fit against ``|k|``.

## The two things it will not pretend

1. **The nonlinearity is load-bearing and is the caller's.**  With ``N`` declared as `none` the
   quantity measured is the EFFECTIVE symbol, and on a saturated attractor the nonlinearity balances
   the linear part by construction, so the effective symbol's real part is ~0 and carries no order
   information.  That is a measured negative result, not a limitation of the arithmetic, and it is
   returned in `caveats` whenever no nonlinearity is declared.
2. **Radial averaging is optional and OFF for the 2D map.**  A shell average over ``|k|`` is correct
   for an isotropic medium and destroys an angular signature exactly.  A medium whose transport is
   direction-dependent — whose symbol's level sets are not circles, or whose principal axes are not
   the grid axes — is invisible to any radially-averaged diagnostic at any resolution.  `reduction`
   selects; there is no default that silently discards the angular axis, and `map2d` retains it.

## Units

Wavenumbers are reported in **radians per cell** (grid spacing taken as 1), because the physical
spacing of the stored grid is not something the harness knows.  A power-law EXPONENT is invariant to
that choice — rescaling the grid moves the coefficient, not the slope — so the exponent is directly
comparable across datasets while the coefficient is not.
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

TOOL_NAME = "operator"
TOOL_VERSION = "observation-operator/1"
SCHEMA = "autosim.operator-symbol/v1"

MAX_SAMPLES = 8
MAX_FRAMES = 64
MAX_CHANNELS = 6
MAX_TERMS = 16
MAX_SHELLS = 48
#: The 2D map is returned block-averaged onto at most this many bins per axis, so an angular read
#: stays possible while the payload stays bounded JSON.
MAX_MAP_BINS = 32
MAX_POWER = 6

#: Central first-derivative stencils, highest order first. The estimator's ONLY approximation is
#: this difference, so the order actually used is reported rather than assumed.
_FD_STENCILS: list[tuple[int, np.ndarray]] = [
    (8, np.array([1 / 280, -4 / 105, 1 / 5, -4 / 5, 0.0, 4 / 5, -1 / 5, 4 / 105, -1 / 280])),
    (6, np.array([-1 / 60, 3 / 20, -3 / 4, 0.0, 3 / 4, -3 / 20, 1 / 60])),
    (4, np.array([1 / 12, -2 / 3, 0.0, 2 / 3, -1 / 12])),
    (2, np.array([-0.5, 0.0, 0.5])),
]


class SpecError(ValueError):
    """A malformed nonlinearity declaration. Reported to the caller, never raised at them."""


# ── the declared nonlinearity ───────────────────────────────────────────────────────────────────


def _coefficient(raw: Any, scalars: np.ndarray) -> complex:
    """A term coefficient: a number, an ``[re, im]`` pair, or a LINEAR FORM over ``[1, *scalars]``.

    The linear form is what makes a disclosed per-trajectory scalar usable without the caller having
    to know its value: ``{"re": [-1.0], "im": [0.0, -1.0]}`` is ``-(1 + i·scalars[0])``.
    """
    if isinstance(raw, (int, float)):
        return complex(float(raw), 0.0)
    if isinstance(raw, (list, tuple)):
        if len(raw) != 2 or not all(isinstance(v, (int, float)) for v in raw):
            raise SpecError("a list coefficient must be [re, im]")
        return complex(float(raw[0]), float(raw[1]))
    if isinstance(raw, dict):
        basis = np.concatenate(([1.0], np.asarray(scalars, dtype=np.float64).reshape(-1)))
        out = []
        for part in ("re", "im"):
            weights = raw.get(part, [])
            if not isinstance(weights, (list, tuple)):
                raise SpecError(f"coefficient.{part} must be a list of weights over [1, *scalars]")
            if len(weights) > basis.size:
                raise SpecError(
                    f"coefficient.{part} has {len(weights)} weights but only {basis.size} basis "
                    "entries ([1, *scalars]) are available")
            w = np.zeros(basis.size)
            w[:len(weights)] = [float(v) for v in weights]
            out.append(float(w @ basis))
        return complex(out[0], out[1])
    raise SpecError("coefficient must be a number, an [re, im] pair, or {re: [...], im: [...]}")


def _powers(raw: Any, names: list[str], label: str) -> list[tuple[int, int]]:
    if raw in (None, {}):
        return []
    if not isinstance(raw, dict):
        raise SpecError(f"{label} must be a map of channel -> integer exponent")
    out = []
    for key, value in raw.items():
        idx = _channel_index(key, names, label)
        if not isinstance(value, (int, float)) or int(value) != value or abs(value) > MAX_POWER:
            raise SpecError(f"{label}['{key}'] must be an integer exponent with |p| <= {MAX_POWER}")
        if value:
            out.append((idx, int(value)))
    return out


def _channel_index(key: Any, names: list[str], label: str) -> int:
    if isinstance(key, int) or (isinstance(key, str) and key.lstrip("-").isdigit()):
        idx = int(key)
        if not 0 <= idx < len(names):
            raise SpecError(f"{label}: channel index {idx} is outside 0..{len(names) - 1}")
        return idx
    if isinstance(key, str) and key in names:
        return names.index(key)
    raise SpecError(f"{label}: unknown channel '{key}' (channels are {names})")


def _monomial(state: np.ndarray, powers, abs_powers, conj_powers) -> np.ndarray:
    """`prod c_j^p * prod |c_j|^q * prod conj(c_j)^r`, broadcast over time and space."""
    out = np.ones(state.shape[:-1], dtype=np.complex128)
    for idx, p in powers:
        out = out * state[..., idx] ** p
    for idx, q in abs_powers:
        out = out * np.abs(state[..., idx]) ** q
    for idx, r in conj_powers:
        out = out * np.conj(state[..., idx]) ** r
    return out


def _nonlinearity(spec: dict[str, Any] | None, state: np.ndarray, scalars: np.ndarray,
                  names: list[str]) -> np.ndarray:
    """Evaluate the DECLARED nonlinear term N(c) on the state, in real space.

    Declarative on purpose. The observation plane is trusted and holds the dataset access code, so it
    does not execute caller-supplied expressions; a term list is expressive enough for polynomial
    kinetics (CGLE's cubic, autocatalysis, mass action) and — through the optional denominator — for
    saturating rational terms, without opening that door.
    """
    n = np.zeros_like(state)
    if not spec:
        return n
    terms = spec.get("terms") or []
    if not isinstance(terms, list):
        raise SpecError("nonlinearity.terms must be a list")
    if len(terms) > MAX_TERMS:
        raise SpecError(f"nonlinearity declares {len(terms)} terms (cap {MAX_TERMS})")
    for position, term in enumerate(terms):
        if not isinstance(term, dict):
            raise SpecError(f"nonlinearity.terms[{position}] must be an object")
        target = _channel_index(term.get("target", 0), names, f"terms[{position}].target")
        value = _coefficient(term.get("coefficient", 1.0), scalars) * _monomial(
            state,
            _powers(term.get("powers"), names, f"terms[{position}].powers"),
            _powers(term.get("absPowers"), names, f"terms[{position}].absPowers"),
            _powers(term.get("conjugatePowers"), names, f"terms[{position}].conjugatePowers"),
        )
        denominator = term.get("denominator")
        if denominator is not None:
            if not isinstance(denominator, dict):
                raise SpecError(f"terms[{position}].denominator must be an object")
            den = complex(float(denominator.get("constant", 0.0)), 0.0) + _monomial(
                state,
                _powers(denominator.get("powers"), names, f"terms[{position}].denominator.powers"),
                _powers(denominator.get("absPowers"), names, f"terms[{position}].denominator.absPowers"),
                _powers(denominator.get("conjugatePowers"), names,
                        f"terms[{position}].denominator.conjugatePowers"),
            )
            exponent = float(denominator.get("exponent", 1.0))
            if abs(exponent) > MAX_POWER:
                raise SpecError(f"terms[{position}].denominator.exponent exceeds {MAX_POWER}")
            with np.errstate(divide="ignore", invalid="ignore"):
                value = value / (den ** exponent)
            value = np.where(np.isfinite(value), value, 0.0)
        n[..., target] += value
    return n


# ── the estimator ───────────────────────────────────────────────────────────────────────────────


def _central_difference(arr: np.ndarray, dt: float, axis: int = 0
                        ) -> tuple[np.ndarray, slice, int]:
    """Central time difference along `axis`, at the highest order the window supports.

    The estimator's ONLY approximation, so the order actually used is returned and reported rather
    than assumed. One implementation for every path here, so the per-mode symbol and the
    dominant-balance regression can never end up differencing the same data two different ways.
    """
    frames = arr.shape[axis]
    moved = np.moveaxis(arr, axis, 0)
    for order, stencil in _FD_STENCILS:
        half = (stencil.size - 1) // 2
        if frames >= stencil.size:
            interior = frames - 2 * half
            acc = np.zeros((interior, *moved.shape[1:]), dtype=moved.dtype)
            for weight, offset in zip(stencil, range(-half, half + 1)):
                if weight:
                    acc += weight * moved[half + offset: half + offset + interior]
            return np.moveaxis(acc / dt, 0, axis), slice(half, frames - half), order
    raise SpecError("need at least 3 frames to estimate a time derivative")


def _time_derivative(hat: np.ndarray, dt: float) -> tuple[np.ndarray, slice, int]:
    """Central difference of `hat` along axis 0 (the per-mode path's time axis)."""
    return _central_difference(hat, dt, axis=0)


def _mode_symbol(state: np.ndarray, nonlinear: np.ndarray, dt: float, spatial_axes: tuple[int, ...],
                 ) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-mode `M(k)` by least squares over the time axis.

    Returns `(gram, cross, fd_order)`: the accumulated normal-equation blocks `X^H X` and `X^H R`
    per mode, so several samples pool into ONE least-squares problem rather than into an average of
    separately-conditioned ones.
    """
    hat = np.fft.fftn(state, axes=spatial_axes)
    nhat = np.fft.fftn(nonlinear, axes=spatial_axes)
    dhat, core, order = _time_derivative(hat, dt)
    x = hat[core]
    residual = dhat - nhat[core]
    # Flatten (time, *k, C) -> (K, T, C) so every mode is one small regression.
    channels = state.shape[-1]
    x = np.moveaxis(x, 0, -2).reshape(-1, x.shape[0], channels)
    residual = np.moveaxis(residual, 0, -2).reshape(-1, residual.shape[0], channels)
    gram = np.einsum("ktc,ktd->kcd", np.conj(x), x)
    cross = np.einsum("ktc,ktd->kcd", np.conj(x), residual)
    return gram, cross, order


def _solve_symbol(gram: np.ndarray, cross: np.ndarray) -> np.ndarray:
    """`M(k)` from the pooled normal equations, ridge-stabilized per mode."""
    channels = gram.shape[-1]
    scale = np.real(np.einsum("kcc->k", gram)) / channels
    ridge = np.maximum(scale, 1e-300) * 1e-12
    reg = gram + ridge[:, None, None] * np.eye(channels)[None, :, :]
    transposed = np.linalg.solve(reg, cross)          # solves (X^H X) Mᵀ = X^H R
    return np.swapaxes(transposed, -1, -2)


def _kgrid(shape: tuple[int, ...]) -> tuple[list[np.ndarray], np.ndarray]:
    axes = [2.0 * np.pi * np.fft.fftfreq(n, d=1.0) for n in shape]
    mesh = np.meshgrid(*axes, indexing="ij")
    return mesh, np.sqrt(sum(m ** 2 for m in mesh))


def _eigen(symbol: np.ndarray) -> np.ndarray:
    """Eigenvalues per mode, ordered by DECREASING real part (leading = fastest growing)."""
    if symbol.shape[-1] == 1:
        return symbol[..., 0]
    values = np.linalg.eigvals(symbol)
    order = np.argsort(-values.real, axis=-1)
    return np.take_along_axis(values, order, axis=-1)


#: `|lambda| * dt` above which the central difference no longer resolves the mode's own timescale:
#: the stored cadence is too coarse for it and the recovered symbol is biased low in magnitude. Not a
#: failure — a bound, reported per shell as `derivativeStress` so a reader can see where the
#: estimator stops being trustworthy instead of discovering it downstream.
_DERIVATIVE_STRESS_LIMIT = 0.5


def _shells(kmag: np.ndarray, symbol: np.ndarray, weight: np.ndarray, nbins: int, dt: float,
            ) -> list[dict[str, Any]]:
    """Amplitude-weighted shell average of `M(k)` over log-spaced `|k|` bins.

    The AVERAGE IS OF THE MATRIX, and eigenvalues are taken after: eigenvalue ordering is ambiguous
    mode by mode, so averaging eigenvalues across a shell mixes branches. The per-mode scatter
    reported beside it is of the leading eigenvalue, which is well defined pointwise.
    """
    finite = np.isfinite(symbol).all(axis=(-1, -2)) & (kmag.ravel() > 0) & (weight > 0)
    if not finite.any():
        return []
    k = kmag.ravel()[finite]
    m = symbol[finite]
    w = weight[finite]
    lo, hi = float(k.min()), float(k.max())
    edges = np.exp(np.linspace(math.log(lo * 0.999), math.log(hi * 1.001), nbins + 1))
    rows = []
    per_mode = _eigen(m)
    leading = per_mode[..., 0] if per_mode.ndim > 1 else per_mode
    for i in range(nbins):
        sel = (k >= edges[i]) & (k < edges[i + 1])
        if sel.sum() < 4 or w[sel].sum() <= 0:
            continue
        ws = w[sel]
        total = ws.sum()
        kk = math.sqrt(float((ws * k[sel] ** 2).sum() / total))
        mean = np.einsum("k,kcd->cd", ws, m[sel]) / total
        eig = _eigen(mean[None, ...])[0]
        eig = np.atleast_1d(eig)
        lead = leading[sel]
        sd_re = float(math.sqrt(max((ws * (lead.real - (ws * lead.real).sum() / total) ** 2).sum() / total, 0.0)))
        sd_im = float(math.sqrt(max((ws * (lead.imag - (ws * lead.imag).sum() / total) ** 2).sum() / total, 0.0)))
        rows.append({
            "k": kk,
            "modes": int(sel.sum()),
            "amplitude": float(math.sqrt(ws.mean())),
            "derivativeStress": float(np.abs(eig).max() * dt),
            "eigenvalues": [{"re": float(v.real), "im": float(v.imag)} for v in eig],
            "leadingStdDev": {"re": sd_re, "im": sd_im},
            "symbol": [[{"re": float(mean[a, b].real), "im": float(mean[a, b].imag)}
                        for b in range(mean.shape[1])] for a in range(mean.shape[0])],
        })
    return rows


def _block_average(values: np.ndarray, bins: int) -> np.ndarray:
    """Reduce a 2D array to at most `bins` per axis by block means (no interpolation)."""
    out = values
    for axis in (0, 1):
        n = out.shape[axis]
        if n <= bins:
            continue
        step = int(math.ceil(n / bins))
        pad = (-n) % step
        if pad:
            width = [(0, 0)] * out.ndim
            width[axis] = (0, pad)
            out = np.pad(out, width, mode="edge")
        shape = list(out.shape)
        shape[axis: axis + 1] = [out.shape[axis] // step, step]
        out = out.reshape(shape).mean(axis=axis + 1)
    return out


def _map_2d(mesh: list[np.ndarray], symbol: np.ndarray, shape: tuple[int, ...]) -> dict[str, Any]:
    """The (kx, ky) map of the leading eigenvalue, block-averaged and fftshifted.

    Never radially reduced. A transport whose level sets are not circles, or whose principal axes are
    rotated off the grid axes, exists only on this surface.
    """
    eig = _eigen(symbol)
    lead = (eig[..., 0] if eig.ndim > 1 else eig).reshape(shape)
    lead = np.fft.fftshift(lead)
    kx = np.fft.fftshift(mesh[0].reshape(shape), axes=(0, 1))[:, 0]
    ky = np.fft.fftshift(mesh[1].reshape(shape), axes=(0, 1))[0, :]
    return {
        "kx": [float(v) for v in _block_average(kx[:, None], MAX_MAP_BINS)[:, 0]],
        "ky": [float(v) for v in _block_average(ky[None, :], MAX_MAP_BINS)[0, :]],
        "leadingEigenvalueRe": [[float(v) for v in row]
                                for row in _block_average(lead.real, MAX_MAP_BINS)],
        "leadingEigenvalueIm": [[float(v) for v in row]
                                for row in _block_average(lead.imag, MAX_MAP_BINS)],
        "reduction": "none (kx, ky retained)",
    }


# ── dominant-balance regression: which operators explain the dt-derivatives ─────────────────────
#
# The per-mode path above needs the nonlinearity DECLARED. This path does not: for a reaction–
# diffusion system the reaction is POINTWISE and the transport is a linear operator, so once the
# candidate operators are applied to the data exactly (by FFT, on a periodic grid),
#
#     dc_i/dt  =  Σ_j θ_ij φ_j(c)  +  Σ_m β_im (Op_m c)_i
#
# is LINEAR in every unknown, and one ordinary least squares per channel returns the transport
# coefficients. `φ` is a generic pointwise polynomial basis, so the fit is DELIBERATELY MISSPECIFIED
# whenever the true reaction is not polynomial — which is the honest condition, and the reason the
# reading is reported at several basis richnesses instead of one.
#
# That last point is not a stylistic choice. Measured on a two-channel world whose answer is known:
# at polynomial degree 2 this estimator returns the WRONG SIGN of the decisive trace coefficient on
# 6 of 6 trajectories — a confident verdict of "classical-compatible" — and the ONLY warning is R²
# 0.78 against 0.96 at degree 3, where the sign is right on 6 of 6. A single-degree tool would have
# shipped that false negative with no way to see it. Reporting the sweep makes a sign that flips with
# basis richness visible in the output itself.
#
# Sign book-keeping, written out because a sign error inverts the verdict: `symbol(Δ) = −|k|²`, so
# the |k|² coefficient OF THE SYMBOL is MINUS the regression coefficient on `Δc`. The falsification
# theorems are about the symbol, not the operator.

MAX_BASIS_DEGREE = 5
MAX_BASIS_TERMS = 400
DEFAULT_DEGREES = (2, 3, 4)
#: Spatial thinning for the normal equations. The system is vastly overdetermined either way.
BALANCE_SUBSAMPLE = 4
MAP_SUBSAMPLE = 3


def _poly_basis(fields: np.ndarray, degree: int) -> np.ndarray:
    """Pointwise monomials in the channels up to `degree`, including the constant.

    `fields` is `(C, T, *spatial)`; returns `(terms, T, *spatial)`.
    """
    import itertools

    channels = fields.shape[0]
    terms = []
    for total in range(degree + 1):
        for exponents in itertools.product(range(total + 1), repeat=channels):
            if sum(exponents) != total:
                continue
            term = np.ones_like(fields[0])
            for c, e in enumerate(exponents):
                if e:
                    term = term * fields[c] ** e
            terms.append(term)
    if len(terms) > MAX_BASIS_TERMS:
        raise SpecError(
            f"a degree-{degree} basis on {channels} channels needs {len(terms)} terms "
            f"(cap {MAX_BASIS_TERMS}); ask for a lower degree")
    return np.stack(terms)


def _spectral_ops(fields: np.ndarray, powers: tuple[int, ...], spatial_axes: tuple[int, ...]
                  ) -> dict[int, np.ndarray]:
    """Apply `(-|k|²)^p` to each channel, exactly, on the periodic grid.

    `p = 1` is the Laplacian and `p = 2` the biharmonic, i.e. the `|k|²` and `|k|⁴` symbols. Applied
    spectrally rather than by a stencil so the regressor is the operator itself and not a particular
    discretization of it — the measured verdict survives either, but only one of them is exact.
    """
    shape = tuple(fields.shape[a] for a in spatial_axes)
    k2 = _kgrid(shape)[1] ** 2
    hat = np.fft.fftn(fields, axes=spatial_axes)
    out: dict[int, np.ndarray] = {}
    for p in powers:
        out[p] = np.real(np.fft.ifftn(hat * ((-k2) ** p), axes=spatial_axes))
    return out


def _balance_fit(fields: np.ndarray, dt: float, degree: int, powers: tuple[int, ...],
                 names: list[str], subsample: int = BALANCE_SUBSAMPLE) -> dict[str, Any]:
    """One OLS per channel. Returns the SYMBOL coefficients, their standard errors, and R².

    `fields` is `(C, T, *spatial)` real. Nothing here is told anything about the reaction.
    """
    spatial_axes = tuple(range(2, fields.ndim))
    dcdt, core, order = _central_difference(fields, dt, axis=1)
    interior = fields[:, core]
    basis = _poly_basis(interior, degree)
    ops = _spectral_ops(interior, powers, spatial_axes)
    thin = (slice(None),) + tuple(slice(None, None, subsample) for _ in spatial_axes)
    columns = [basis[j][thin].ravel() for j in range(basis.shape[0])]

    channels = []
    for c in range(fields.shape[0]):
        design = np.vstack(columns + [ops[p][c][thin].ravel() for p in powers]).T
        target = dcdt[c][thin].ravel()
        solution, *_ = np.linalg.lstsq(design, target, rcond=None)
        predicted = design @ solution
        residual = target - predicted
        spread = float(((target - target.mean()) ** 2).sum())
        r2 = float(1.0 - (residual @ residual) / spread) if spread > 0 else None
        dof = max(target.size - design.shape[1], 1)
        variance = float(residual @ residual) / dof
        try:
            errors = np.sqrt(np.abs(np.diag(variance * np.linalg.inv(design.T @ design))))
        except np.linalg.LinAlgError:
            errors = np.full(design.shape[1], np.nan)
        base = len(columns)
        entry: dict[str, Any] = {
            "channel": names[c] if c < len(names) else f"f{c}",
            "r2": r2,
            "basisTerms": len(columns),
        }
        for i, p in enumerate(powers):
            # symbol(Δ^p) = (-|k|²)^p, so the |k|^(2p) coefficient of the SYMBOL is (-1)^p times the
            # regression coefficient on Δ^p. For p=1 that is a sign flip; for p=2 it is not.
            sign = (-1.0) ** p
            entry[f"symbolK{2 * p}"] = float(sign * solution[base + i])
            entry[f"symbolK{2 * p}StdError"] = float(errors[base + i])
        channels.append(entry)

    trace_value = sum(ch["symbolK2"] for ch in channels)
    trace_error = float(np.sqrt(sum(
        (ch["symbolK2StdError"] ** 2) for ch in channels
        if np.isfinite(ch["symbolK2StdError"]))))
    return {
        "degree": degree,
        "derivativeOrder": order,
        "channels": channels,
        # The SIGN is the robust reading (measured: it survives spectral-vs-stencil Laplacians and a
        # single 22-frame window), so it is surfaced as a word beside the number rather than left for
        # a reader to infer from a value with an uncertainty attached.
        "traceSymbolK2": {
            "value": float(trace_value),
            "stdError": trace_error,
            "sign": _sign_word(trace_value, trace_error),
        },
        "minR2": min([ch["r2"] for ch in channels if ch["r2"] is not None], default=None),
    }


def _sign_word(value: float, error: float) -> str:
    """`positive` / `negative` / `indeterminate`, never a bare sign on a value inside its own error."""
    if not np.isfinite(value):
        return "indeterminate"
    if np.isfinite(error) and abs(value) <= error:
        return "indeterminate"
    return "positive" if value > 0 else "negative"


def _balance_symbol_maps(fields: np.ndarray, dt: float, degree: int, powers: tuple[int, ...],
                         subsample: int = MAP_SUBSAMPLE) -> list[np.ndarray] | None:
    """Per-channel 2D symbol map of the REACTION-SUBTRACTED residual.

    Two stages, in the order the reference estimator uses. Stage 1 fits the pointwise reaction with
    the isotropic transport as a nuisance regressor; stage 2 subtracts the fitted reaction and reads
    the per-mode symbol of what is left, nonparametrically — so the map carries whatever ANGULAR
    structure the transport has, which is the whole point and the thing a radial reduction destroys.
    """
    if fields.ndim != 4:            # (C, T, y, x)
        return None
    dcdt, core, _ = _central_difference(fields, dt, axis=1)
    interior = fields[:, core]
    basis = _poly_basis(interior, degree)
    ops = _spectral_ops(interior, powers, (2, 3))   # `interior` is (C, T, y, x)
    thin = (slice(None), slice(None, None, subsample), slice(None, None, subsample))
    columns = [basis[j][thin].ravel() for j in range(basis.shape[0])]

    maps = []
    for c in range(fields.shape[0]):
        design = np.vstack(columns + [ops[p][c][thin].ravel() for p in powers]).T
        solution, *_ = np.linalg.lstsq(design, dcdt[c][thin].ravel(), rcond=None)
        reaction = np.zeros_like(interior[c])
        for j, theta in enumerate(solution[:len(columns)]):
            if theta:
                reaction += theta * basis[j]
        residual_hat = np.fft.fft2(dcdt[c] - reaction, axes=(-2, -1))
        channel_hat = np.fft.fft2(interior[c], axes=(-2, -1))
        numerator = (residual_hat * np.conj(channel_hat)).sum(0)
        denominator = (np.abs(channel_hat) ** 2).sum(0)
        maps.append(np.real(numerator / np.maximum(denominator, 1e-300)))
    return maps


# ── the angular harmonics of the symbol, and what they falsify ──────────────────────────────────
#
# For ANY constant positive-definite tensor `D`, the symbol of `∇·(D∇)` is `−kᵀDk = −r²(θ̂ᵀDθ̂)`, and
# `θ̂ᵀDθ̂` contains EXACTLY harmonics 0 and 2 in θ. So 4th-harmonic content in the angular profile
# falsifies the whole anisotropic-Fickian class — however many free parameters it is given.
#
# This is reported as an |A2| / |A4| SPLIT rather than as one anisotropy number, and the split is the
# useful part: |A2| is the ASPECT content (what a tensor can produce) and |A4| the SHAPE content
# (what no tensor can). "Your anisotropy has no aspect component and a large shape component" tells a
# reader that no tensor model will help — where a bare "anisotropic" invites fitting an axis-aligned
# tensor, measuring a fraction of a percent, and correctly recording the right hypothesis class as a
# dead end.
#
# Deliberately NOT a perimeter or level-set functional. A perimeter functional biases upward under
# level-set jitter — measured on a world with a known answer, an isoperimetric reading over-read the
# true excess by ~3.5x and scattered 6-19% across channels, while the harmonic ratio separated the
# same world from its isotropic control 28x and was stable to two significant figures.

MAX_ANGULAR_SECTORS = 72
#: Minimum sectors kept. The highest harmonic reported is 6, which needs strictly more than 12
#: sectors to be resolved at all, so this floor is a Nyquist requirement rather than a preference.
MIN_ANGULAR_SECTORS = 16
#: Minimum modes per sector for its regression to mean anything.
MIN_SECTOR_MODES = 4
#: Analysis window as a fraction of the axis Nyquist. The upper bound stays well below Nyquist
#: because the highest modes are the ones the stored cadence resolves worst; the lower bound keeps
#: at least a couple of grid steps so a sector is not reading one mode.
ANGULAR_KMAX_NYQUIST = 0.32
ANGULAR_KMIN_NYQUIST = 0.05
REPORTED_HARMONICS = (2, 4, 6)


def _angular_window(shape: tuple[int, ...], kmag: np.ndarray) -> tuple[int, float, float]:
    """Sectors and the `|k|` window, sized from the GRID rather than assumed.

    A fixed 72-sector window is right for a 128-cell grid and reads one or two modes per sector on a
    40-cell one, where every harmonic is then noise. Sizing from the actual mode count keeps the
    statistic meaningful on whatever grid the dataset ships, and the chosen values are reported so a
    reader can see what was used.
    """
    step = 2.0 * np.pi / max(shape)
    nyquist = np.pi
    kmax = ANGULAR_KMAX_NYQUIST * nyquist
    kmin = max(2.0 * step, ANGULAR_KMIN_NYQUIST * nyquist)
    modes = int(((kmag >= kmin) & (kmag <= kmax)).sum())
    sectors = min(MAX_ANGULAR_SECTORS, max(MIN_ANGULAR_SECTORS, modes // (2 * MIN_SECTOR_MODES)))
    return sectors, float(kmin), float(kmax)


def _angular_profile(symbol_map: np.ndarray, kmag: np.ndarray, theta: np.ndarray,
                     sectors: int, kmin: float, kmax: float) -> np.ndarray | None:
    """`s(θ)`: the symbol regressed on `r²` within each angular sector.

    `|k|_w` is homogeneous of degree 1 for any norm, so a transport symbol is separable as
    `−g(θ)² r²`; regressing on `r²` inside a sector extracts `g(θ)²` with no level-set trace and no
    perimeter. Through the origin by construction — a transport symbol has no constant term.
    """
    profile = np.full(sectors, np.nan)
    finite = np.isfinite(symbol_map)
    for i in range(sectors):
        lo = -np.pi + 2.0 * np.pi * i / sectors
        hi = lo + 2.0 * np.pi / sectors
        sel = (theta >= lo) & (theta < hi) & (kmag >= kmin) & (kmag <= kmax) & finite
        if sel.sum() < MIN_SECTOR_MODES:
            continue
        r2 = kmag[sel] ** 2
        profile[i] = float((r2 * symbol_map[sel]).sum() / (r2 * r2).sum())
    good = np.isfinite(profile)
    if good.sum() < sectors * 0.8:
        return None
    return np.where(good, profile, float(np.mean(profile[good])))


def _harmonics(symbol_map: np.ndarray, shape: tuple[int, ...]) -> dict[str, Any] | None:
    mesh, kmag = _kgrid(shape)
    theta = np.arctan2(mesh[1], mesh[0])
    sectors, kmin, kmax = _angular_window(shape, kmag)
    profile = _angular_profile(symbol_map, kmag, theta, sectors, kmin, kmax)
    if profile is None:
        return None
    amplitudes = np.abs(np.fft.rfft(profile) / profile.size)
    a0 = float(amplitudes[0])
    if not (a0 > 0):
        return None
    out: dict[str, Any] = {"a0": a0, "sectors": sectors, "kRange": [kmin, kmax]}
    for m in REPORTED_HARMONICS:
        out[f"a{m}OverA0"] = float(amplitudes[m] / a0) if m < amplitudes.size else None
    return out


# ── the null control, through the identical pipeline ────────────────────────────────────────────


def _isotropic_surrogate(maps: list[np.ndarray], fields: np.ndarray, dt: float, bins: int = 64
                         ) -> np.ndarray:
    """A trajectory with the SAME measured radial symbol and NO angular structure.

    Built by radially averaging the measured symbol — which discards exactly the angular content
    under test — and propagating the observed first frame under it for the same number of frames at
    the same `dt`. Running the identical estimator on it gives the pipeline's OWN angular floor.

    What this control bounds, and what it does not: it bounds angular structure MANUFACTURED by the
    estimator (mode conditioning, sector binning, finite differencing, spectral leakage). It does NOT
    bound reaction-misspecification error, because the surrogate is linear by construction — that
    failure mode is what the basis-richness sweep is for. A reading is only meaningful against both.
    """
    shape = fields.shape[2:]
    _, kmag = _kgrid(shape)
    edges = np.linspace(0.0, float(kmag.max()) * (1 + 1e-9), bins + 1)
    index = np.clip(np.digitize(kmag, edges) - 1, 0, bins - 1)
    frames = fields.shape[1]
    times = np.arange(frames)[:, None, None] * dt
    out = np.empty_like(fields)
    for c, symbol_map in enumerate(maps):
        isotropic = np.zeros_like(symbol_map)
        for b in range(bins):
            sel = index == b
            values = symbol_map[sel]
            values = values[np.isfinite(values)]
            if values.size:
                isotropic[sel] = float(values.mean())
        # A growing mode would overflow over the window; clip the exponent rather than emit inf, and
        # keep the clip loose enough that ordinary decay and growth are untouched.
        exponent = np.clip(isotropic[None, ...] * times, -60.0, 20.0)
        hat0 = np.fft.fft2(fields[c, 0])
        out[c] = np.real(np.fft.ifft2(np.exp(exponent) * hat0[None, ...], axes=(-2, -1)))
    return out


# ── the power-law reading (the existing fitter, pointed at the wavenumber axis) ────────────


def power_law_fit(k: np.ndarray, y: np.ndarray) -> dict[str, Any] | None:
    """Fit `y = a + b·|k|^p` and report `p` with a standard error and an R².

    The same shape of statement the harness already makes on the TIME axis
    (`valErrorGrowthExponent` + its R²), on the wavenumber axis. `a` and `b` are linear at fixed `p`,
    so the fit is a 1-D scan over `p` with an exact linear solve inside — deterministic, no optimizer,
    and no starting guess to get wrong. The standard error comes from the curvature of the residual
    sum of squares in `p`.

    This is ONE READING of the curve, not a claim that the curve is a power law: `r2` is what says
    whether the reading holds, and a poor `r2` means the symbol is not power-law in `|k|`, which is
    itself a result.
    """
    k = np.asarray(k, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    good = np.isfinite(k) & np.isfinite(y) & (k > 0)
    k, y = k[good], y[good]
    if k.size < 4:
        return None

    def ssr(p: float) -> tuple[float, float, float]:
        basis = np.vstack([np.ones_like(k), k ** p]).T
        coef, *_ = np.linalg.lstsq(basis, y, rcond=None)
        residual = y - basis @ coef
        return float(residual @ residual), float(coef[0]), float(coef[1])

    grid = np.linspace(0.05, 6.0, 400)
    scores = [ssr(p)[0] for p in grid]
    best = int(np.argmin(scores))
    lo = grid[max(best - 1, 0)]
    hi = grid[min(best + 1, grid.size - 1)]
    # Golden-section refinement on the bracketed minimum.
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = ssr(c)[0], ssr(d)[0]
    for _ in range(60):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = ssr(c)[0]
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = ssr(d)[0]
        if b - a < 1e-9:
            break
    p = 0.5 * (a + b)
    best_ssr, intercept, scale = ssr(p)
    dof = max(k.size - 3, 1)
    # SSR(p) curvature -> standard error. sigma^2 = SSR/dof; var(p) = 2*sigma^2 / (d2 SSR/dp2).
    step = max(1e-4, abs(p) * 1e-3)
    curvature = (ssr(p + step)[0] - 2.0 * best_ssr + ssr(p - step)[0]) / (step * step)
    variance = (2.0 * (best_ssr / dof) / curvature) if curvature > 0 else float("nan")
    centered = y - y.mean()
    denom = float(centered @ centered)
    return {
        "exponent": float(p),
        "exponentStdError": float(math.sqrt(variance)) if variance == variance and variance >= 0 else None,
        "offset": intercept,
        "coefficient": scale,
        "r2": float(1.0 - best_ssr / denom) if denom > 0 else None,
        "points": int(k.size),
        "kRange": [float(k.min()), float(k.max())],
        "form": "y = offset + coefficient * |k|^exponent",
        "howToRead": (
            "the exponent is the power of |k| the measured symbol follows over the fitted range, in "
            "radians per cell; it is invariant to the grid spacing while the coefficient is not. r2 "
            "near 1 means the power-law reading holds — a poor r2 is a result, not a failed fit."
        ),
    }


# ── the request ─────────────────────────────────────────────────────────────────────────────────


def _failed(dataset_id: str, reason: str) -> dict[str, Any]:
    return {
        "protocol": "autosim.observation/v1",
        "status": "failed",
        "datasetId": dataset_id,
        "toolName": TOOL_NAME,
        "toolVersion": TOOL_VERSION,
        "scope": "train",
        "parameters": {},
        "measurements": {},
        "summary": reason,
        "applicability": {"status": "invalid", "reason": reason},
        "artifactRefs": [],
        "provenance": {"split": "train", "sampleCount": 0},
    }


def _load_train(access_code: str, max_samples: int) -> list[dict[str, Any]]:
    previous = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
    os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = "train"
    try:
        namespace: dict[str, Any] = {
            "__name__": "_observation_access",
            "_AUTOSIM_INTERNAL_OBSERVE_MAX_SAMPLES": max_samples,
        }
        exec(compile(access_code, "<_observation_access>", "exec"), namespace)  # noqa: S102 - trusted
        load = namespace.get("load_samples")
        if not callable(load):
            raise ValueError("the access code of the dataset defines no load_samples(); load its application with --app <dir>, or give a seed with --seed")
        loaded = load()
    finally:
        if previous is None:
            os.environ.pop("AUTOSIM_INTERNAL_EVAL_SPLITS", None)
        else:
            os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = previous
    if not isinstance(loaded, dict) or not isinstance(loaded.get("train"), (list, tuple)):
        raise ValueError("access code returned no train split")
    return list(loaded["train"])[:max_samples]


def _prepare_state(sequence: np.ndarray, field_names: list[str], complex_pair: Any
                   ) -> tuple[np.ndarray, list[str], list[str]]:
    """Cast a `[T, *spatial, F]` real sequence to the complex channel set the estimator regresses on."""
    names = list(field_names[:sequence.shape[-1]])
    names += [f"f{i}" for i in range(len(names), sequence.shape[-1])]
    if complex_pair is None:
        return sequence.astype(np.complex128), names, []
    if (not isinstance(complex_pair, (list, tuple)) or len(complex_pair) != 2):
        raise SpecError("complexPair must be [realChannel, imagChannel]")
    re_idx = _channel_index(complex_pair[0], names, "complexPair[0]")
    im_idx = _channel_index(complex_pair[1], names, "complexPair[1]")
    if re_idx == im_idx:
        raise SpecError("complexPair names the same channel twice")
    merged = sequence[..., re_idx] + 1j * sequence[..., im_idx]
    rest = [i for i in range(sequence.shape[-1]) if i not in (re_idx, im_idx)]
    stacked = np.concatenate(
        [merged[..., None], sequence[..., rest].astype(np.complex128)], axis=-1)
    out_names = ["A"] + [names[i] for i in rest]
    note = [f"channels {names[re_idx]!r} and {names[im_idx]!r} were combined into one complex "
            f"channel 'A' = {names[re_idx]} + i*{names[im_idx]}"]
    return stacked, out_names, note


POWERS = (1, 2)


def _balance_report(windows: list[np.ndarray], dt: float, degrees: tuple[int, ...],
                    names: list[str]) -> dict[str, Any]:
    """The dominant-balance reading at every requested basis richness, aggregated over windows."""
    by_degree = []
    for degree in degrees:
        fits = [_balance_fit(w, dt, degree, POWERS, names) for w in windows]
        traces = np.array([f["traceSymbolK2"]["value"] for f in fits])
        errors = np.array([f["traceSymbolK2"]["stdError"] for f in fits])
        positive = int((traces > 0).sum())
        channels = []
        for c in range(len(fits[0]["channels"])):
            values = np.array([f["channels"][c]["symbolK2"] for f in fits])
            r2s = [f["channels"][c]["r2"] for f in fits if f["channels"][c]["r2"] is not None]
            channels.append({
                "channel": fits[0]["channels"][c]["channel"],
                "symbolK2": float(values.mean()),
                "symbolK2Sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "symbolK4": float(np.mean([f["channels"][c]["symbolK4"] for f in fits])),
                "r2": float(np.mean(r2s)) if r2s else None,
            })
        mean_trace = float(traces.mean())
        spread = float(traces.std(ddof=1)) if traces.size > 1 else float(np.nanmean(errors))
        by_degree.append({
            "degree": degree,
            "basisTerms": fits[0]["channels"][0]["basisTerms"],
            "derivativeOrder": fits[0]["derivativeOrder"],
            "channels": channels,
            "traceSymbolK2": {
                "mean": mean_trace,
                "sd": spread,
                "range": [float(traces.min()), float(traces.max())],
                "positiveWindows": positive,
                "windows": int(traces.size),
                "sign": _sign_word(mean_trace, spread if spread > 0 else float(np.nanmean(errors))),
            },
            "minR2": min([ch["r2"] for ch in channels if ch["r2"] is not None], default=None),
        })
    signs = {d["traceSymbolK2"]["sign"] for d in by_degree}
    best = max(by_degree, key=lambda d: (d["minR2"] if d["minR2"] is not None else -1.0))
    return {
        "powers": list(POWERS),
        "byDegree": by_degree,
        "richestFitByR2": best["degree"],
        # THE guard the sweep exists for. A verdict that changes with basis richness is a verdict
        # about the basis, not about the medium, and it must be visible without cross-reading rows.
        "signStableAcrossBasis": len({s for s in signs if s != "indeterminate"}) <= 1,
        "howToRead": (
            "each row is one ordinary least squares per channel of dc/dt on [pointwise polynomial "
            "reaction basis, Laplacian, biharmonic], told nothing about the true reaction. symbolK2 "
            "is the |k|^2 coefficient OF THE SYMBOL (minus the regression coefficient on the "
            "Laplacian, since symbol(Lap) = -|k|^2). Compare rows BEFORE trusting any of them: a "
            "polynomial basis is a deliberate misspecification of a non-polynomial reaction, and a "
            "coefficient whose SIGN changes with basis richness is a statement about the basis. When "
            "they disagree, the row with the higher r2 is the one to read, and "
            "`signStableAcrossBasis` false means no row should be quoted alone."
        ),
    }


def _angular_report(windows: list[np.ndarray], dt: float, degrees: tuple[int, ...],
                    names: list[str], want_control: bool) -> dict[str, Any] | None:
    """The |A2| / |A4| harmonic split of the angular symbol, with its null control beside it."""
    if windows[0].ndim != 4:
        return None
    degree = max(degrees)
    per_channel: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []
    shape = windows[0].shape[2:]
    for window in windows:
        maps = _balance_symbol_maps(window, dt, degree, POWERS)
        if maps is None:
            return None
        for c, symbol_map in enumerate(maps):
            harmonic = _harmonics(symbol_map, shape)
            if harmonic is None:
                continue
            harmonic["channel"] = names[c] if c < len(names) else f"f{c}"
            per_channel.append(harmonic)
        if not want_control:
            continue
        surrogate = _isotropic_surrogate(maps, window, dt)
        control_maps = _balance_symbol_maps(surrogate, dt, degree, POWERS)
        if control_maps is None:
            continue
        for c, symbol_map in enumerate(control_maps):
            harmonic = _harmonics(symbol_map, shape)
            if harmonic is None:
                continue
            harmonic["channel"] = names[c] if c < len(names) else f"f{c}"
            control_rows.append(harmonic)
    if not per_channel:
        return None

    def mean_of(rows: list[dict[str, Any]], key: str) -> float | None:
        values = [r[key] for r in rows if isinstance(r.get(key), float)]
        return float(np.mean(values)) if values else None

    data_a4 = mean_of(per_channel, "a4OverA0")
    control_a4 = mean_of(control_rows, "a4OverA0") if control_rows else None
    report: dict[str, Any] = {
        "basisDegree": degree,
        "channels": per_channel,
        "meanA2OverA0": mean_of(per_channel, "a2OverA0"),
        "meanA4OverA0": data_a4,
        "control": {
            "kind": "isotropic surrogate: the measured symbol radially averaged, the observed first "
                    "frame propagated under it, then the IDENTICAL estimator re-run",
            "channels": control_rows,
            "meanA2OverA0": mean_of(control_rows, "a2OverA0"),
            "meanA4OverA0": control_a4,
            "bounds": "estimator-manufactured angular structure only (binning, conditioning, "
                      "differencing, leakage). It does NOT bound reaction misspecification — that is "
                      "what the basis-richness sweep is for.",
        } if control_rows else None,
        "a4SeparationOverControl": (
            float(data_a4 / control_a4) if data_a4 and control_a4 and control_a4 > 0 else None),
        "howToRead": (
            "for ANY constant positive-definite diffusion tensor the symbol is -r^2 (theta^T D "
            "theta), whose angular dependence contains EXACTLY harmonics 0 and 2. So |A2|/|A0| is "
            "ASPECT content, which a tensor can produce, and |A4|/|A0| is SHAPE content, which no "
            "tensor can — 4th-harmonic content above the control falsifies the whole "
            "anisotropic-Fickian class however many parameters it is given. Read the SPLIT: a large "
            "|A4| with |A2| at the control floor means the medium is directionally structured and NO "
            "tensor model will help, which is not what a bare 'anisotropic' would lead you to try. "
            "Both numbers are meaningless without the control row beside them."
        ),
    }
    return report


def _degrees(basis: dict[str, Any] | None) -> tuple[int, ...]:
    """Validate the requested basis richnesses. Absent = the tool does not run the sweep at all."""
    if not basis:
        return ()
    raw = basis.get("degrees", DEFAULT_DEGREES)
    if raw in (True, "default"):
        raw = DEFAULT_DEGREES
    if not isinstance(raw, (list, tuple)) or not raw:
        raise SpecError("reactionBasis.degrees must be a non-empty list of integers")
    out = []
    for value in raw:
        if not isinstance(value, (int, float)) or int(value) != value or not 0 <= value <= MAX_BASIS_DEGREE:
            raise SpecError(f"reactionBasis.degrees entries must be integers in 0..{MAX_BASIS_DEGREE}")
        out.append(int(value))
    return tuple(sorted(set(out)))


def observe_operator(request: dict[str, Any]) -> dict[str, Any]:
    """Execute a bounded operator-symbol request and return ``autosim.observation/v1`` JSON."""
    dataset_id = str(request.get("datasetId") or "")
    access_code = request.get("accessCode")
    if not isinstance(access_code, str) or not access_code.strip():
        return _failed(dataset_id, "dataset has no access code")

    max_samples = min(max(int(request.get("maxSamples", 2)), 1), MAX_SAMPLES)
    max_frames = min(max(int(request.get("maxFrames", 32)), 3), MAX_FRAMES)
    reduction = str(request.get("reduction", "radial"))
    if reduction not in ("radial", "map2d", "both"):
        return _failed(dataset_id, "reduction must be 'radial', 'map2d' or 'both'")
    spec = request.get("nonlinearity")
    if spec is not None and not isinstance(spec, dict):
        return _failed(dataset_id, "nonlinearity must be an object with a `terms` list")
    basis = request.get("reactionBasis")
    if basis is not None and not isinstance(basis, dict):
        return _failed(dataset_id, "reactionBasis must be an object with a `degrees` list")
    try:
        degrees = _degrees(basis)
    except SpecError as exc:
        return _failed(dataset_id, str(exc))
    want_control = bool((basis or {}).get("nullControl", True))

    try:
        samples = _load_train(access_code, max_samples)
    except Exception as exc:  # noqa: BLE001 - errors become bounded protocol states
        return _failed(dataset_id, f"dataset access failed ({type(exc).__name__})")
    if not samples:
        return _failed(dataset_id, "train split is empty")

    field_names = [str(v) for v in request.get("fieldNames", [])]
    caveats: list[str] = []
    gram = cross = None
    weight = None
    shape: tuple[int, ...] | None = None
    channel_names: list[str] = []
    fd_orders: set[int] = set()
    used = 0
    dts: set[float] = set()
    # The dominant-balance path regresses the RAW REAL channels, per window, so its readings can be
    # aggregated across windows the way the reference estimator reports them ("positive on N/M") —
    # which is what makes a sign verdict a count rather than one number.
    real_windows: list[np.ndarray] = []
    real_names: list[str] = []

    for sample in samples:
        try:
            sequence = np.concatenate(
                (np.asarray(sample["data_in"], dtype=np.float64),
                 np.asarray(sample["data_out"], dtype=np.float64)), axis=0)
        except Exception:  # noqa: BLE001 - a malformed record must not abort the tool
            caveats.append("one train record had no usable data_in/data_out pair and was skipped")
            continue
        if sequence.ndim < 3:
            return _failed(dataset_id, "operator read needs at least one spatial axis")
        sequence = sequence[:max_frames]
        if sequence.shape[-1] > MAX_CHANNELS:
            return _failed(dataset_id, f"operator read is capped at {MAX_CHANNELS} channels")
        if not np.all(np.isfinite(sequence)):
            caveats.append("one train record held non-finite values and was skipped")
            continue
        try:
            dt = float(sample.get("dt"))
        except (TypeError, ValueError):
            caveats.append("one train record had no usable dt and was skipped")
            continue
        if not (dt > 0):
            caveats.append("one train record had a non-positive dt and was skipped")
            continue
        try:
            state, names, note = _prepare_state(
                sequence, field_names, (spec or {}).get("complexPair"))
            scalars = np.asarray(sample.get("scalars", []), dtype=np.float64).reshape(-1)
            nonlinear = _nonlinearity(spec, state, scalars, names)
        except SpecError as exc:
            return _failed(dataset_id, f"nonlinearity declaration rejected: {exc}")
        if shape is None:
            shape = state.shape[1:-1]
            channel_names = names
            caveats.extend(note)
            dts.add(round(dt, 12))
        elif state.shape[1:-1] != shape or round(dt, 12) not in dts:
            caveats.append("a train record with a different grid or dt was skipped: pooling "
                           "least-squares blocks across either would mix two different problems")
            continue
        spatial_axes = tuple(range(1, 1 + len(shape)))
        try:
            g, c, order = _mode_symbol(state, nonlinear, dt, spatial_axes)
        except SpecError as exc:
            return _failed(dataset_id, str(exc))
        fd_orders.add(order)
        gram = g if gram is None else gram + g
        cross = c if cross is None else cross + c
        power = np.real(np.einsum("kcc->k", g))
        weight = power if weight is None else weight + power
        used += 1
        if degrees:
            real_windows.append(np.moveaxis(sequence, -1, 0))
            if not real_names:
                real_names = [str(v) for v in field_names[:sequence.shape[-1]]]
                real_names += [f"f{i}" for i in range(len(real_names), sequence.shape[-1])]

    if gram is None or shape is None:
        return _failed(dataset_id, "no train record supplied a usable window")

    symbol = _solve_symbol(gram, cross)
    mesh, kmag = _kgrid(shape)
    measurements: dict[str, Any] = {
        "schema": SCHEMA,
        "channels": channel_names,
        "kUnits": "radians per cell (grid spacing taken as 1)",
        "derivative": {"scheme": "central difference", "order": max(fd_orders) if fd_orders else 0},
        "nonlinearity": {
            "declared": bool(spec and spec.get("terms")),
            "termCount": len(((spec or {}).get("terms")) or []),
            "complexPair": (spec or {}).get("complexPair"),
        },
        "reduction": reduction,
    }
    dt_used = next(iter(dts)) if dts else 1.0
    if reduction in ("radial", "both"):
        measurements["radial"] = _shells(kmag, symbol, weight, MAX_SHELLS, dt_used)
    if reduction in ("map2d", "both"):
        if len(shape) == 2:
            measurements["map2d"] = _map_2d(mesh, symbol, shape)
        else:
            caveats.append(f"map2d needs exactly 2 spatial axes; this dataset has {len(shape)}")

    if degrees and real_windows:
        try:
            measurements["dominantBalance"] = _balance_report(
                real_windows, dt_used, degrees, real_names)
            angular = _angular_report(real_windows, dt_used, degrees, real_names, want_control)
            if angular is not None:
                measurements["angularHarmonics"] = angular
        except SpecError as exc:
            caveats.append(f"dominant-balance regression skipped: {exc}")
        except np.linalg.LinAlgError:
            caveats.append("dominant-balance regression skipped: the normal equations were singular")

    rows = measurements.get("radial") or []
    power_law = None
    if rows:
        ks = np.array([r["k"] for r in rows])
        lead_re = np.array([r["eigenvalues"][0]["re"] for r in rows])
        lead_im = np.array([r["eigenvalues"][0]["im"] for r in rows])
        power_law = {
            "leadingEigenvalueReal": power_law_fit(ks, lead_re),
            "leadingEigenvalueImag": power_law_fit(ks, lead_im),
        }
        measurements["powerLaw"] = power_law

    balance = measurements.get("dominantBalance")
    if balance and not balance["signStableAcrossBasis"]:
        verdicts = ", ".join(
            f"degree {row['degree']}: {row['traceSymbolK2']['sign']}" for row in balance["byDegree"])
        caveats.append(
            "the sign of the trace |k|^2 symbol coefficient CHANGES with the reaction basis "
            f"({verdicts}). That is a statement about the basis, not about the medium: a polynomial "
            "basis is a deliberate misspecification of a non-polynomial reaction, and too poor a "
            "basis is measured to return a confident WRONG sign on every trajectory with only a "
            "worse r2 as the warning. Do not quote any single row; read the highest-r2 one.")
    if not (spec and spec.get("terms")) and not degrees:
        caveats.append(
            "NO nonlinearity was declared, so what is measured is the EFFECTIVE symbol, not the "
            "linear one. On a saturated state the nonlinearity balances the linear part by "
            "construction, so the effective symbol's real part collapses toward zero and carries no "
            "order information. Declare the nonlinearity your candidate assumes to read the linear "
            "operator.")
    stressed = [r["k"] for r in rows if r["derivativeStress"] > _DERIVATIVE_STRESS_LIMIT]
    if stressed:
        caveats.append(
            f"{len(stressed)} of {len(rows)} shells have |lambda|*dt above "
            f"{_DERIVATIVE_STRESS_LIMIT} (from |k| >= {min(stressed):.3g} rad/cell): the stored "
            "cadence does not resolve those modes' own timescale, so the central difference biases "
            "their symbol LOW in magnitude. Read them as indicative and fit over the shells below.")
    if reduction in ("radial", "both"):
        caveats.append(
            "radial reduction averages over the direction of k. That is correct for an isotropic "
            "medium and destroys an angular signature exactly — a direction-dependent transport, or "
            "one whose principal axes are not the grid axes, cannot appear in this table at any "
            "resolution. Use reduction=map2d (or both) to keep the (kx, ky) plane.")
    measurements["caveats"] = caveats

    summary = _summarize(measurements, used)
    return {
        "protocol": "autosim.observation/v1",
        "status": "complete",
        "datasetId": dataset_id,
        "toolName": TOOL_NAME,
        "toolVersion": TOOL_VERSION,
        "scope": "train",
        "parameters": {"maxSamples": max_samples, "maxFrames": max_frames, "reduction": reduction,
                       "reactionBasisDegrees": list(degrees), "nullControl": want_control},
        "measurements": measurements,
        "summary": summary,
        "applicability": {
            "status": "conditional",
            "reason": ("the symbol is what the declared nonlinearity implies; it imposes no operator "
                       "family, and its validity is the declaration's validity"),
        },
        "artifactRefs": [],
        "provenance": {
            "datasetId": dataset_id, "split": "train", "sampleCount": used,
            "sampleIdsExposed": False, "gridShape": list(shape),
            "channels": channel_names,
            "estimator": "per-mode least squares of (dc/dt - N) on c over the time axis",
        },
    }


def _summarize(measurements: dict[str, Any], used: int) -> str:
    rows = measurements.get("radial") or []
    parts = [f"per-mode operator read over {used} train window(s), "
             f"{len(measurements['channels'])} channel(s)"]
    if rows:
        lo, hi = rows[0]["k"], rows[-1]["k"]
        parts.append(f"{len(rows)} |k| shells from {lo:.3g} to {hi:.3g} rad/cell")
        fit = (measurements.get("powerLaw") or {}).get("leadingEigenvalueReal")
        if fit:
            se = fit["exponentStdError"]
            se_text = f" +/- {se:.4f}" if se is not None else ""
            parts.append(
                f"Re(leading eigenvalue) reads as {fit['offset']:.4g} + "
                f"{fit['coefficient']:.4g}*|k|^{fit['exponent']:.4f}{se_text} (r2 {fit['r2']:.5f})")
    if measurements.get("map2d"):
        parts.append("(kx, ky) map retained without radial averaging")
    balance = measurements.get("dominantBalance")
    if balance:
        rows = balance["byDegree"]
        best = next(r for r in rows if r["degree"] == balance["richestFitByR2"])
        trace = best["traceSymbolK2"]
        parts.append(
            f"dominant balance at reaction degrees {[r['degree'] for r in rows]}: trace |k|^2 symbol "
            f"coefficient {trace['mean']:+.4g} (sd {trace['sd']:.3g}, {trace['sign']}, positive on "
            f"{trace['positiveWindows']}/{trace['windows']} windows) at the best-fitting degree "
            f"{best['degree']} (r2 {best['minR2']:.4f})" if best["minR2"] is not None else
            f"dominant balance at reaction degrees {[r['degree'] for r in rows]}")
        if not balance["signStableAcrossBasis"]:
            parts.append("SIGN NOT STABLE across the reaction basis — see caveats")
    angular = measurements.get("angularHarmonics")
    if angular and angular.get("meanA4OverA0") is not None:
        control = (angular.get("control") or {}).get("meanA4OverA0")
        control_text = f" against a control of {control:.5f}" if control is not None else ""
        parts.append(
            f"angular harmonics |A2|/|A0| {angular['meanA2OverA0']:.5f} (aspect) vs |A4|/|A0| "
            f"{angular['meanA4OverA0']:.5f} (shape){control_text}")
    if not measurements["nonlinearity"]["declared"] and not balance:
        parts.append("NO nonlinearity declared: this is the EFFECTIVE symbol, see caveats")
    return "; ".join(parts)
