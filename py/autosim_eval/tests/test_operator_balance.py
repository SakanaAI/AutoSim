"""The dominant-balance path: the reading, its fit quality, its basis sweep, and its null control.

Every field here is generated in this file from public-form reaction-diffusion equations with
parameters chosen for this test. Nothing about any dataset under study is reproduced.

Three properties are pinned, and each corresponds to a MEASURED failure of a bare operator reading:

1. **The reading is right when the basis is rich enough, and the sweep makes a wrong one visible.**
   A pointwise polynomial basis is a deliberate misspecification of a non-polynomial (rational)
   reaction. Measured on a world with a known answer, degree 2 returned the WRONG SIGN of the
   decisive coefficient on 6 of 6 trajectories — a confident "classical-compatible" verdict — with
   only r2 0.78 vs 0.96 as the warning. So the tool reports the sweep, flags a sign that is not
   stable across it, and names the best-fitting row.
2. **The angular structure is reported as an |A2| / |A4| SPLIT, not as one anisotropy number.** For
   any constant positive-definite tensor the symbol's angular dependence contains exactly harmonics
   0 and 2, so |A4| content falsifies the whole tensor class — and the split is what tells a reader
   that no tensor model will help, rather than inviting them to fit one and record a dead end.
3. **A null control runs through the IDENTICAL pipeline.** An isotropic medium must read at the
   pipeline's own floor; a bare |A4| with nothing beside it is not a measurement.
"""

from __future__ import annotations

import numpy as np
import pytest

from autosim_eval.operator_symbol import observe_operator

N = 40
DT = 0.05
SUB = 25


def _kgrid(n=N, angle=None, aspect=None):
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=1.0)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    return kx, ky


def _request(fields, **extra):
    """`fields` is (C, T, y, x). Wrapped as a train-only access code the tool executes."""
    seq = np.moveaxis(np.asarray(fields, dtype=np.float64), 0, -1)   # (T, y, x, C)
    payload = repr(seq.tolist())
    access = (
        "import numpy as np\n"
        f"_SEQ = np.array({payload}, dtype=np.float64)\n"
        "def load_samples():\n"
        f"    return {{'train': [{{'data_in': _SEQ[:1], 'data_out': _SEQ[1:], "
        f"'scalars': np.array([1.0]), 'dt': {DT}}}]}}\n"
    )
    return {"datasetId": "synthetic", "accessCode": access, "maxFrames": 64, **extra}


def _integrate(step, state, frames, substeps=SUB):
    """Explicit RK4 in time with substepping, storing at the coarse cadence."""
    h = DT / substeps
    out = [state.copy()]
    for _ in range(frames - 1):
        for _ in range(substeps):
            k1 = step(state)
            k2 = step(state + 0.5 * h * k1)
            k3 = step(state + 0.5 * h * k2)
            k4 = step(state + h * k3)
            state = state + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(state.copy())
    return np.stack(out, axis=1)          # (C, T, y, x)


def _laplacian(field, power=1):
    kx, ky = _kgrid(field.shape[-1])
    k2 = kx ** 2 + ky ** 2
    return np.real(np.fft.ifft2(np.fft.fft2(field) * ((-k2) ** power)))


# ── a world whose reaction is RATIONAL, so a polynomial basis is genuinely misspecified ─────────

A_U, A_V, KAPPA = 0.9, -0.55, 0.06
"""`a_u` POSITIVE is uphill transport in channel u; `symbol_k2 = -a_u` is then negative for u and
positive for v, and the TRACE symbol coefficient `-(a_u + a_v)` is `-0.35` — the sign that a reading
has to get right. `kappa` is the fourth-order regularizer that keeps the uphill channel bounded."""


def _rational_world(frames, seed):
    rng = np.random.default_rng(seed)
    u = 1.0 + 0.05 * rng.standard_normal((N, N))
    v = 0.6 + 0.05 * rng.standard_normal((N, N))
    state = np.stack([u, v])

    def step(s):
        a, b = s[0], s[1]
        # A saturating (rational) kinetics — Michaelis-Menten shaped, so no finite polynomial basis
        # represents it exactly.
        react_u = 0.6 * a * b / (0.4 + a * a) - 0.3 * a
        react_v = 0.5 - 0.4 * b - 0.7 * a * b / (0.4 + a * a)
        du = A_U * _laplacian(a) - KAPPA * _laplacian(a, 2) + react_u
        dv = A_V * _laplacian(b) + react_v
        return np.stack([du, dv])

    return _integrate(step, state, frames)


def test_basis_sweep_reports_every_richness_and_names_the_best_fitting_row():
    fields = _rational_world(frames=20, seed=3)
    response = observe_operator(_request(
        fields, fieldNames=["u", "v"], reactionBasis={"degrees": [1, 2, 3]}))
    assert response["status"] == "complete", response["summary"]

    balance = response["measurements"]["dominantBalance"]
    assert [row["degree"] for row in balance["byDegree"]] == [1, 2, 3]
    # Every row carries its own fit quality, per channel and aggregated — the guard that a bare
    # coefficient does not have.
    for row in balance["byDegree"]:
        assert row["minR2"] is not None
        assert len(row["channels"]) == 2
        for channel in row["channels"]:
            assert channel["r2"] is not None
            assert np.isfinite(channel["symbolK2"])
    # A richer basis fits a misspecified reaction better, and the tool names which row to read.
    r2s = [row["minR2"] for row in balance["byDegree"]]
    assert r2s[-1] > r2s[0]
    assert balance["richestFitByR2"] == max(
        balance["byDegree"], key=lambda r: r["minR2"])["degree"]
    assert "r2" in balance["howToRead"] and "sign" in balance["howToRead"].lower()


def test_the_trace_sign_verdict_is_a_count_over_windows_not_one_number():
    fields = _rational_world(frames=20, seed=3)
    response = observe_operator(_request(
        fields, fieldNames=["u", "v"], reactionBasis={"degrees": [3]}))
    trace = response["measurements"]["dominantBalance"]["byDegree"][0]["traceSymbolK2"]
    assert set(trace) >= {"mean", "sd", "range", "positiveWindows", "windows", "sign"}
    assert trace["windows"] >= 1
    assert 0 <= trace["positiveWindows"] <= trace["windows"]
    assert trace["sign"] in {"positive", "negative", "indeterminate"}


def test_the_symbol_coefficient_recovers_a_known_transport_when_the_reaction_is_polynomial():
    """With a POLYNOMIAL reaction the basis is not misspecified, so the reading must be right — this
    is the polarity check: an estimator that cannot fire on a known positive is not a check."""
    rng = np.random.default_rng(5)
    state = np.stack([0.3 * rng.standard_normal((N, N)), 0.3 * rng.standard_normal((N, N))])

    def step(s):
        a, b = s[0], s[1]
        return np.stack([
            0.8 * _laplacian(a) + (0.2 * a - 0.5 * b - 0.3 * a ** 3),
            -0.45 * _laplacian(b) - 0.06 * _laplacian(b, 2) + (0.4 * a - 0.25 * b),
        ])

    fields = _integrate(step, state, frames=18)
    response = observe_operator(_request(
        fields, fieldNames=["a", "b"], reactionBasis={"degrees": [3], "nullControl": False}))
    row = response["measurements"]["dominantBalance"]["byDegree"][0]
    assert row["minR2"] > 0.99, row

    got = {ch["channel"]: ch["symbolK2"] for ch in row["channels"]}
    # symbol(Lap) = -|k|^2, so the |k|^2 symbol coefficient is MINUS the operator coefficient.
    assert got["a"] == pytest.approx(-0.8, abs=0.02), got
    assert got["b"] == pytest.approx(+0.45, abs=0.02), got
    # Trace: -(0.8 - 0.45) = -0.35, and the SIGN is the reading the class theorems turn on.
    trace = row["traceSymbolK2"]
    assert trace["mean"] == pytest.approx(-0.35, abs=0.04), trace
    assert trace["sign"] == "negative"


def test_a_sign_that_flips_with_basis_richness_is_flagged_in_the_output_itself():
    """The measured trap, reproduced: with a rational reaction and a positive uphill coefficient, a
    poor basis can return the wrong sign confidently. Whatever this particular field does, the tool
    must not let a basis-dependent sign pass as a verdict."""
    fields = _rational_world(frames=20, seed=3)
    response = observe_operator(_request(
        fields, fieldNames=["u", "v"], reactionBasis={"degrees": [1, 2, 3]}))
    balance = response["measurements"]["dominantBalance"]
    signs = {row["traceSymbolK2"]["sign"] for row in balance["byDegree"]}
    decided = {s for s in signs if s != "indeterminate"}

    assert balance["signStableAcrossBasis"] == (len(decided) <= 1)
    caveats = " ".join(response["measurements"]["caveats"])
    if not balance["signStableAcrossBasis"]:
        assert "CHANGES with the reaction basis" in caveats
        assert "Do not quote any single row" in caveats
        assert "SIGN NOT STABLE" in response["summary"]
    else:
        assert "CHANGES with the reaction basis" not in caveats


# ── the angular split, and its null control ─────────────────────────────────────────────────────


def _anisotropic_world(frames, seed, quartic, angle_deg=27.0):
    """Transport whose symbol is `-(r^2 * g(theta))` with a controllable 4th-harmonic component.

    `quartic = 0` is a pure constant tensor rotated off the grid axes — harmonics 0 and 2 only, which
    is what the whole anisotropic-Fickian class can produce. `quartic > 0` adds shape content no
    tensor can produce.
    """
    kx, ky = _kgrid()
    theta = np.arctan2(ky, kx)
    r2 = kx ** 2 + ky ** 2
    phi = np.deg2rad(angle_deg)
    tensor = 0.5 + 0.18 * np.cos(2 * (theta - phi))            # harmonics 0 and 2 only
    shape = quartic * np.cos(4 * (theta - phi))
    symbol = -(tensor + shape) * r2

    rng = np.random.default_rng(seed)
    field = 0.4 * rng.standard_normal((N, N))

    def step(s):
        a = s[0]
        return np.stack([np.real(np.fft.ifft2(np.fft.fft2(a) * symbol)) + (0.3 * a - 0.2 * a ** 3)])

    return _integrate(step, np.stack([field]), frames)


def test_harmonic_split_separates_shape_content_from_aspect_content():
    tensor_only = _anisotropic_world(frames=16, seed=2, quartic=0.0)
    with_shape = _anisotropic_world(frames=16, seed=2, quartic=0.16)

    def harmonics(fields):
        response = observe_operator(_request(
            fields, fieldNames=["u"], reactionBasis={"degrees": [3]}))
        assert response["status"] == "complete", response["summary"]
        return response["measurements"]["angularHarmonics"]

    plain = harmonics(tensor_only)
    shaped = harmonics(with_shape)

    # Both are strongly anisotropic and BOTH show aspect content — which is exactly why a single
    # "anisotropy" number cannot tell them apart.
    assert plain["meanA2OverA0"] > 0.05
    assert shaped["meanA2OverA0"] > 0.05
    # Only the second has SHAPE content, and that is the reading that falsifies the tensor class.
    assert plain["meanA4OverA0"] < 0.02, plain
    assert shaped["meanA4OverA0"] > 5 * plain["meanA4OverA0"], (plain, shaped)
    assert "NO tensor model will help" in shaped["howToRead"]
    assert "EXACTLY harmonics 0 and 2" in shaped["howToRead"]


def test_the_null_control_runs_through_the_identical_pipeline_and_reads_at_its_floor():
    fields = _anisotropic_world(frames=16, seed=2, quartic=0.16)
    response = observe_operator(_request(
        fields, fieldNames=["u"], reactionBasis={"degrees": [3], "nullControl": True}))
    angular = response["measurements"]["angularHarmonics"]

    control = angular["control"]
    assert control is not None
    assert control["channels"], "the control must actually have been measured, not declared"
    # An isotropic surrogate carries no angular structure by construction, so whatever it reads is
    # the estimator's own floor — and the data must sit well above it for the reading to mean
    # anything.
    assert control["meanA4OverA0"] < angular["meanA4OverA0"]
    assert angular["a4SeparationOverControl"] is not None
    assert angular["a4SeparationOverControl"] > 3.0, angular
    # The control states what it does and does NOT bound — a control read as covering everything is
    # worse than none.
    assert "does NOT bound reaction misspecification" in control["bounds"]
    assert "IDENTICAL estimator" in control["kind"]
    assert "control row beside them" in angular["howToRead"]

    off = observe_operator(_request(
        fields, fieldNames=["u"], reactionBasis={"degrees": [3], "nullControl": False}))
    assert off["measurements"]["angularHarmonics"]["control"] is None
    assert off["parameters"]["nullControl"] is False


def test_the_isotropic_surrogate_itself_shows_no_angular_structure():
    """The control's polarity: an ISOTROPIC world must read at the floor on both harmonics. If it
    did not, the control could not bound anything."""
    kx, ky = _kgrid()
    symbol = -0.5 * (kx ** 2 + ky ** 2)
    rng = np.random.default_rng(8)

    def step(s):
        a = s[0]
        return np.stack([np.real(np.fft.ifft2(np.fft.fft2(a) * symbol)) + (0.3 * a - 0.2 * a ** 3)])

    fields = _integrate(step, np.stack([0.4 * rng.standard_normal((N, N))]), frames=16)
    angular = observe_operator(_request(
        fields, fieldNames=["u"], reactionBasis={"degrees": [3]}))["measurements"]["angularHarmonics"]
    assert angular["meanA2OverA0"] < 0.02, angular
    assert angular["meanA4OverA0"] < 0.02, angular


# ── request handling ────────────────────────────────────────────────────────────────────────────


def test_the_balance_sweep_is_opt_in_and_its_request_is_validated():
    fields = _rational_world(frames=16, seed=1)
    plain = observe_operator(_request(fields, fieldNames=["u", "v"]))
    assert "dominantBalance" not in plain["measurements"]
    assert "angularHarmonics" not in plain["measurements"]
    assert plain["parameters"]["reactionBasisDegrees"] == []
    # With no declared nonlinearity AND no basis sweep, the effective-symbol caveat still fires.
    assert any("EFFECTIVE symbol" in c for c in plain["measurements"]["caveats"])

    bad = observe_operator(_request(fields, fieldNames=["u", "v"], reactionBasis={"degrees": [99]}))
    assert bad["status"] == "failed"
    assert "degrees" in bad["summary"]
    worse = observe_operator(_request(fields, fieldNames=["u", "v"], reactionBasis={"degrees": []}))
    assert worse["status"] == "failed"
