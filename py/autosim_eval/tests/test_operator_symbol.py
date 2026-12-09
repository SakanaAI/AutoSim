"""`observe operator` — the per-mode symbol read, on synthetic data whose answer is known.

Every field here is generated in this file from a PUBLIC-FORM complex Ginzburg-Landau equation and
from exactly-integrable linear systems, with parameters chosen for this test. Nothing about any
dataset under study is reproduced, and the estimator is given nothing but the frames, `dt`, and the
nonlinearity the caller declares.

The generating law, in the form it appears in the literature:

    A_t = A - (1 + i c1) (-Lap)^(alpha/2) A - (1 + i c3) |A|^2 A

whose linear symbol per Fourier mode is `L(k) = 1 - (1 + i c1) |k|^alpha`, i.e.

    Re L(k) = 1 - |k|^alpha ,     Im L(k) = -c1 |k|^alpha

`alpha = 2` is the ordinary Laplacian. Any other `alpha` is a different operator family, and the
whole point of the tool is that reading `alpha` off the data requires no prior guess about which
family the data came from — only the nonlinearity the candidate already assumed.
"""

from __future__ import annotations

import numpy as np
import pytest

from autosim_eval.operator_symbol import observe_operator, power_law_fit

N = 48
DT = 0.1
SUBSTEPS = 40
C1 = 0.8
C3 = -0.3


# ── generators (all local to this file) ─────────────────────────────────────────────────────────


def _kmag(n=N):
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=1.0)
    return np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)


def _cgle_symbol(alpha, c1=C1, n=N):
    return 1.0 - (1.0 + 1j * c1) * _kmag(n) ** alpha


#: Substeps of burn-in before the first stored frame. Long enough that the cubic term has saturated
#: the state, which is the regime the tool is actually used in — and the regime where an UNDECLARED
#: nonlinearity destroys the measurement (the nonlinearity balances the linear part by construction,
#: so the effective symbol's real part collapses). Testing on a growing transient instead would make
#: the no-nonlinearity case look far better than it is.
BURN = 4000
_CACHE: dict = {}


def _cgle(alpha, frames, seed, c1=C1, c3=C3, n=N, burn=BURN):
    """Integrating-factor RK4 on the public-form fractional CGLE. Fourth order in the substep, so
    the stored cadence carries the true dynamics to far better than the estimator resolves."""
    key = (alpha, frames, seed, c1, c3, n, burn)
    if key in _CACHE:
        return _CACHE[key]
    rng = np.random.default_rng(seed)
    a = 0.1 * (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    lin = _cgle_symbol(alpha, c1, n)
    h = DT / SUBSTEPS
    e, e2 = np.exp(lin * h), np.exp(lin * h / 2)

    def nhat(ahat):
        field = np.fft.ifft2(ahat)
        return np.fft.fft2(-(1.0 + 1j * c3) * np.abs(field) ** 2 * field)

    ahat = np.fft.fft2(a)
    out = []
    for step in range(burn + frames * SUBSTEPS):
        if step >= burn and (step - burn) % SUBSTEPS == 0:
            out.append(np.fft.ifft2(ahat))
        k1 = h * nhat(ahat)
        k2 = h * nhat(e2 * (ahat + k1 / 2))
        k3 = h * nhat(e2 * ahat + k2 / 2)
        k4 = h * nhat(e * ahat + e2 * k3)
        ahat = e * ahat + (e * k1 + 2 * e2 * (k2 + k3) + k4) / 6.0
    frames_out = np.array(out[:frames])
    _CACHE[key] = np.stack([frames_out.real, frames_out.imag], axis=-1)
    return _CACHE[key]


def _linear_exact(symbol, frames, seed, channels=1, n=N):
    """Exact trajectory of `dc/dt = M(k) c` — the matrix exponential per mode, no time-stepping
    error at all, so any deviation the estimator reports is the estimator's."""
    rng = np.random.default_rng(seed)
    start = rng.standard_normal((n, n, channels))
    hat0 = np.fft.fft2(start, axes=(0, 1))          # [n, n, C]
    out = []
    for t in range(frames):
        prop = _expm(symbol * (t * DT))              # [n, n, C, C]
        hat = np.einsum("xycd,xyd->xyc", prop, hat0)
        out.append(np.fft.ifft2(hat, axes=(0, 1)).real)
    return np.stack(out, axis=0)


def _expm(matrices):
    """Batched matrix exponential by eigendecomposition (the test matrices are diagonalizable)."""
    if matrices.shape[-1] == 1:
        return np.exp(matrices)
    values, vectors = np.linalg.eig(matrices)
    return vectors @ (np.exp(values)[..., None] * np.linalg.inv(vectors))


def _request(sequence, dt=DT, field_names=("re", "im"), **extra):
    """Wrap a `[T, X, Y, F]` array as a train-only access code the tool can execute."""
    frozen = np.asarray(sequence, dtype=np.float64)
    payload = repr(frozen.tolist())
    access = (
        "import numpy as np\n"
        f"_SEQ = np.array({payload}, dtype=np.float64)\n"
        "def load_samples():\n"
        f"    return {{'train': [{{'data_in': _SEQ[:1], 'data_out': _SEQ[1:], "
        f"'scalars': np.array([{C3}]), 'dt': {dt}}}]}}\n"
    )
    return {"datasetId": "synthetic", "accessCode": access, "fieldNames": list(field_names),
            "maxFrames": 64, **extra}


CUBIC_CGLE = {
    "complexPair": [0, 1],
    # N = -(1 + i*c3) |A|^2 A, with c3 read out of the disclosed scalar rather than hard-coded:
    # the coefficient is a linear form over [1, *scalars].
    "terms": [{"target": "A", "coefficient": {"re": [-1.0], "im": [0.0, -1.0]},
               "absPowers": {"A": 2}, "powers": {"A": 1}}],
}


# ── the reference behaviour ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("alpha", [1.6, 2.0])
def test_recovers_the_generating_operator_order(alpha):
    """The estimator returns the order the data was generated with, given only the nonlinearity the
    caller declares — and it is the SAME estimator for both, so the fractional reading is not a
    special case."""
    sequence = _cgle(alpha, frames=24, seed=11)
    response = observe_operator(_request(sequence, nonlinearity=CUBIC_CGLE))
    assert response["status"] == "complete", response["summary"]

    rows = response["measurements"]["radial"]
    assert rows, response["summary"]
    # Re L(k) = 1 - |k|^alpha, so the power-law reading of the real part returns offset ~1,
    # coefficient ~-1 and exponent ~alpha, with nothing about the family supplied.
    fit = response["measurements"]["powerLaw"]["leadingEigenvalueReal"]
    assert fit["r2"] > 0.9999
    assert abs(fit["exponent"] - alpha) < 0.02, fit
    assert abs(fit["offset"] - 1.0) < 0.05, fit
    assert abs(fit["coefficient"] + 1.0) < 0.05, fit
    # `c1` was never given to the estimator; it falls out of Im/(1-Re) as a consistency check.
    mid = [r for r in rows if 0.4 <= r["k"] <= 2.0]
    assert mid
    recovered = [-r["eigenvalues"][0]["im"] / (1.0 - r["eigenvalues"][0]["re"]) for r in mid]
    assert abs(float(np.mean(recovered)) - C1) < 0.02, recovered


def test_fractional_and_integer_orders_are_separated_far_beyond_their_uncertainty():
    """The discriminability claim: `|k|^1.6` and `|k|^2` are not marginally distinguishable at the
    resolution and noise a stored trajectory carries."""
    fits = {}
    for alpha in (1.6, 2.0):
        sequence = _cgle(alpha, frames=24, seed=11)
        response = observe_operator(_request(sequence, nonlinearity=CUBIC_CGLE))
        fits[alpha] = response["measurements"]["powerLaw"]["leadingEigenvalueReal"]

    gap = abs(fits[1.6]["exponent"] - fits[2.0]["exponent"])
    spread = max(fits[1.6]["exponentStdError"] or 0.0, fits[2.0]["exponentStdError"] or 0.0)
    assert gap > 0.3, fits
    assert spread == 0.0 or gap / spread > 50, (gap, spread)


def test_undeclared_nonlinearity_collapses_the_real_part_and_says_so():
    """The honest negative. With no nonlinearity declared the tool measures the EFFECTIVE symbol; on
    a saturated state the nonlinearity balances the linear part, the real part collapses toward zero,
    and no order is readable. The caveat must be present and the number must not be dressed up."""
    sequence = _cgle(1.6, frames=24, seed=11)
    response = observe_operator(_request(sequence))
    assert response["status"] == "complete"

    measurements = response["measurements"]
    assert measurements["nonlinearity"]["declared"] is False
    assert any("EFFECTIVE symbol" in c for c in measurements["caveats"])
    assert "NO nonlinearity declared" in response["summary"]

    declared = observe_operator(_request(sequence, nonlinearity=CUBIC_CGLE))
    band = lambda resp: [r for r in resp["measurements"]["radial"] if 0.4 <= r["k"] <= 2.0]  # noqa: E731
    effective = np.array([r["eigenvalues"][0]["re"] for r in band(response)])
    linear = np.array([r["eigenvalues"][0]["re"] for r in band(declared)])
    # The declared read spans the true symbol's range; the effective one sits near zero throughout.
    assert np.abs(effective).max() < 0.5 * np.abs(linear).max()


# ── generalization 1: multi-channel, matrix-valued symbol ───────────────────────────────────────


def test_matrix_symbol_and_eigenvalues_on_a_two_channel_medium():
    """`M(k)` by least squares on 2 channels, then eigenvalues — the generalization the
    single-complex-field form does not cover."""
    k2 = _kmag() ** 2
    du, dv = 0.7, 0.15
    jac = np.array([[0.4, -1.1], [0.9, -0.6]])
    symbol = np.zeros((N, N, 2, 2), dtype=np.complex128)
    symbol[..., 0, 0] = jac[0, 0] - du * k2
    symbol[..., 0, 1] = jac[0, 1]
    symbol[..., 1, 0] = jac[1, 0]
    symbol[..., 1, 1] = jac[1, 1] - dv * k2

    sequence = _linear_exact(symbol, frames=16, seed=5, channels=2)
    response = observe_operator(_request(sequence, field_names=("u", "v")))
    assert response["status"] == "complete", response["summary"]

    rows = response["measurements"]["radial"]
    assert rows
    assert response["measurements"]["channels"] == ["u", "v"]
    checked = 0
    for row in rows:
        assert len(row["eigenvalues"]) == 2                 # a matrix symbol, not a scalar one
        assert len(row["symbol"]) == 2 and len(row["symbol"][0]) == 2
        expected = np.linalg.eigvals(np.array([
            [jac[0, 0] - du * row["k"] ** 2, jac[0, 1]],
            [jac[1, 0], jac[1, 1] - dv * row["k"] ** 2]]))
        got = np.array([complex(v["re"], v["im"]) for v in row["eigenvalues"]])
        if row["derivativeStress"] > 0.5:
            # Declared out of range by the tool itself, so it is not asserted against here — see
            # `test_shells_the_cadence_cannot_resolve_are_flagged_rather_than_quietly_wrong`.
            continue
        assert np.allclose(np.sort(expected.real)[::-1], np.sort(got.real)[::-1], atol=2e-3), (
            row["k"], expected, got)
        checked += 1
    assert checked >= 8, f"only {checked} shells were inside the resolvable range"


def test_shells_the_cadence_cannot_resolve_are_flagged_rather_than_quietly_wrong():
    """The estimator's one approximation is a central difference on the stored cadence, so a mode
    whose own timescale is shorter than `dt` is recovered with a magnitude bias. That bound is
    reported per shell as `derivativeStress` and named in the caveats — the failure mode a reader
    would otherwise meet as an unexplained few-per-mille discrepancy at the top of the k range."""
    k2 = _kmag() ** 2
    symbol = (-0.7 * k2)[..., None, None].astype(np.complex128)
    sequence = _linear_exact(symbol, frames=16, seed=5, channels=1)
    response = observe_operator(_request(sequence, field_names=("u",)))

    rows = response["measurements"]["radial"]
    stress = np.array([r["derivativeStress"] for r in rows])
    assert stress[0] < stress[-1]                       # monotone in |k| for a diffusive symbol
    assert stress.max() > 0.5, stress
    assert any("|lambda|*dt above" in c for c in response["measurements"]["caveats"])
    # Inside the resolvable range the read is accurate; the flag is what separates the two regimes.
    inside = [r for r in rows if r["derivativeStress"] <= 0.5]
    assert inside
    for row in inside:
        assert abs(row["eigenvalues"][0]["re"] + 0.7 * row["k"] ** 2) < 2e-3, row


def test_matrix_symbol_recovers_a_non_monotonic_growth_rate():
    """A medium whose fastest-growing mode is at a FINITE wavenumber while `k = 0` is stable. Any
    scalar summary of the spectrum misses it; the k-resolved eigenvalue does not."""
    k2 = _kmag() ** 2
    # Uphill transport in one channel, held in check by a fourth-order term.
    symbol = np.zeros((N, N, 2, 2), dtype=np.complex128)
    symbol[..., 0, 0] = -0.9 + 0.55 * k2 - 0.25 * k2 ** 2
    symbol[..., 0, 1] = -0.5
    symbol[..., 1, 0] = 0.3
    symbol[..., 1, 1] = -1.2 - 0.4 * k2

    sequence = _linear_exact(symbol, frames=14, seed=7, channels=2)
    response = observe_operator(_request(sequence, field_names=("u", "v")))
    rows = response["measurements"]["radial"]
    lead = np.array([r["eigenvalues"][0]["re"] for r in rows])
    ks = np.array([r["k"] for r in rows])

    peak = int(np.argmax(lead))
    assert 0 < peak < len(lead) - 1, list(zip(ks, lead))     # an INTERIOR maximum
    assert lead[peak] > lead[0] and lead[peak] > lead[-1]
    # And the power-law reading correctly reports that a power law does NOT describe this curve.
    fit = response["measurements"]["powerLaw"]["leadingEigenvalueReal"]
    assert fit["r2"] < 0.99, fit


# ── generalization 2: the (kx, ky) map, and what radial averaging costs ─────────────────────────


def test_map2d_retains_an_off_axis_anisotropy_that_radial_averaging_destroys():
    """Shell-averaging over `|k|` is a choice, not a default. On a medium whose transport tensor's
    principal axes are rotated off the grid axes, the radial table cannot represent the deviation at
    any resolution, while the retained (kx, ky) map shows it directly."""
    kx = 2.0 * np.pi * np.fft.fftfreq(N, d=1.0)
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    theta = np.deg2rad(31.0)
    cos, sin = np.cos(theta), np.sin(theta)
    par = cos * KX + sin * KY            # along the medium's own axes, which are not the grid's
    perp = -sin * KX + cos * KY
    symbol = (-(0.9 * par ** 2 + 0.08 * perp ** 2))[..., None, None].astype(np.complex128)

    sequence = _linear_exact(symbol, frames=14, seed=3, channels=1)
    response = observe_operator(
        _request(sequence, field_names=("u",), reduction="both"))
    assert response["status"] == "complete", response["summary"]

    grid = np.array(response["measurements"]["map2d"]["leadingEigenvalueRe"])
    map_kx = np.array(response["measurements"]["map2d"]["kx"])
    map_ky = np.array(response["measurements"]["map2d"]["ky"])
    radius = np.sqrt(map_kx[:, None] ** 2 + map_ky[None, :] ** 2)

    # Inside one thin |k| annulus the map varies by more than an order of magnitude with DIRECTION.
    ring = (radius > 0.8) & (radius < 1.2)
    assert ring.sum() > 8
    values = np.abs(grid[ring])
    assert values.max() / max(values.min(), 1e-12) > 5.0, (values.min(), values.max())

    # The radial table collapses that ring to one number, and announces the loss.
    rows = response["measurements"]["radial"]
    assert rows
    assert any("destroys an angular signature" in c for c in response["measurements"]["caveats"])
    shell = min(rows, key=lambda r: abs(r["k"] - 1.0))
    assert shell["leadingStdDev"]["re"] > 0.1 * abs(shell["eigenvalues"][0]["re"]), shell


def test_radial_reduction_is_not_forced_and_map2d_is_opt_in():
    sequence = _cgle(2.0, frames=14, seed=2)
    only_map = observe_operator(_request(sequence, nonlinearity=CUBIC_CGLE, reduction="map2d"))
    assert "map2d" in only_map["measurements"]
    assert "radial" not in only_map["measurements"]
    assert only_map["measurements"]["map2d"]["reduction"] == "none (kx, ky retained)"

    default = observe_operator(_request(sequence, nonlinearity=CUBIC_CGLE))
    assert "radial" in default["measurements"] and "map2d" not in default["measurements"]
    assert any("radial reduction averages" in c for c in default["measurements"]["caveats"])


# ── declaration handling ────────────────────────────────────────────────────────────────────────


def test_a_malformed_nonlinearity_is_rejected_with_a_reason_not_a_traceback():
    sequence = _cgle(2.0, frames=12, seed=4)
    bad = observe_operator(_request(sequence, nonlinearity={"terms": [{"target": "nope"}]}))
    assert bad["status"] == "failed"
    assert "unknown channel" in bad["summary"]

    worse = observe_operator(_request(sequence, nonlinearity={"terms": "not a list"}))
    assert worse["status"] == "failed"
    assert "terms must be a list" in worse["summary"]


def test_a_wrong_nonlinear_coefficient_moves_the_answer_and_is_the_callers_risk():
    """The estimator reports what the DECLARED ansatz implies, so the declaration is load-bearing and
    is echoed back in the response. A 50%-wrong nonlinear coefficient moves the recovered exponent
    well beyond the fit's own stated uncertainty. How FAR it moves is a property of the data, not of
    the tool — on this field the shift is small, and nothing here should be read as a bound."""
    sequence = _cgle(1.6, frames=24, seed=11)
    right = observe_operator(_request(sequence, nonlinearity=CUBIC_CGLE))
    halved = observe_operator(_request(sequence, nonlinearity={
        "complexPair": [0, 1],
        "terms": [{"target": "A", "coefficient": {"re": [-0.5], "im": [0.0, -0.5]},
                   "absPowers": {"A": 2}, "powers": {"A": 1}}],
    }))
    fit_right = right["measurements"]["powerLaw"]["leadingEigenvalueReal"]
    fit_halved = halved["measurements"]["powerLaw"]["leadingEigenvalueReal"]
    assert abs(fit_right["exponent"] - 1.6) < 0.02
    shift = abs(fit_halved["exponent"] - fit_right["exponent"])
    stated = max(fit_right["exponentStdError"] or 0.0, fit_halved["exponentStdError"] or 0.0)
    assert shift > 0.0
    # Measured here: shift ~0.019 against a stated standard error ~0.0065, i.e. ~3x. The bound is
    # 2x so the test pins "the declaration matters, beyond the fit's own uncertainty" without
    # pinning a magnitude this field happens to produce.
    assert stated == 0.0 or shift > 2 * stated, (shift, stated)
    assert halved["measurements"]["nonlinearity"]["termCount"] == 1


def test_saturating_denominator_terms_are_expressible_without_executing_caller_code():
    """A rational, saturating reaction term — the shape a Michaelis-Menten / Holling kinetics needs —
    is declarable through the term schema, so the tool never has to `exec` a caller expression in the
    trusted plane that holds the dataset access code."""
    k2 = _kmag() ** 2
    symbol = (-0.35 * k2 - 0.2)[..., None, None].astype(np.complex128)
    linear = _linear_exact(symbol, frames=14, seed=9, channels=1)
    spec = {"terms": [{"target": 0, "coefficient": 0.0, "powers": {"u": 1},
                       "denominator": {"constant": 1.0, "absPowers": {"u": 1}}}]}
    response = observe_operator(_request(linear, field_names=("u",), nonlinearity=spec))
    assert response["status"] == "complete", response["summary"]
    # A zero-coefficient rational term evaluates to zero, so the linear read is unchanged: the point
    # is that the DECLARATION is accepted and evaluated, not that it changes this answer.
    fit = response["measurements"]["powerLaw"]["leadingEigenvalueReal"]
    assert abs(fit["exponent"] - 2.0) < 0.05, fit


# ── the power-law reading itself ─────────────────────────────────────────────────────────


def test_power_law_fit_recovers_an_exact_exponent_and_flags_a_curve_that_is_not_one():
    k = np.geomspace(0.2, 3.0, 24)
    exact = power_law_fit(k, 1.0 - k ** 1.37)
    assert abs(exact["exponent"] - 1.37) < 1e-3
    assert exact["r2"] > 1 - 1e-9
    assert abs(exact["offset"] - 1.0) < 1e-6
    assert abs(exact["coefficient"] + 1.0) < 1e-6

    bumpy = power_law_fit(k, np.sin(3.0 * k) + 0.2 * k)
    assert bumpy["r2"] < 0.98            # a poor r2 is the result, not a failure
    assert power_law_fit(k[:2], k[:2]) is None
