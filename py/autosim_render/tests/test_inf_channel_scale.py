"""Render-honesty: a staged fp16 channel can saturate to inf (julia cyl unclipped pressure ~1e5 >
fp16 max 65504 — 81402/s003 had 14936 inf pixels). A colour scale computed WITH those inf values goes
non-finite → imshow normalises every real value to ~0 → the TRUTH panel goes blank. The scale must be
computed on FINITE values only; the inf pixels still DRAW (clipped to the over-colour), the honest
'this blew up' look. Mutation-proving: the pre-fix code returned inf here."""
import numpy as np

from autosim_render import animate as an

H, W = 6, 8


def _frames_with_inf(steps=5, inf_frac=0.05):
    """A field whose PRED holds a few inf pixels per frame (an overflowed channel); truth is physical."""
    rng = np.random.default_rng(0)
    truth = rng.standard_normal((steps, H, W)) * 0.3          # physical ±~1
    pred = rng.standard_normal((steps, H, W)) * 0.3
    n_inf = max(1, int(inf_frac * H * W))
    for s in range(steps):
        idx = rng.choice(H * W, n_inf, replace=False)
        flat = pred[s].reshape(-1)
        flat[idx] = np.inf                                    # the fp16-saturation footprint
    return truth, pred


def test_robust_error_vmax_is_finite_despite_inf():
    """|error| with inf pixels must still yield a FINITE, physical vmax (was inf pre-fix)."""
    truth, pred = _frames_with_inf()
    err = np.abs(pred - truth)                                # inf where pred is inf
    vmax = an.robust_error_vmax(err)
    assert np.isfinite(vmax), "inf pixels leaked into the colour scale (truth panel would blank)"
    assert vmax < 1e3                                         # driven by the physical ~1, not the inf


def test_all_inf_frame_does_not_poison_scale():
    """A frame that is ENTIRELY inf must be dropped from the scale decision, not make it inf."""
    truth, pred = _frames_with_inf()
    err = np.abs(pred - truth)
    err[2] = np.inf                                           # one wholly-blown frame
    vmax = an.robust_error_vmax(err)
    assert np.isfinite(vmax) and vmax < 1e3


def test_field_cmap_scale_finite_with_inf_pred():
    """Truth+sim shared scale must stay finite when PRED holds inf (else the truth panel blanks)."""
    truth, pred = _frames_with_inf()
    theme = {"field": "RdBu_r", "seq": "viridis", "err": "magma", "line": "#fff"}
    cmap, vmin, vmax = an._field_cmap_scale(list(truth), list(pred), theme)
    assert np.isfinite(vmin) and np.isfinite(vmax)
    assert vmax < 1e3


def test_neg_inf_pred_does_not_blank_sequential_floor():
    """A -inf pred pixel on a NON-NEGATIVE field must not drag vmin to -inf."""
    rng = np.random.default_rng(1)
    truth = np.abs(rng.standard_normal((5, H, W)))           # non-negative → sequential branch
    pred = np.abs(rng.standard_normal((5, H, W)))
    pred[0].reshape(-1)[0] = -np.inf
    theme = {"field": "RdBu_r", "seq": "viridis", "err": "magma", "line": "#fff"}
    cmap, vmin, vmax = an._field_cmap_scale(list(truth), list(pred), theme)
    assert cmap == "viridis"                                 # truth non-negative
    assert np.isfinite(vmin) and np.isfinite(vmax)


def test_shared_error_vmax_finite_with_inf():
    truth, pred = _frames_with_inf()
    err = np.abs(pred - truth)
    v = an.shared_error_vmax([err, err])
    assert np.isfinite(v) and v < 1e3


def test_finite_only_change_is_inert_on_clean_data():
    """The finite-only guard must NOT move the scale on an all-finite honest rollout."""
    rng = np.random.default_rng(3)
    err = np.abs(rng.standard_normal((8, H, W)))
    # reproduce the intended statistic directly on finite data
    pf = np.percentile(err.reshape(8, -1), an.ERR_SPATIAL_PCT, axis=1)
    med = np.median(pf)
    expect = float(np.max(pf[pf <= an.ERR_OUTLIER_K * med]))
    assert an.robust_error_vmax(err) == expect
