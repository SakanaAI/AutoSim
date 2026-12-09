"""Per-field colormap policy. A diverging map centred at 0 over [-vlim,+vlim] wastes ~half
its colours on a non-negative field's never-occupied [-vlim,0) half — measured 48.67-49.72% dead on euler
`energy`. Non-negative truth -> sequential over the real range; signed -> diverging
centred at 0."""
import numpy as np

from autosim_render import animate as an


def _theme():
    return an._apply_theme()  # returns the cmap dict


def test_nonnegative_field_uses_sequential_robust_occupied_range():
    theme = _theme()
    rng = np.random.default_rng(0)
    gt = [np.abs(rng.standard_normal((6, 8))) + 0.05 for _ in range(4)]   # strictly > 0
    pred = [np.abs(rng.standard_normal((6, 8))) for _ in range(4)]        # >= 0
    cmap, vmin, vmax = an._field_cmap_scale(gt, pred, theme)
    assert cmap == theme["seq"]              # SEQUENTIAL, not the diverging RdBu_r
    assert vmin >= 0.0
    assert vmax > 0


def test_positive_freestream_variations_do_not_disappear_behind_zero_floor():
    """Regression for 87722/body_real-s022.

    The u field is a positive freestream with small physical wake variations.  A
    sequential [0, vmax] scale spends almost its entire colormap on values absent
    from the fluid and made the encoded truth panel look uniform.  A small low-value
    foil footprint must not force that zero floor back into the scale decision.
    """
    theme = _theme()
    y, x = np.mgrid[-1:1:64j, -1:1:128j]
    gt, pred = [], []
    foil = (x > -0.75) & (x < -0.35) & (np.abs(y) < 0.025)
    for k in range(12):
        wake = 0.025 * np.sin(10 * x - 0.4 * k) * np.exp(-4 * y * y)
        truth = 1.0 + wake
        # A persistently bad simulation spans a much wider range than the data.
        # It must clip against the reference scale rather than washing the truth out.
        simulation = 1.0 + 8.0 * wake
        truth[foil] = 0.2
        simulation[foil] = 0.18
        gt.append(truth)
        pred.append(simulation)

    cmap, vmin, vmax = an._field_cmap_scale(gt, pred, theme)
    truth = np.asarray(gt).reshape(-1)
    visible_fraction = (np.percentile(truth, 95) - np.percentile(truth, 5)) / (vmax - vmin)

    assert cmap == theme["seq"]
    assert vmin > 0.8, "a sparse solid-object footprint must not pin a freestream field to zero"
    assert visible_fraction > 0.5, "the physical wake must use a visible share of the colormap"


def test_prediction_does_not_set_the_reference_colour_range():
    """Truth and simulation use one scale, but truth defines it.

    Otherwise a consistently over-amplitude simulation compresses the measured
    data even though there is no isolated blow-up frame for the temporal outlier
    guard to reject.
    """
    theme = _theme()
    rng = np.random.default_rng(5)
    gt = np.clip(rng.normal(1.0, 0.02, size=(8, 32, 64)), 0, None)
    close_pred = gt + rng.normal(0, 0.002, size=gt.shape)
    wide_pred = 1.0 + 20.0 * (close_pred - 1.0)

    close_scale = an._field_cmap_scale(list(gt), list(close_pred), theme)
    wide_scale = an._field_cmap_scale(list(gt), list(wide_pred), theme)

    assert wide_scale == close_scale


def test_zero_heavy_mask_keeps_zero_floor():
    theme = _theme()
    mask = np.zeros((4, 32, 64))
    mask[:, 10:15, 8:20] = 1.0
    cmap, vmin, vmax = an._field_cmap_scale(list(mask), list(mask.copy()), theme)
    assert cmap == theme["seq"]
    assert vmin == 0.0
    assert vmax == 1.0


def test_signed_field_uses_diverging_symmetric():
    theme = _theme()
    rng = np.random.default_rng(1)
    gt = [rng.standard_normal((6, 8)) for _ in range(4)]                  # has negatives
    pred = [rng.standard_normal((6, 8)) for _ in range(4)]
    cmap, vmin, vmax = an._field_cmap_scale(gt, pred, theme)
    assert cmap == theme["field"]            # DIVERGING
    assert vmin == -vmax                      # symmetric about 0 (sign-preserving)


def test_nonnegative_truth_with_negative_sim_keeps_truth_scale():
    """A wrong negative prediction clips; its magnitude remains visible in |error|."""
    theme = _theme()
    gt = [np.abs(np.random.default_rng(0).standard_normal((6, 8))) for _ in range(3)]
    pred = [np.random.default_rng(2).standard_normal((6, 8)) - 2.0 for _ in range(3)]  # negative
    cmap, vmin, vmax = an._field_cmap_scale(gt, pred, theme)
    assert cmap == theme["seq"]              # truth's sign decides the map
    assert vmin >= 0                          # prediction cannot wash out the reference


def test_signed_prediction_does_not_set_the_reference_colour_range():
    theme = _theme()
    rng = np.random.default_rng(7)
    gt = rng.normal(0, 0.05, size=(8, 32, 64))
    close_pred = gt + rng.normal(0, 0.002, size=gt.shape)
    wide_pred = 20.0 * close_pred

    close_scale = an._field_cmap_scale(list(gt), list(close_pred), theme)
    wide_scale = an._field_cmap_scale(list(gt), list(wide_pred), theme)

    assert wide_scale == close_scale
