"""Views of the plankton dataset: plots that the default field panels do not give.

AutoSim runs every `view_<name>(data, out)` function of this file after each admitted version
(docs/views.md). `data.cases` holds the retained validation cases: `truth` and `pred` as float64
arrays `[steps, ny, nx, field]` with the fields `prey` and `grazer`. Each view writes its files into
`out` and returns a caption.
"""

from __future__ import annotations

import json

import numpy as np


def _plt():
    import matplotlib  # noqa: PLC0415 - imported when a view runs, never at module load

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    return plt


def view_population_phase(data, out):
    """Domain-mean prey against domain-mean grazer over the forecast, observed and simulated."""
    plt = _plt()
    prey, grazer = data.fields.index("prey"), data.fields.index("grazer")
    series = []
    fig, axes = plt.subplots(1, len(data.cases), figsize=(3.6 * len(data.cases), 3.4), squeeze=False)
    for ax, case in zip(axes[0], data.cases):
        # Both curves start at the last input frame, the state the forecast starts from.
        start = case.input[-1:] if case.input is not None else case.truth[:0]
        truth = np.concatenate([start, case.truth]).mean(axis=(1, 2))
        pred = np.concatenate([start, case.pred[:case.finite_steps]]).mean(axis=(1, 2))
        ax.plot(truth[:, prey], truth[:, grazer], "-o", color="#1c2026", ms=3, label="observed")
        ax.plot(pred[:, prey], pred[:, grazer], "--o", color="#c0392b", ms=3, label=data.label)
        ax.plot(truth[0, prey], truth[0, grazer], "s", color="#1c2026", ms=6)
        ax.set_title(f"validation case {case.index}", fontsize=9)
        ax.set_xlabel("mean prey")
        ax.set_ylabel("mean grazer")
        series.append({"case": case.index, "dt": case.dt,
                       "observed": {"prey": truth[:, prey].tolist(), "grazer": truth[:, grazer].tolist()},
                       "simulated": {"prey": pred[:, prey].tolist(), "grazer": pred[:, grazer].tolist()}})
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"{data.display_name}: {data.label}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "population_phase.png", dpi=110)
    (out / "population_phase.json").write_text(json.dumps({"version": data.version, "cases": series}, indent=1))
    drift = [abs(s["simulated"]["prey"][-1] - s["observed"]["prey"][-1]) for s in series if s["simulated"]["prey"]]
    return f"Square: the last input frame. Final mean-prey difference {max(drift):.3g} (largest over cases)." if drift else None


def view_transect(data, out):
    """Prey and grazer along the middle row of the first case, step by step (animation)."""
    plt = _plt()
    from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: PLC0415

    case = data.cases[0]
    row = case.truth.shape[1] // 2
    truth = case.truth[:, row]
    pred = case.pred[:case.finite_steps, row]
    lo, hi = float(min(truth.min(), pred.min())), float(max(truth.max(), pred.max()))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    lines = []
    for ax, name in zip(axes, data.fields):
        ax.set_title(name, fontsize=9)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("x (cells)")
        lines.append((ax.plot([], [], color="#1c2026", label="observed")[0],
                      ax.plot([], [], "--", color="#c0392b", label=data.label)[0]))
    axes[0].legend(fontsize=8, loc="upper right")
    x = np.arange(truth.shape[1])
    label = fig.suptitle("")

    def draw(step):
        for c, (obs, sim) in enumerate(lines):
            obs.set_data(x, truth[step, :, c])
            sim.set_data(x, pred[step, :, c] if step < len(pred) else np.full_like(x, np.nan, dtype=float))
        label.set_text(f"validation case {case.index}, row {row}, forecast step {step + 1}")
        return [line for pair in lines for line in pair]

    fig.tight_layout()
    FuncAnimation(fig, draw, frames=truth.shape[0]).save(out / "transect.gif", writer=PillowWriter(fps=3))
    return f"Middle row ({row}) of validation case {case.index}; {truth.shape[0]} forecast steps."
