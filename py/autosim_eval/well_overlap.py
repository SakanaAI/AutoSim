"""Held-out diagnostics for a single The Well draw. Never serialize frame identities."""

from __future__ import annotations


def frame_overlap(draw: dict, fit_horizon: int = 0) -> dict:
    """Count each destination target once per window, regardless of source multiplicity.

    The shared pool includes the training and validation windows even on test-only
    requests. Dedicated directories are disjoint by file. Do not decode a missing
    split just to count its windows.
    """
    horizon, n_input = draw["horizon"], draw["nInput"]
    header = {"horizon": horizon, "policy": draw.get("policy", "unknown")}
    if draw.get("unavailable") or not draw["test"] or "policy" not in draw:
        return {**header, "status": "unavailable"}
    depth = fit_horizon or horizon

    def frames(window, start, stop):
        file, trajectory, first = window
        return {(file, trajectory, first + i) for i in range(start, stop)}

    train_targets, train_inputs, validation = set(), set(), set()
    for w in draw["train"]:
        train_inputs.update(frames(w, 0, n_input))
        train_targets.update(frames(w, n_input, n_input + depth))
    train = train_inputs | train_targets
    val_in_train = 0
    for w in draw["val"]:
        validation.update(frames(w, 0, n_input + horizon))
        val_in_train += len(frames(w, n_input, n_input + horizon) & train)

    unique = set()
    in_train = also_targets = in_val = affected = 0
    for w in draw["test"]:
        targets = frames(w, n_input, n_input + horizon)
        unique.update(targets)
        in_train += len(targets & train)
        also_targets += len(targets & train_targets)
        in_val += len(targets & validation)
        affected += not targets.isdisjoint(train)
    return {
        **header, "status": "available", "trainHorizon": depth,
        "testWindows": len(draw["test"]), "testWindowsInTrain": affected,
        "testTargets": len(draw["test"]) * horizon, "uniqueTestTargets": len(unique),
        "testTargetsInTrain": in_train, "testTargetsInTrainTargets": also_targets,
        "testTargetsInVal": in_val,
        "valTargets": len(draw["val"]) * horizon if draw["val"] else None,
        "valTargetsInTrain": val_in_train if draw["val"] else None,
    }
