"""Stage the driven-oscillator predict dataset into a data root as `examples.npz`.

    python stage_driven_oscillator.py <data root>
        writes <data root>/driven_oscillator/examples.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

NAME = "driven_oscillator"
N_SPLITS = {"train": 256, "val": 128, "test": 128}
_SPLIT_SEED = {"train": 100, "val": 101, "test": 102}


def steady_state_law(omega_ratio: np.ndarray, damping_ratio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact steady-state amplitude ratio and phase lag of a linear damped harmonic oscillator."""
    denom = np.sqrt((1.0 - omega_ratio**2) ** 2 + (2.0 * damping_ratio * omega_ratio) ** 2)
    gain = 1.0 / denom
    phase_rad = np.arctan2(2.0 * damping_ratio * omega_ratio, 1.0 - omega_ratio**2)
    return gain, phase_rad


def generate_split(split: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(_SPLIT_SEED[split])
    omega = rng.uniform(0.1, 3.0, size=n)
    zeta = np.exp(rng.uniform(np.log(0.05), np.log(1.0), size=n))
    gain, phase = steady_state_law(omega, zeta)
    gain_obs = gain * (1.0 + 0.02 * rng.standard_normal(n))
    phase_obs = phase + 0.02 * rng.standard_normal(n)
    driving_params = np.stack([omega, zeta], axis=1).astype(np.float64)
    steady_response = np.stack([gain_obs, phase_obs], axis=1).astype(np.float64)
    return driving_params, steady_response


def stage(root: pathlib.Path) -> dict[str, str]:
    """Write `<root>/driven_oscillator/examples.npz` and `stage-manifest.json`."""
    out = pathlib.Path(root) / NAME
    out.mkdir(parents=True, exist_ok=True)
    driving_parts, response_parts, split_parts = [], [], []
    for split, n in N_SPLITS.items():
        x, y = generate_split(split, n)
        driving_parts.append(x)
        response_parts.append(y)
        split_parts.extend([split] * n)
    archive = out / "examples.npz"
    np.savez(
        archive,
        driving_params=np.concatenate(driving_parts, axis=0),
        steady_response=np.concatenate(response_parts, axis=0),
        split=np.array(split_parts),
    )
    manifest = {archive.name: hashlib.sha256(archive.read_bytes()).hexdigest()}
    (out / "stage-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def check(root: pathlib.Path) -> bool:
    archive = pathlib.Path(root) / NAME / "examples.npz"
    manifest = pathlib.Path(root) / NAME / "stage-manifest.json"
    if not archive.is_file() or not manifest.is_file():
        return False
    expected = json.loads(manifest.read_text()).get(archive.name)
    return hashlib.sha256(archive.read_bytes()).hexdigest() == expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=pathlib.Path)
    args = parser.parse_args()
    stage(args.data_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
