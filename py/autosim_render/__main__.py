"""`python -m autosim_render <command>` — post-hoc viz data plane.

Commands:
  rollout    read a JSON request on stdin, write a JSON rollout-comparison result
  animate    read a JSON request on stdin, render an mp4 (+ JSON metadata) to disk
  frames     read a JSON request on stdin, render 2-panel GT|sim PNGs at selected steps
  candidate  replay an exact scored-rollout artifact into a bounded candidate residual PNG
"""

from __future__ import annotations

import json
import sys


def _read_req() -> dict:
    raw = sys.stdin.read()
    return json.loads(raw) if raw.strip() else {}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else ""

    if cmd == "rollout":
        from .rollout import rollout_compare

        resp = rollout_compare(_read_req())
        sys.stdout.write(json.dumps(resp))
        sys.stdout.write("\n")
        return 0

    if cmd == "animate":
        from .animate import animate

        resp = animate(_read_req())
        sys.stdout.write(json.dumps(resp))
        sys.stdout.write("\n")
        return 0 if resp.get("ok") else 1

    if cmd == "frames":
        from .frames import frames

        resp = frames(_read_req())
        sys.stdout.write(json.dumps(resp))
        sys.stdout.write("\n")
        return 0 if resp.get("ok") else 1

    if cmd == "candidate":
        from .candidate_panel import candidate_panel

        resp = candidate_panel(_read_req())
        sys.stdout.write(json.dumps(resp))
        sys.stdout.write("\n")
        return 0 if resp.get("ok") else 1

    sys.stderr.write(f"autosim_render: unknown command {cmd!r} (rollout|animate|frames|candidate)\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
