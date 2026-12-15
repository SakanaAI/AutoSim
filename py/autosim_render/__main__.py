"""`python -m autosim_render <command>` — post-hoc viz data plane.

Commands:
  rollout    read a JSON request on stdin, write a JSON rollout-comparison result
  animate    read a JSON request on stdin, render an mp4 (+ JSON metadata) to disk
  frames     read a JSON request on stdin, render 2-panel GT|sim PNGs at selected steps
  candidate  replay an exact scored-rollout artifact into a bounded candidate residual PNG
  views      check or run the views an application defines for a dataset (views.py)
  viewer-data  read run directories (JSON request on stdin), write the data of the results page
"""

from __future__ import annotations

import json
import os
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

    if cmd == "data-video":
        from .animate import render_data_video

        resp = render_data_video(_read_req())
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

    if cmd == "views":
        from .views import main as views_main

        req = _read_req()
        # Application code runs here: anything it prints goes to stderr, so stdout carries only the
        # JSON response.
        sys.stdout.flush()
        out = os.fdopen(os.dup(1), "w")
        os.dup2(2, 1)
        resp = views_main(req)
        sys.stdout.flush()
        out.write(json.dumps(resp))
        out.write("\n")
        out.flush()
        return 0 if resp.get("ok") else 1

    if cmd == "viewer-data":
        from .viewer_data import export

        req = _read_req()
        # Loading the run's application directories runs application code: anything it prints goes
        # to stderr, so stdout carries only the JSON response.
        sys.stdout.flush()
        out = os.fdopen(os.dup(1), "w")
        os.dup2(2, 1)
        resp = export(req)
        sys.stdout.flush()
        out.write(json.dumps(resp))
        out.write("\n")
        out.flush()
        return 0 if resp.get("ok") else 1

    sys.stderr.write(f"autosim_render: unknown command {cmd!r} (rollout|animate|frames|candidate|views|viewer-data)\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
