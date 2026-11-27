"""Single-ffmpeg-resolver invariant.

**Invariant:** every module that saves an animation resolves its writer through the ONE shared
resolver `autosim_render.animate.configure_writer`, and nobody constructs `FFMpegWriter` directly.

Why: matplotlib's FFMpegWriter defaults to a bare `ffmpeg` PATH lookup. On a host where
`~/.local/bin` is only added to PATH by `.profile` (interactive shells), every non-interactive
render fails. `configure_writer` resolves the imageio-ffmpeg BINARY explicitly.

The scan is **AST-based, not grep**: this very file (and `configure_writer`'s own docstring) mention
`FFMpegWriter` in prose, and a naive substring scan would flag them.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

PY = Path(__file__).resolve().parents[2]  # py/
sys.path.insert(0, str(PY))

from autosim_render.animate import configure_writer  # noqa: E402

RESOLVER = "configure_writer"


_SKIP_DIRS = {"__pycache__", "tests"}


def _modules() -> list[Path]:
    """Every shipped python module under py/ (excluding tests and caches)."""
    return [p for p in PY.rglob("*.py") if not _SKIP_DIRS.intersection(p.parts)]


def _calls_named(tree: ast.AST, name: str) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id == name:
            return True
        if isinstance(fn, ast.Attribute) and fn.attr == name:
            return True
    return False


def _mentions_symbol(tree: ast.AST, name: str) -> bool:
    """`name` appears as real code (Name/Attribute/import), never as a docstring substring."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == name:
            return True
        if isinstance(node, ast.Attribute) and node.attr == name:
            return True
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if any(a.name == name or a.asname == name for a in node.names):
                return True
    return False


def _defines_or_imports(tree: ast.AST, name: str) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return True
        if isinstance(node, ast.ImportFrom) and any(a.name == name for a in node.names):
            return True
    return False


def test_nobody_constructs_ffmpegwriter_directly():
    offenders = []
    for path in _modules():
        tree = ast.parse(path.read_text(), filename=str(path))
        if _calls_named(tree, "FFMpegWriter"):
            offenders.append(path.relative_to(PY))
    assert not offenders, (
        f"{offenders} construct FFMpegWriter directly — that does a bare `ffmpeg` PATH lookup and "
        f"fails in non-interactive shells. Use autosim_render.animate.{RESOLVER}() instead."
    )


def test_every_animation_saver_uses_the_shared_resolver():
    offenders = []
    for path in _modules():
        tree = ast.parse(path.read_text(), filename=str(path))
        if not _mentions_symbol(tree, "FuncAnimation"):
            continue  # not an animation driver
        if not _defines_or_imports(tree, RESOLVER):
            offenders.append(path.relative_to(PY))
    assert not offenders, (
        f"{offenders} build a FuncAnimation but never reach autosim_render.animate.{RESOLVER}() — "
        f"a new renderer that hardcodes its writer silently fails in a non-interactive shell."
    )


def test_the_scan_actually_sees_the_animation_drivers():
    """Guard the guard: if the discovery predicate breaks, the two tests above pass vacuously."""
    drivers = [p.relative_to(PY) for p in _modules()
               if _mentions_symbol(ast.parse(p.read_text(), filename=str(p)), "FuncAnimation")]
    names = {p.name for p in drivers}
    assert "animate.py" in names, f"expected the animation driver, saw {names}"


# ------------------------------------------------------------------ the resolver itself

def test_resolver_returns_an_absolute_ffmpeg_binary_not_a_bare_name():
    pytest.importorskip("imageio_ffmpeg")
    import matplotlib

    writer, ext = configure_writer()
    assert (writer, ext) == ("ffmpeg", "mp4")
    resolved = matplotlib.rcParams["animation.ffmpeg_path"]
    assert resolved != "ffmpeg", "left matplotlib on the bare PATH lookup"
    assert Path(resolved).is_absolute() and Path(resolved).exists(), resolved


def test_resolver_falls_back_to_pillow_without_imageio_ffmpeg(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _no_imageio(name, *a, **kw):
        if name == "imageio_ffmpeg":
            raise ImportError("simulated: imageio_ffmpeg absent")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", _no_imageio)
    assert configure_writer() == ("pillow", "gif")


def test_resolved_writer_actually_encodes_a_file(tmp_path):
    """End-to-end: the resolver's writer name is one matplotlib can really save with."""
    pytest.importorskip("imageio_ffmpeg")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    import numpy as np

    writer, ext = configure_writer()
    fig, ax = plt.subplots()
    im = ax.imshow(np.zeros((4, 4)))
    anim = FuncAnimation(fig, lambda t: [im], frames=range(3), blit=False)
    out = tmp_path / f"probe.{ext}"
    anim.save(str(out), writer=writer, fps=4)  # the call an animation driver makes
    plt.close(fig)
    assert out.exists() and out.stat().st_size > 0
