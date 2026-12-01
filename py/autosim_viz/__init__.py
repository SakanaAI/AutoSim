"""AutoSim run interface: read-only access to a run's knowledge base and artifacts.

``autosim_viz.run`` reads a run directory, ``autosim_viz.config`` loads run catalogs,
``autosim_viz.analysis`` provides dataset-agnostic analysis views, and ``notebooks/analysis.py``
is the Marimo interface launched by ``autosim viz ui``.
"""

from .config import Catalog, RunEntry, load_catalog
from .run import Clip, Run, Version, open_run

__all__ = ["Catalog", "Clip", "Run", "RunEntry", "Version", "load_catalog", "open_run"]
