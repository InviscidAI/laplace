"""The numbers the pipeline is allowed to have, and where each one comes from.

Every tolerance in Phases 2-3 is one of:
  - a target from the build plan (below), or
  - measured from the scene: `resolution(run_dir)`, the reconstruction's own detail size, or
    the pixel footprint of a camera at a given depth (z / f), or
  - a library default or a numerical guard (1e-9 and the like), marked where used.
Nothing here was chosen by looking at a particular scene.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

# Build plan: "every object is its own clean mesh, at about 1 cm accuracy".
ACCURACY_M = 0.01
# Build plan: "a box is 8 vertices"; scored as "faces per simple object <= 50".
SIMPLE_FACES = 50
# Build plan, scoring: re-rendered views are compared with held-out photos. One frame in five.
HOLDOUT_EVERY = 5
# Engineering cap, not a tolerance: the scan handed to Claude must fit in a prompt.
MAX_SCAN_TRIANGLES = 6000


@lru_cache(maxsize=None)
def _resolution(path: str) -> float:
    import open3d as o3d
    m = o3d.io.read_triangle_mesh(path)
    V, T = np.asarray(m.vertices), np.asarray(m.triangles)
    e = np.linalg.norm(V[T[:, [1, 2, 0]]] - V[T], axis=2)
    return float(np.median(e))


def resolution(run_dir: Path) -> float:
    """Detail size of the reference reconstruction (median edge length of its mesh, metres).
    Surfaces closer than this cannot be told apart; it is the scene's noise floor."""
    return _resolution(str(Path(run_dir) / "reference.ply"))


def measurements(run_dir: Path) -> dict:
    """Hand measurements for the scene, if any: {object: [what, metres]} in measurements.json."""
    p = Path(run_dir) / "measurements.json"
    return {k: tuple(v) for k, v in json.loads(p.read_text()).items()} if p.exists() else {}
