"""Fit the named parameters of a model-written build123d program to the photos.

The program defines
    params = {"name": (starting value, how far off it might be), ...}   # metres or degrees
    def build(p): ... return a shape or a list of shapes                 # p: {"name": value}
and may use `scan`, the object's scan points (N, 3).

The harness, not the model, sets the numbers: Nelder-Mead minimises the outline mismatch, mean over every frame
where the object is masked of (1 - IoU) between the mask and the model's silhouette, with model parts behind
other scanned surfaces not counted. Rendering is at quarter resolution. Run as a subprocess (OCC is not
thread-safe):  python -m real2sim.paramfit <work> <name> <code.py> <out.json> [frames as JSON, e.g. "[12, 40]"]
With frames, only those frames count (for an object that moves, fit it where it is in those frames).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh

MAX_EVALS = 300  # builds per fit (compute budget)
DOWN = 4  # rendering at 1/DOWN resolution while fitting


def load_program(code: str, scan: np.ndarray):
    import build123d as bd
    import math
    env = {k: getattr(bd, k) for k in dir(bd) if not k.startswith("_")}
    env.update(math=math, np=np, bd=bd, scan=scan)
    exec(compile(code, "<program>", "exec"), env)
    params, build = env.get("params"), env.get("build")
    if not isinstance(params, dict) or not callable(build):
        raise ValueError("the program must define `params` (a dict) and `build(p)`")
    names = list(params)
    v0 = np.array([float(params[n][0]) for n in names])
    step = np.array([abs(float(params[n][1])) or 1e-3 for n in names])
    return names, v0, step, build


def mesh_of(build, p: dict, tol: float, ang: float) -> trimesh.Trimesh:
    s = build(p)
    shapes = s if isinstance(s, (list, tuple)) else [s]
    V, F, off = [], [], 0
    for sh in shapes:
        for so in sh.solids():
            v, f = so.tessellate(tol, ang)
            V += [(q.X, q.Y, q.Z) for q in v]
            F += [[a + off, b + off, c + off] for a, b, c in f]
            off += len(v)
    if not F:
        raise ValueError("build(p) made no solids (closed volumes)")
    return trimesh.Trimesh(np.array(V), np.array(F), process=False)


def mesh_with_faces(build, p: dict, tol: float, ang: float) -> tuple[trimesh.Trimesh, np.ndarray]:
    """The solid tessellated once (faces share their edges), with the CAD face each triangle belongs to, so
    renders can draw the model as CAD software does (render.cad_lines)."""
    import build123d as bd
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    s = build(p)
    shape = bd.Compound([so for sh in (s if isinstance(s, (list, tuple)) else [s]) for so in sh.solids()])
    BRepMesh_IncrementalMesh(shape.wrapped, tol, False, ang, True)
    V, F, fid, off = [], [], [], 0
    for k, face in enumerate(shape.faces()):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face.wrapped, loc)
        if tri is None:
            continue
        T = loc.Transformation()
        for i in range(1, tri.NbNodes() + 1):
            q = tri.Node(i).Transformed(T)
            V.append((q.X(), q.Y(), q.Z()))
        rev = face.wrapped.Orientation() == TopAbs_REVERSED
        for i in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(i).Get()
            F.append([off + a - 1, off + c - 1, off + b - 1] if rev else [off + a - 1, off + b - 1, off + c - 1])
            fid.append(k)
        off += tri.NbNodes()
    if not F:
        raise ValueError("build(p) made no solids (closed volumes)")
    return trimesh.Trimesh(np.array(V), np.array(F), process=False), np.array(fid)


class Views:
    """The object's masked frames at reduced resolution, with the depth of everything else in the scan."""

    def __init__(self, work: Path, name: str, down: int = DOWN, frames: list[int] | None = None):
        from .agent import Scan, Target
        from . import render
        self.tgt = Target(work, name)
        sc = self.tgt.sc
        area = self.tgt.mask.reshape(len(self.tgt.mask), -1).sum(1)
        self.frames = [int(i) for i in np.nonzero(area)[0] if frames is None or int(i) in frames]
        if not self.frames:
            raise ValueError(f"'{name}' has no mask on any of the frames {frames}")
        self.w, self.h = sc.W // down, sc.H // down
        self.rays, self.masks, self.occ = [], [], []
        occ = o3d.t.geometry.RaycastingScene()
        occ.add_triangles(render._tmesh(*self.tgt.occluder))
        for i in self.frames:
            K = sc.K(i).copy()
            K[:2] *= self.w / sc.W
            K[0, 2] = (sc.K(i)[0, 2] + 0.5) * self.w / sc.W - 0.5
            K[1, 2] = (sc.K(i)[1, 2] + 0.5) * self.h / sc.H - 0.5
            r = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
                o3d.core.Tensor(K, o3d.core.float64), o3d.core.Tensor(sc.poses.ext4(i), o3d.core.float64),
                self.w, self.h)
            self.rays.append(r)
            self.occ.append(occ.cast_rays(r)["t_hit"].numpy())
            m = cv2.resize(self.tgt.mask[i].astype(np.uint8), (self.w, self.h), interpolation=cv2.INTER_AREA) > 0
            self.masks.append(m)
        self.tol = sc.res

    def ious(self, mesh: trimesh.Trimesh) -> np.ndarray:
        from . import render
        s = o3d.t.geometry.RaycastingScene()
        s.add_triangles(render._tmesh(mesh.vertices, mesh.faces))
        out = []
        for r, m, oc in zip(self.rays, self.masks, self.occ):
            t = s.cast_rays(r)["t_hit"].numpy()
            vis = np.isfinite(t) & ~(oc < t - self.tol)
            out.append((vis & m).sum() / max((vis | m).sum(), 1))
        return np.array(out)


def gap(mesh: trimesh.Trimesh, P: np.ndarray) -> tuple[float, float]:
    """Distance from each scan point to the model's surface: median and 90th percentile (metres)."""
    from . import render
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(render._tmesh(mesh.vertices, mesh.faces))
    d = s.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy()
    return float(np.median(d)), float(np.percentile(d, 90))


def fit(work: Path, name: str, code: str, frames: list[int] | None = None) -> dict:
    from scipy.optimize import minimize
    t0 = time.time()
    views = Views(work, name, frames=frames)
    P = views.tgt.cut.vertices
    names, v0, step, build = load_program(code, P)
    tol = views.tol
    n = {"evals": 0}

    def loss(x):
        n["evals"] += 1
        p = dict(zip(names, v0 + x * step))
        try:
            return float(np.mean(1 - views.ious(mesh_of(build, p, tol, 0.3))))
        except Exception:  # noqa: BLE001  (parameters that do not build are as bad as no overlap)
            return 2.0

    start = loss(np.zeros(len(names)))
    if start >= 2.0:  # report the starting build's error
        mesh_of(build, dict(zip(names, v0)), tol, 0.3)
    if names:
        r = minimize(loss, np.zeros(len(names)), method="Nelder-Mead",
                     options={"maxfev": MAX_EVALS, "initial_simplex": np.vstack([np.zeros(len(names)),
                                                                                  np.eye(len(names))]),
                              "xatol": 0.02, "fatol": 1e-4})
        x = r.x
    else:
        x = np.zeros(0)
    fitted = dict(zip(names, (v0 + x * step).tolist()))
    final, face_id = mesh_with_faces(build, fitted, tol / 2, 0.1)
    ious = views.ious(final)
    med, p90 = gap(final, P)
    return {"params": fitted, "start": dict(zip(names, v0.tolist())), "mean_iou": float(ious.mean()),
            "start_mean_iou": float(1 - start) if start < 2 else None, "min_iou": float(ious.min()),
            "frames": len(views.frames), "gap_median_m": med, "gap_p90_m": p90, "evals": n["evals"],
            "seconds": time.time() - t0, "vertices": final.vertices.tolist(), "faces": final.faces.tolist(),
            "face_ids": face_id.tolist()}


if __name__ == "__main__":
    work, name, code_path, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    frames = json.loads(sys.argv[5]) if len(sys.argv) > 5 else None
    try:
        res = {"ok": True, **fit(work, name, code_path.read_text(), frames)}
    except Exception as e:  # noqa: BLE001
        import traceback
        res = {"ok": False, "error": traceback.format_exc(limit=4)[-3000:]}
    out.write_text(json.dumps(res))
