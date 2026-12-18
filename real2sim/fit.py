"""Stage 4, variant (b): fit simple primitives to each object's cut of the reference mesh.

Everything works in a desk frame: z = desk normal (gravity), origin on the desk plane. For each
object we try an oriented box, an upright cylinder, a lying rod and a simplified convex hull
(the "light retopology" fallback), extend each down to whatever it rests on, and keep the one
whose surface is closest to the reference points (with a penalty for > 50 faces).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh


# ---------- desk frame ----------

def desk_frame(n: np.ndarray, d: float, hint_x: np.ndarray | None = None) -> np.ndarray:
    """4x4 world-from-desk transform: z = n, origin = projection of the world origin on the plane."""
    z = n / np.linalg.norm(n)
    hx = hint_x if hint_x is not None else np.array([1.0, 0, 0])
    x = hx - (hx @ z) * z
    if np.linalg.norm(x) < 1e-3:
        x = np.array([0, 1.0, 0]) - z[1] * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = -d * z
    return T


def to_local(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    return (P - T[:3, 3]) @ T[:3, :3]


def distances(mesh: trimesh.Trimesh, P: np.ndarray) -> np.ndarray:
    """Unsigned distance from points P to the mesh surface."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(mesh.vertices.astype(np.float32)),
                        o3d.core.Tensor(mesh.faces.astype(np.uint32)))
    return scene.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy()


# ---------- candidates (in desk coordinates) ----------

SUPPORT = {"z": None}  # set per object by fit_object: height of what the object rests on


def support_height(P: np.ndarray, under: np.ndarray | None, grow: float = 0.02) -> float:
    """Height (desk frame) of what the object rests on: 0 for the desk; otherwise the top of the
    supporting object's scan within the object's footprint (grown by `grow`; the part right under
    the object is hidden), capped at the object's lowest point."""
    if under is None or len(under) == 0:
        return 0.0
    lo = np.percentile(P[:, 2], 1)
    hull = cv2.convexHull(P[:, :2].astype(np.float32))
    d = np.array([cv2.pointPolygonTest(hull, (float(x), float(y)), True) for x, y in under[:, :2]])
    near = under[(d > -grow) & (under[:, 2] < lo + 0.005)]
    if len(near) < 10:
        near = under
    return max(0.0, float(min(np.percentile(near[:, 2], 95), lo)))


def load_supports(run_dir: Path, items: list, V_desk: np.ndarray, label: np.ndarray):
    """{name: support height}, using segment/supports.json (what Claude says each rests on)."""
    from .segment import GROUND, load_supports_json
    sp = load_supports_json(run_dir)
    names = [it["name"] for it in items]
    out = {}
    for k, it in enumerate(items):
        on = sp.get(it["name"], GROUND)
        out[it["name"]] = (on, V_desk[label == names.index(on)] if on in names else None)
    return out


def _z_range(P, snap=0.015, min_h=0.002):
    lo, hi = np.percentile(P[:, 2], 1), np.percentile(P[:, 2], 99)
    sup = SUPPORT["z"]
    if sup is not None:
        lo = sup  # reach down to whatever it rests on (unscanned stands, legs, undersides)
    elif lo < snap:
        lo = 0.0
    return lo, max(hi, lo + min_h)


def footprint(P: np.ndarray):
    """Min-area rectangle of the points seen from above: centre (2,), size (2,) long side first, angle."""
    (cx, cy), (w, h), a = cv2.minAreaRect(P[:, :2].astype(np.float32))
    ang = np.radians(a)
    if w < h:
        w, h, ang = h, w, ang + np.pi / 2
    return np.array([cx, cy]), np.array([w, h]), ang


def pose(cx, cy, z, ang):
    T = np.eye(4)
    T[:2, :2] = [[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]
    T[:3, 3] = [cx, cy, z]
    return T


def box(P):
    c, s, ang = footprint(P)
    lo, hi = _z_range(P)
    m = trimesh.creation.box(extents=[s[0], s[1], hi - lo])
    m.apply_transform(pose(c[0], c[1], (lo + hi) / 2, ang))
    return m, {"kind": "box", "size": [float(s[0]), float(s[1]), float(hi - lo)], "angle": float(ang)}


def _circle(xy):
    """Algebraic (Kasa) circle fit: centre, radius."""
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    (a, bb, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    return np.array([a, bb]), float(np.sqrt(max(c + a * a + bb * bb, 1e-12)))


def cylinder(P, sections=16):
    lo, hi = _z_range(P)
    # fit the circle to the side wall only (points away from the top cap)
    side = P[P[:, 2] < lo + 0.85 * (hi - lo)]
    if len(side) < 30:
        side = P
    c, r = _circle(side[:, :2])
    c0, s0, _ = footprint(P)
    if not np.isfinite(r) or r > 0.75 * s0.max() or np.linalg.norm(c - c0) > s0.max():
        c, r = c0, s0.mean() / 2  # arc too short to trust: use the footprint
    m = trimesh.creation.cylinder(radius=r, height=hi - lo, sections=sections)
    m.apply_transform(pose(c[0], c[1], (lo + hi) / 2, 0))
    return m, {"kind": "cylinder", "radius": r, "height": float(hi - lo)}


def rod(P, sections=8):
    c, s, ang = footprint(P)
    lo, hi = _z_range(P)
    r = max((np.percentile(P[:, 2], 99) - np.percentile(P[:, 2], 1)) / 2, s[1] / 2, 0.002)
    m = trimesh.creation.cylinder(radius=r, height=s[0], sections=sections)
    R = np.eye(4)
    R[:3, :3] = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])[:3, :3]
    m.apply_transform(R)
    m.apply_transform(pose(c[0], c[1], lo + r, ang))
    return m, {"kind": "rod", "length": float(s[0]), "radius": float(r)}


def hull(P, faces=48):
    lo, _ = _z_range(P)
    base = P.copy()
    base[:, 2] = lo  # extend the visible surface down to the support
    pts = np.vstack([P, base])
    h = trimesh.convex.convex_hull(pts)
    if len(h.faces) > faces:
        o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(h.vertices), o3d.utility.Vector3iVector(h.faces))
        o = o.simplify_quadric_decimation(faces)
        h = trimesh.convex.convex_hull(np.asarray(o.vertices))
    return h, {"kind": "hull"}


CANDIDATES = {"box": box, "cylinder": cylinder, "rod": rod, "hull": hull}


def footprint_iou(m: trimesh.Trimesh, P: np.ndarray, cell: float = 0.002) -> float:
    """IoU, seen from above, of the model's footprint and the convex hull of the object points."""
    lo = np.minimum(P[:, :2].min(0), m.vertices[:, :2].min(0)) - 2 * cell
    hi = np.maximum(P[:, :2].max(0), m.vertices[:, :2].max(0)) + 2 * cell
    W, H = np.ceil((hi - lo) / cell).astype(int) + 1
    def raster(xy):
        img = np.zeros((H, W), np.uint8)
        pts = np.round((xy - lo) / cell).astype(np.int32)
        cv2.fillConvexPoly(img, cv2.convexHull(pts), 1)
        return img.astype(bool)
    a = raster(P[:, :2])
    b = np.zeros((H, W), bool)
    for f in m.faces:  # union of the projected triangles
        b |= raster(m.vertices[f, :2])
    return float((a & b).sum() / max((a | b).sum(), 1))


def fit_object(P_local: np.ndarray, max_faces: int = 50, face_penalty: float = 0.002,
               prefer_primitive: float = 0.003, support: float | None = None):
    SUPPORT["z"] = support
    res = []
    for name, f in CANDIDATES.items():
        try:
            m, info = f(P_local)
        except Exception as e:  # noqa: BLE001
            res.append({"kind": name, "error": str(e)})
            continue
        dist = distances(m, P_local)
        med = float(np.median(dist))
        iou = footprint_iou(m, P_local)
        score = med + 0.01 * (1 - iou) + (face_penalty if len(m.faces) > max_faces else 0.0)
        res.append({**info, "mesh": m, "median_m": med, "footprint_iou": iou, "p90_m": float(np.percentile(dist, 90)),
                    "faces": len(m.faces), "score": score})
    ok = [r for r in res if "mesh" in r]
    best = min(ok, key=lambda r: r["score"])
    prims = [r for r in ok if r["kind"] != "hull" and r["score"] <= best["score"] + prefer_primitive]
    if prims:  # a clean primitive close to the best fit beats a hull
        best = min(prims, key=lambda r: r["score"])
    return best, res


def run(run_dir: Path) -> dict:
    seg = run_dir / "segment"
    out = run_dir / "fit_b"
    out.mkdir(exist_ok=True)
    items = json.loads((seg / "objects.json").read_text())
    L = np.load(seg / "labels.npz")
    T = desk_frame(L["plane_n"], float(L["plane_d"]))
    np.save(out / "desk_frame.npy", T)
    mesh = o3d.io.read_triangle_mesh(str(run_dir / "reference.ply"))
    V = to_local(T, np.asarray(mesh.vertices))
    sups = load_supports(run_dir, items, V, L["label"])
    report = {}
    for k, it in enumerate(items):
        p = seg / f"obj_{it['name']}.ply"
        if not p.exists():
            continue
        cutm = o3d.io.read_triangle_mesh(str(p))
        P = to_local(T, np.asarray(cutm.sample_points_uniformly(4000).points))
        on, under = sups[it["name"]]
        sup = support_height(P, under)
        best, allc = fit_object(P, support=sup)
        m = best["mesh"].copy()
        m.apply_transform(T)  # back to world
        m.export(out / f"{it['name']}.ply")
        report[it["name"]] = {"rests_on": on, "support_m": sup, "chosen": best["kind"], "faces": best["faces"], "median_mm": 1000 * best["median_m"],
                              "candidates": {c["kind"]: {k: v for k, v in c.items() if k != "mesh"} for c in allc}}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    return report
