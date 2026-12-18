"""Stage 1c-3: metric scale, reference mesh (TSDF fusion) and the phase-1 checks.

Conventions: extrinsic is camera-from-world [R|t] (OpenCV: x right, y down, z forward),
so X_cam = R @ X_world + t. Depth is z in camera coordinates.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


@dataclass
class Poses:
    extrinsic: np.ndarray  # S,3,4
    intrinsic: np.ndarray  # S,3,3
    depth: np.ndarray      # S,H,W
    depth_conf: np.ndarray # S,H,W
    scale: float = 1.0     # metres per stored unit already applied (1.0 = metric or unscaled)

    @classmethod
    def load(cls, path: Path) -> "Poses":
        d = np.load(path)
        return cls(d["extrinsic"], d["intrinsic"], d["depth"], d["depth_conf"],
                   float(d["scale"]) if "scale" in d else 1.0)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, extrinsic=self.extrinsic, intrinsic=self.intrinsic,
                            depth=self.depth, depth_conf=self.depth_conf, scale=self.scale)

    def scaled(self, s: float) -> "Poses":
        ext = self.extrinsic.copy()
        ext[:, :, 3] *= s
        return Poses(ext, self.intrinsic.copy(), self.depth * s, self.depth_conf, self.scale * s)

    def ext4(self, i: int) -> np.ndarray:
        m = np.eye(4)
        m[:3, :4] = self.extrinsic[i]
        return m

    def unproject(self, i: int, uv: np.ndarray, depth: np.ndarray | None = None) -> np.ndarray:
        """Pixel coords (N,2) of frame i -> world points (N,3), using the frame's depth map
        (bilinear) unless depth (N,) is given."""
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        if depth is None:
            depth = np.array([_bilinear(self.depth[i], u, v) for u, v in uv])
        K = self.intrinsic[i]
        x = (uv[:, 0] - K[0, 2]) / K[0, 0] * depth
        y = (uv[:, 1] - K[1, 2]) / K[1, 1] * depth
        cam = np.stack([x, y, depth], 1)
        R, t = self.extrinsic[i, :, :3], self.extrinsic[i, :, 3]
        return (cam - t) @ R  # R^T (X - t)


def _bilinear(img: np.ndarray, u: float, v: float) -> float:
    h, w = img.shape
    u = np.clip(u, 0, w - 1.001)
    v = np.clip(v, 0, h - 1.001)
    u0, v0 = int(u), int(v)
    du, dv = u - u0, v - v0
    return float(img[v0, u0] * (1 - du) * (1 - dv) + img[v0, u0 + 1] * du * (1 - dv)
                 + img[v0 + 1, u0] * (1 - du) * dv + img[v0 + 1, u0 + 1] * du * dv)


# ---------- metric scale ----------

def parse_ref(spec: str) -> tuple[int, tuple[float, float], tuple[float, float], float]:
    """'FRAME:X1,Y1:X2,Y2:METRES', pixel coords in frames/FRAME.png."""
    f, a, b, m = spec.split(":")
    p1 = tuple(float(v) for v in a.split(","))
    p2 = tuple(float(v) for v in b.split(","))
    return int(f), p1, p2, float(m)


def scale_from_refs(poses: Poses, refs: list[str]) -> float:
    """Metres per current unit, as the median over the reference lengths given."""
    ratios = []
    for spec in refs:
        i, p1, p2, metres = parse_ref(spec)
        a, b = poses.unproject(i, np.array([p1, p2]))
        ratios.append(metres / np.linalg.norm(a - b))
    return float(np.median(ratios))


def scale_from_metric_depth(poses: Poses, metric: np.ndarray, metric_mask: np.ndarray,
                            keep: float = 0.7) -> tuple[float, dict]:
    """Metres per model unit from a monocular metric-depth model: per frame, the median of
    metric/model depth over pixels both trust; then the median over frames. Also returns the
    spread across frames, which says how far to trust it."""
    masks = conf_masks(poses, keep) & metric_mask & (metric > 0)
    per_frame = [float(np.median(metric[i][m] / poses.depth[i][m]))
                 for i, m in enumerate(masks) if m.sum() > 100]
    if not per_frame:
        raise ValueError("no pixels where both depth maps are valid")
    s = float(np.median(per_frame))
    q1, q3 = np.percentile(per_frame, [25, 75])
    return s, {"frames_used": len(per_frame), "iqr_pct": float(100 * (q3 - q1) / s),
               "per_frame": per_frame}


# ---------- reference mesh ----------

def conf_masks(poses: Poses, keep: float = 0.7) -> np.ndarray:
    """Per frame, keep the `keep` fraction of pixels with the highest depth confidence."""
    thr = np.quantile(poses.depth_conf.reshape(len(poses.depth_conf), -1), 1 - keep, axis=1)
    return (poses.depth_conf >= thr[:, None, None]) & (poses.depth > 0)


def scene_extent(poses: Poses, masks: np.ndarray, step: int = 8) -> float:
    pts = []
    for i in range(len(poses.depth)):
        vs, us = np.nonzero(masks[i][::step, ::step])
        uv = np.stack([us * step, vs * step], 1)
        pts.append(poses.unproject(i, uv, poses.depth[i][vs * step, us * step]))
    pts = np.concatenate(pts)
    lo, hi = np.percentile(pts, [2, 98], axis=0)
    return float(np.linalg.norm(hi - lo))


def fuse(poses: Poses, frames: list[Path], voxel: float | None = None, keep: float = 0.9,
         min_views: float = 2.0) -> tuple[o3d.geometry.TriangleMesh, float]:
    """TSDF-fuse the confident depth of every frame into one coloured mesh.
    Uses Open3D's tensor VoxelBlockGrid (the legacy ScalableTSDFVolume returns empty meshes
    in Open3D 0.20 wheels). Runs on CUDA when Open3D was built with it."""
    import open3d.core as o3c

    masks = conf_masks(poses, keep)
    if voxel is None:
        voxel = scene_extent(poses, masks) / 400
    dev = o3c.Device("CUDA:0") if o3c.cuda.is_available() else o3c.Device("CPU:0")
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)), voxel_size=voxel, block_resolution=16,
        block_count=200_000, device=dev)
    S, H, W = poses.depth.shape
    for i, fp in enumerate(frames):
        rgb = cv2.cvtColor(cv2.imread(str(fp)), cv2.COLOR_BGR2RGB)
        assert rgb.shape[:2] == (H, W), f"{fp} is {rgb.shape[:2]}, depth is {(H, W)}"
        d = np.ascontiguousarray(np.where(masks[i], poses.depth[i], 0), dtype=np.float32)
        if not (d > 0).any():
            continue
        dmax = float(np.percentile(d[d > 0], 99) * 1.5)
        depth = o3d.t.geometry.Image(o3c.Tensor(d)).to(dev)
        color = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(rgb, dtype=np.float32) / 255)).to(dev)
        K = o3c.Tensor(poses.intrinsic[i].astype(np.float64))
        E = o3c.Tensor(poses.ext4(i))
        coords = vbg.compute_unique_block_coordinates(depth, K, E, 1.0, dmax, 4.0)
        vbg.integrate(coords, depth, color, K, K, E, 1.0, dmax, 4.0)
    # Open3D keeps voxels with weight > threshold (strict), so subtract half a view
    mesh = vbg.extract_triangle_mesh(weight_threshold=min_views - 0.5).to_legacy()
    mesh = _drop_small_parts(mesh)
    mesh.compute_vertex_normals()
    return mesh, voxel


def _drop_small_parts(mesh: o3d.geometry.TriangleMesh, frac: float = 0.01) -> o3d.geometry.TriangleMesh:
    if len(mesh.triangles) == 0:
        return mesh
    ids, counts, _ = mesh.cluster_connected_triangles()
    ids, counts = np.asarray(ids), np.asarray(counts)
    mesh.remove_triangles_by_mask(counts[ids] < frac * counts.max())
    mesh.remove_unreferenced_vertices()
    return mesh


# ---------- checks ----------

def raycast_scene(mesh: o3d.geometry.TriangleMesh) -> o3d.t.geometry.RaycastingScene:
    """Build once, render many frames: building is the slow part for large meshes."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def render_depth(mesh: o3d.geometry.TriangleMesh | None, poses: Poses, i: int,
                 scene: o3d.t.geometry.RaycastingScene | None = None) -> np.ndarray:
    """Mesh depth (z) seen from frame i; inf where the mesh is not hit. Pass `scene` (from
    raycast_scene) to reuse one across frames."""
    S, H, W = poses.depth.shape
    if scene is None:
        scene = raycast_scene(mesh)
    rays = scene.create_rays_pinhole(
        o3d.core.Tensor(poses.intrinsic[i], o3d.core.float64),
        o3d.core.Tensor(poses.ext4(i), o3d.core.float64), W, H)
    t = scene.cast_rays(rays)["t_hit"].numpy()
    d = rays.numpy()[..., 3:]
    z_axis = poses.extrinsic[i, 2, :3]  # camera z in world coords (row 2 of R)
    return t * (d @ z_axis)


def check(mesh: o3d.geometry.TriangleMesh, poses: Poses, frames: list[Path], out_dir: Path,
          keep: float = 0.7) -> dict:
    """Overlay the mesh on every frame and compare its depth with the model's depth.
    Writes out_dir/NNN.jpg (photo | mesh overlay | depth error) and returns summary numbers."""
    out_dir.mkdir(parents=True, exist_ok=True)
    masks = conf_masks(poses, keep)
    rows = []
    for i, fp in enumerate(frames):
        photo = cv2.imread(str(fp))
        z = render_depth(mesh, poses, i)
        hit = np.isfinite(z)
        valid = hit & masks[i]
        err = np.abs(z - poses.depth[i])
        rel = err[valid] / poses.depth[i][valid]
        rows.append({"frame": i, "coverage": float(hit[masks[i]].mean()) if masks[i].any() else 0.0,
                     "median_abs_err": float(np.median(err[valid])) if valid.any() else None,
                     "median_rel_err": float(np.median(rel)) if valid.any() else None})
        zz = np.where(hit, z, 0)
        shade = np.zeros_like(photo)
        if hit.any():
            lo, hi = np.percentile(zz[hit], [2, 98])
            norm = np.clip((zz - lo) / max(hi - lo, 1e-9), 0, 1)
            shade = cv2.applyColorMap((255 * (1 - norm)).astype(np.uint8), cv2.COLORMAP_TURBO)
        overlay = np.where(hit[..., None], (0.5 * photo + 0.5 * shade).astype(np.uint8), photo)
        e = np.where(valid, np.clip(err / (0.05 * np.median(poses.depth[i])), 0, 1), 0)
        emap = cv2.applyColorMap((255 * e).astype(np.uint8), cv2.COLORMAP_INFERNO)
        emap[~valid] = 40
        cv2.imwrite(str(out_dir / f"{i:03d}.jpg"), np.hstack([photo, overlay, emap]))
    cov = [r["coverage"] for r in rows]
    rel = [r["median_rel_err"] for r in rows if r["median_rel_err"] is not None]
    summary = {"frames": len(rows), "mean_coverage": float(np.mean(cov)),
               "median_rel_depth_err": float(np.median(rel)) if rel else None,
               "metric": poses.scale != 1.0, "per_frame": rows}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def measure(poses: Poses, i: int, p1, p2, mesh: o3d.geometry.TriangleMesh | None = None) -> float:
    """Distance between two pixels of frame i, back-projected onto the mesh (or the depth map)."""
    uv = np.array([p1, p2], dtype=np.float64)
    depth = None
    if mesh is not None:
        z = render_depth(mesh, poses, i)
        depth = np.array([_bilinear(np.where(np.isfinite(z), z, 0), u, v) for u, v in uv])
        if np.any(depth <= 0):
            depth = None  # a point missed the mesh: fall back to the depth map
    a, b = poses.unproject(i, uv, depth)
    return float(np.linalg.norm(a - b))
