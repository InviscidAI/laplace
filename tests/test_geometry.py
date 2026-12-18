"""Synthetic check of stages 1c-3: known cameras look at a 0.30 x 0.20 x 0.10 m box on a table.
Depth is stored in arbitrary 'model units' (x 0.37) to test that one reference length recovers metres."""
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from real2sim import geometry as geo

W, H = 518, 392
K = np.array([[450.0, 0, W / 2], [0, 450.0, H / 2], [0, 0, 1]])
UNITS = 0.37  # model units per metre


def look_at(eye, target):
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # rows: camera axes in world
    return np.hstack([R, (-R @ eye)[:, None]])


def scene():
    table = o3d.geometry.TriangleMesh.create_box(1.2, 1.0, 0.02).translate([-0.6, -0.5, -0.02])
    box = o3d.geometry.TriangleMesh.create_box(0.30, 0.20, 0.10).translate([-0.15, -0.10, 0.0])
    return table + box


def make_run(tmp: Path):
    mesh = scene()
    rs = o3d.t.geometry.RaycastingScene()
    rs.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    exts, depths = [], []
    (tmp / "frames").mkdir()
    for k, ang in enumerate(np.linspace(0, 2 * np.pi, 24, endpoint=False)):
        eye = np.array([0.8 * np.cos(ang), 0.8 * np.sin(ang), 0.5])
        E = look_at(eye, np.array([0, 0, 0.05]))
        E4 = np.eye(4)
        E4[:3] = E
        rays = rs.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(E4), W, H)
        t = rs.cast_rays(rays)["t_hit"].numpy()
        z = t * (rays.numpy()[..., 3:] @ E[2, :3])
        z = np.where(np.isfinite(z), z, 0).astype(np.float32)
        img = np.full((H, W, 3), 120, np.uint8)
        img[z > 0] = (60 + 150 * (z[z > 0, None] / z.max())).astype(np.uint8)
        cv2.imwrite(str(tmp / "frames" / f"{k:03d}.png"), img)
        Eu = E.copy()
        Eu[:, 3] *= UNITS
        exts.append(Eu)
        depths.append(z * UNITS)
    depth = np.stack(depths)
    conf = np.where(depth > 0, 5.0, 0.0).astype(np.float32)
    return geo.Poses(np.stack(exts), np.repeat(K[None], len(exts), 0), depth, conf), mesh


def project(poses, i, X):
    E = poses.extrinsic[i]
    c = E[:, :3] @ X + E[:, 3]
    return (K @ c)[:2] / c[2]


def test_scale_fuse_measure(tmp_path):
    raw, _ = make_run(tmp_path)
    # reference: two marks 0.26 m apart on the box's top face, seen from frame 0
    a = project(raw, 0, np.array([-0.13, 0.0, 0.10]) * UNITS)
    b = project(raw, 0, np.array([0.13, 0.0, 0.10]) * UNITS)
    s = geo.scale_from_refs(raw, [f"0:{a[0]},{a[1]}:{b[0]},{b[1]}:0.26"])
    assert abs(s - 1 / UNITS) / (1 / UNITS) < 0.02

    poses = raw.scaled(s)
    frames = sorted((tmp_path / "frames").glob("*.png"))
    mesh, voxel = geo.fuse(poses, frames, voxel=0.005, keep=1.0)
    assert len(mesh.triangles) > 1000

    summary = geo.check(mesh, poses, frames, tmp_path / "check", keep=1.0)
    assert summary["mean_coverage"] > 0.9
    assert summary["median_rel_depth_err"] < 0.01

    # two marks 0.16 m apart across the top face, measured in another frame via the fused mesh
    p = project(poses, 6, np.array([0.0, -0.08, 0.10]))
    q = project(poses, 6, np.array([0.0, 0.08, 0.10]))
    d = geo.measure(poses, 6, p, q, mesh)
    assert abs(d - 0.16) < 0.01, d
