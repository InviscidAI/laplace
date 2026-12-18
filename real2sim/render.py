"""Render meshes into the real cameras (full-resolution frames) by ray casting, for comparing
a rebuilt object with the photos: silhouettes, shading, and which geometry is in front."""
from __future__ import annotations

import numpy as np
import open3d as o3d
import trimesh

from .geometry import Poses


def full_K(poses: Poses, i: int, Wf: int, Hf: int) -> np.ndarray:
    S, H, W = poses.depth.shape
    K = poses.intrinsic[i].copy()
    sx, sy = Wf / W, Hf / H
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K


def _tmesh(V, F):
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(np.asarray(V, np.float32))
    m.triangle.indices = o3d.core.Tensor(np.asarray(F, np.int32))
    return m


def cast(meshes: list[tuple[np.ndarray, np.ndarray]], K: np.ndarray, ext4: np.ndarray, W: int, H: int):
    """meshes: [(V, F)]. Returns geometry id (H,W; -1 miss), depth t (H,W), normals (H,W,3), ray dirs."""
    scene = o3d.t.geometry.RaycastingScene()
    ids = [scene.add_triangles(_tmesh(V, F)) for V, F in meshes]
    rays = scene.create_rays_pinhole(o3d.core.Tensor(K, o3d.core.float64),
                                     o3d.core.Tensor(ext4, o3d.core.float64), W, H)
    r = scene.cast_rays(rays)
    gid = r["geometry_ids"].numpy().astype(np.int64)
    gid[gid == o3d.t.geometry.RaycastingScene.INVALID_ID] = -1
    lut = {g: k for k, g in enumerate(ids)}
    gid = np.vectorize(lambda g: lut.get(g, -1))(gid) if len(ids) > 1 else np.where(gid >= 0, 0, -1)
    return gid, r["t_hit"].numpy(), r["primitive_normals"].numpy(), rays.numpy()[..., 3:]


def cast_behind(objects: list[tuple[np.ndarray, np.ndarray]], occluder: tuple[np.ndarray, np.ndarray],
                tol: float, K: np.ndarray, ext4: np.ndarray, W: int, H: int):
    """Like `cast` for `objects`, hidden where the `occluder` (a raw scan) is in front of them by more than
    `tol` (the scan's resolution): a noisy scan surface level with a model's edge (the desk under an
    object) does not clip it, a real object in front does. Returns gid over `objects` (-1 = none or
    hidden), t, normals, dirs."""
    gid, t, n, dirs = cast(objects, K, ext4, W, H)
    gs, ts, *_ = cast([occluder], K, ext4, W, H)
    gid = gid.copy()
    gid[(gs == 0) & (gid >= 0) & (ts < t - tol)] = -1
    return gid, t, n, dirs


def shade(normals: np.ndarray, dirs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Grey headlight shading, uint8 (H,W)."""
    d = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
    lam = np.abs((normals * d).sum(-1))
    img = np.where(mask, 60 + 190 * lam, 0)
    return img.astype(np.uint8)


def look_at(eye, target, up=(0, 0, 1)) -> np.ndarray:
    """4x4 camera-from-world (OpenCV: x right, y down, z forward)."""
    eye, target, up = map(lambda a: np.asarray(a, float), (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [0, 1, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    E = np.eye(4)
    E[:3, :3], E[:3, 3] = R, -R @ eye
    return E


def turntable(meshes: list[trimesh.Trimesh], colours, size: int = 360, views=((35, 30), (125, 30), (0, 89)),
              fit: list[trimesh.Trimesh] | None = None):
    """Render meshes (z up) from a few virtual views; returns one image (H, W*n, 3). The views are framed
    on `fit` (default: the meshes), so two calls with the same `fit` show their meshes at the same place."""
    allv = np.vstack([m.vertices for m in (fit or meshes)])
    c = (allv.max(0) + allv.min(0)) / 2
    rad = np.linalg.norm(allv.max(0) - allv.min(0)) / 2 + 1e-3
    f = size / 2 / np.tan(np.radians(20))
    K = np.array([[f, 0, size / 2 - 0.5], [0, f, size / 2 - 0.5], [0, 0, 1]])
    tiles = []
    for az, el in views:
        a, e = np.radians(az), np.radians(el)
        eye = c + 2.9 * rad * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        E = look_at(eye, c, up=(0, 0, 1) if el < 80 else (1, 0, 0))
        gid, t, n, d = cast([(m.vertices, m.faces) for m in meshes], K, E, size, size)
        img = np.full((size, size, 3), 255, np.uint8)
        g = shade(n, d, gid >= 0).astype(float) / 255
        for k, col in enumerate(colours):
            sel = gid == k
            img[sel] = (g[sel, None] * np.array(col)).astype(np.uint8)
        tiles.append(img)
    return np.hstack(tiles)


FEATURE_DEG = 30.0  # an edge between faces meeting at more than this is drawn as a model edge


def draw_edges(img: np.ndarray, mesh: trimesh.Trimesh, K: np.ndarray, ext4: np.ndarray, colour, thick: int = 2,
               occluder: tuple[np.ndarray, np.ndarray] | None = None, tol: float = 0.0) -> np.ndarray:
    """Draw the mesh's visible edges into img (in place): its creases (faces meeting at > FEATURE_DEG), open
    boundaries and outline as seen from this camera. Edges hidden by the mesh itself, or by `occluder` by
    more than `tol`, are left out."""
    import cv2
    H, W = img.shape[:2]
    V, F = mesh.vertices, mesh.faces
    Rinv = np.linalg.inv(ext4)
    cam = Rinv[:3, 3]
    adj, ang = mesh.face_adjacency, mesh.face_adjacency_angles
    facing = ((V[F].mean(1) - cam) * mesh.face_normals).sum(1) < 0
    sel = (ang > np.radians(FEATURE_DEG)) | (facing[adj[:, 0]] != facing[adj[:, 1]])
    edges = mesh.face_adjacency_edges[sel]
    counts = np.bincount(mesh.edges_unique_inverse, minlength=len(mesh.edges_unique))
    edges = np.vstack([edges, mesh.edges_unique[counts == 1]])
    if not len(edges):
        return img
    meshes = [(V, F)] + ([occluder] if occluder is not None else [])
    gid, t, _, dirs = cast(meshes, K, ext4, W, H)
    depth = np.where(gid >= 0, t * np.linalg.norm(dirs, axis=-1), np.inf)
    if occluder is not None:  # the occluder hides an edge only where it is in front by more than tol
        gm, tm, _, _ = cast([(V, F)], K, ext4, W, H)
        dm = np.where(gm >= 0, tm * np.linalg.norm(dirs, axis=-1), np.inf)
        depth = np.where(depth < dm - tol, depth, dm)
    eps = 0.002 + 0.01 * np.linalg.norm(V.max(0) - V.min(0))
    n = 16
    s = np.linspace(0, 1, n + 1)
    P = V[edges[:, 0], None] * (1 - s[None, :, None]) + V[edges[:, 1], None] * s[None, :, None]  # (E, n+1, 3)
    c = P @ ext4[:3, :3].T + ext4[:3, 3]
    uv = (c @ K.T)[..., :2] / np.maximum(c[..., 2:], 1e-6)
    dist = np.linalg.norm(P - cam, axis=-1)
    ui, vi = np.round(uv[..., 0]).astype(int), np.round(uv[..., 1]).astype(int)
    inside = (c[..., 2] > 0) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    vis = np.zeros_like(inside)
    vis[inside] = dist[inside] <= depth[vi[inside], ui[inside]] + eps
    for e in range(len(edges)):
        for k in range(n):
            if vis[e, k] and vis[e, k + 1]:
                cv2.line(img, (int(uv[e, k, 0]), int(uv[e, k, 1])), (int(uv[e, k + 1, 0]), int(uv[e, k + 1, 1])),
                         colour, thick, cv2.LINE_AA)
    return img


ISO_EL = np.degrees(np.arctan(1 / np.sqrt(2)))  # 35.26 deg: the isometric elevation
# (label, azimuth from "front" counter-clockwise seen from above, elevation)
ISO_VIEWS = (("front-left, from above", 45, ISO_EL), ("front-right, from above", -45, ISO_EL),
             ("back-left, from above", 135, ISO_EL), ("back-right, from above", -135, ISO_EL),
             ("front-left, from below", 45, -ISO_EL), ("front-right, from below", -45, -ISO_EL))


def iso_cameras(fit: list[trimesh.Trimesh], front: np.ndarray, size: int = 300):
    """The six isometric cameras (near-orthographic), framed on `fit`: [(label, K, camera-from-world)]."""
    allv = np.vstack([m.vertices for m in fit])
    c = (allv.max(0) + allv.min(0)) / 2
    rad = np.linalg.norm(allv.max(0) - allv.min(0)) / 2 + 1e-3
    fov = 6.0  # narrow, so the view is close to orthographic
    dist = rad / np.sin(np.radians(fov / 2)) * 1.05
    f = size / 2 / np.tan(np.radians(fov / 2))
    K = np.array([[f, 0, size / 2 - 0.5], [0, f, size / 2 - 0.5], [0, 0, 1]])
    a0 = np.arctan2(front[1], front[0])
    cams = []
    for label, az, el in ISO_VIEWS:
        a, e = a0 + np.radians(az), np.radians(el)
        eye = c + dist * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        cams.append((label, K, look_at(eye, c)))
    return cams


def iso_views(scan: trimesh.Trimesh, model: trimesh.Trimesh | None, front: np.ndarray, size: int = 300,
              face_id: np.ndarray | None = None):
    """Six isometric views, each [scan in grey | model in orange with its lines], both framed the same.
    `front` is the horizontal direction toward the side the video was filmed from. With `face_id` (the CAD
    face of each triangle) the model's lines are drawn as CAD software draws them (cad_lines); without it,
    the mesh's visible creases and outline."""
    import cv2
    cams = iso_cameras([scan] + ([model] if model is not None else []), front, size)
    tiles = []
    for k, (label, K, E) in enumerate(cams):
        panels = []
        for m, col in ((scan, (170, 170, 170)), (model, (60, 140, 255))):
            img = np.full((size, size, 3), 255, np.uint8)
            if m is not None:
                gid, t, nrm, d = cast([(m.vertices, m.faces)], K, E, size, size)
                g = shade(nrm, d, gid >= 0).astype(float) / 255
                img[gid == 0] = (g[gid == 0, None] * np.array(col)).astype(np.uint8)
                if m is model:
                    if face_id is not None:
                        blend_lines(img, cad_lines(m, face_id, K, E, size, size), (20, 20, 20))
                    else:
                        draw_edges(img, m, K, E, (20, 20, 20), 1)
            panels.append(img)
        tile = np.hstack([panels[0], np.full((size, 6, 3), 255, np.uint8), panels[1]])
        head = np.full((34, tile.shape[1], 3), 255, np.uint8)
        cv2.putText(head, f"{k + 1}. {label}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        tiles.append(np.vstack([head, tile]))
    gap = lambda h: np.full((h, 16, 3), 255, np.uint8)
    rows = [np.hstack([tiles[j], gap(tiles[j].shape[0]), tiles[j + 1], gap(tiles[j].shape[0]), tiles[j + 2]])
            for j in (0, 3)]
    return np.vstack([rows[0], np.full((16, rows[0].shape[1], 3), 255, np.uint8), rows[1]])


def cad_lines(mesh: trimesh.Trimesh, face_id: np.ndarray, K: np.ndarray, ext4: np.ndarray, W: int, H: int,
              ss: int = 2) -> np.ndarray:
    """How CAD software draws a solid, from its tessellation: a line wherever neighbouring pixels show different
    CAD faces (`face_id`, one per triangle) or the solid meets the background. Only the solid itself hides
    lines. Rendered at `ss` times the resolution for smooth lines. Returns line opacity (H, W) in 0..1."""
    import cv2
    Ks = np.diag([ss, ss, 1.0]) @ K
    Ks[0, 2], Ks[1, 2] = (K[0, 2] + 0.5) * ss - 0.5, (K[1, 2] + 0.5) * ss - 0.5
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(_tmesh(mesh.vertices, mesh.faces))
    rays = scene.create_rays_pinhole(o3d.core.Tensor(Ks, o3d.core.float64), o3d.core.Tensor(ext4, o3d.core.float64),
                                     W * ss, H * ss)
    prim = scene.cast_rays(rays)["primitive_ids"].numpy().astype(np.int64)
    lab = np.where(prim != o3d.t.geometry.RaycastingScene.INVALID_ID, face_id[np.clip(prim, 0, len(face_id) - 1)], -1)
    e = np.zeros(lab.shape, bool)
    e[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    e[:-1, :] |= lab[:-1, :] != lab[1:, :]
    e = cv2.dilate(e.astype(np.uint8), np.ones((ss + 1, ss + 1), np.uint8))
    return cv2.resize(e.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)


def blend_lines(img: np.ndarray, alpha: np.ndarray, colour) -> np.ndarray:
    """Paint lines of opacity `alpha` into img (in place)."""
    a = np.clip(alpha * 1.5, 0, 1)[..., None]
    img[:] = (img * (1 - a) + np.array(colour, float) * a).astype(np.uint8)
    return img
