"""Stage 4a: find the objects, mask them in every frame, and label the reference mesh.

1. Inventory: Claude looks at ~10 frames spread over the video and lists every distinct object.
2. Boxes: Claude boxes each listed object in each of the frames it is visible in.
3. Masks: SAM 2 (video predictor, on Modal) turns the boxes into masks, tracked across frames.
4. Lift: each reference-mesh vertex votes, over the frames that see it, for the mask it falls in;
   each object is cut out of the reference mesh. The ground plane (the large horizontal surface
   the scene stands on: a desk or bench top, or the floor; it gives support and gravity) is
   fitted to what is left.
"""
from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import open3d as o3d
from pydantic import BaseModel, Field

from . import llm, spec
from .geometry import Poses, raycast_scene, render_depth

SHAPES = Literal["box", "cylinder", "thin_slab", "rod", "organic", "compound"]


class Item(BaseModel):
    name: str = Field(description="unique snake_case id, e.g. 'mouse', 'blue_tumbler'")
    description: str = Field(description="enough to tell it apart from everything else: colour, position, what it touches")
    shape: SHAPES = Field(description="closest simple shape: box, cylinder, thin_slab (paper, mat, notebook), "
                                      "rod (pencil, chopstick), organic (plush toy), compound (several parts)")
    rigid: bool
    approx_size_cm: str = Field(description="rough L x W x H guess, e.g. '30 x 12 x 3'")


class Inventory(BaseModel):
    objects: list[Item]


INVENTORY_PROMPT = """These {n} images are frames (numbered in order) from one phone video walking around a scene.
List every distinct physical object in the scene that a robot could see or touch: everything standing
on the ground and everything on top of those, including flat and small things. The ground is the
large horizontal surface the scene stands on: the floor if the video shows a room, or the table, desk or
bench top if the video only shows that surface. Do not list the ground itself, walls, ceiling, doors and
windows built into walls, screen contents, or cables. List each physical object once even if it appears
in many frames; if two identical objects are present list both with distinct names. Separate objects
that merely touch (one object resting on another is two objects); an object with its own stand or legs
is one object."""


class Box(BaseModel):
    name: str
    visible: bool
    fraction_visible: float = Field(description="0-1, how much of the object is inside the image and unoccluded")
    x1: float
    y1: float
    x2: float
    y2: float


class Boxes(BaseModel):
    boxes: list[Box]


BOX_PROMPT = """This image ({w} x {h} px) is one frame of a phone video of a scene. Below is the list of
objects in the scene. For EACH object say whether any part of it is visible in this image. If it is,
give a tight bounding box around the visible part of that object only, in absolute pixel coordinates
of this image (x right, y down; x1,y1 top-left, x2,y2 bottom-right). If it is not visible, set visible
false and the box to 0. Return one entry per listed object, using the given names.

{listing}"""


def inventory(run_dir: Path, k: int = 10) -> list[Item]:
    frames = sorted((run_dir / "frames_full").glob("*.jpg"))
    idx = np.linspace(0, len(frames) - 1, k).round().astype(int)
    content = []
    for n, i in enumerate(idx):
        block, _, _ = llm.image_block(frames[i])
        content += [{"type": "text", "text": f"Frame {n + 1}:"}, block]
    content.append({"type": "text", "text": INVENTORY_PROMPT.format(n=len(idx))})
    out = llm.parse(content, Inventory, effort="high")
    items, seen = [], set()
    for it in out.objects if out else []:
        if it.name not in seen:
            seen.add(it.name)
            items.append(it)
    return items


class Rest(BaseModel):
    name: str
    rests_on: str = Field(description="'ground', or the name of the listed object whose top carries most of its weight")


class Rests(BaseModel):
    objects: list[Rest]


def supports(run_dir: Path, items: list[Item], k: int = 10) -> dict:
    """{name: 'ground' or the name of the object it rests on}, from Claude looking at the frames."""
    frames = sorted((run_dir / "frames_full").glob("*.jpg"))
    idx = np.linspace(0, len(frames) - 1, k).round().astype(int)
    content = []
    for n, i in enumerate(idx):
        content += [{"type": "text", "text": f"Frame {n + 1}:"}, llm.image_block(frames[i])[0]]
    listing = "\n".join(f"- {it.name}: {it.description}" for it in items)
    content.append({"type": "text", "text": "For each object below, say what it rests on: 'ground' if it stands "
                    "or lies on the ground itself (including via its own stand or legs), otherwise the name of the "
                    "listed object directly under it that carries most of its weight. The ground is the large "
                    "horizontal surface the scene stands on: the floor in a room, or the table, desk or bench top "
                    f"if the video only shows that surface.\n{listing}"})
    out = llm.parse(content, Rests, effort="high")
    names = {it.name for it in items}
    res = {r.name: (r.rests_on if r.rests_on in names and r.rests_on != r.name else GROUND)
           for r in (out.objects if out else []) if r.name in names}
    return {it.name: res.get(it.name, GROUND) for it in items}


GROUND = "ground"


def load_supports_json(run_dir: Path) -> dict:
    """segment/supports.json; runs made before the rename say 'desk' for the ground."""
    sp = json.loads((run_dir / "segment" / "supports.json").read_text())
    return {k: (GROUND if v == "desk" else v) for k, v in sp.items()}


def boxes(run_dir: Path, items: list[Item], workers: int = 10) -> dict:
    """{frame index: {name: [x1,y1,x2,y2] in full-res pixels}} for objects visible in that frame."""
    frames = sorted((run_dir / "frames_full").glob("*.jpg"))
    listing = "\n".join(f"- {it.name}: {it.description}" for it in items)
    names = {it.name for it in items}

    def one(i):
        block, (w, h), f = llm.image_block(frames[i])
        out = llm.parse([block, {"type": "text", "text": BOX_PROMPT.format(w=w, h=h, listing=listing)}],
                        Boxes, effort="high")
        res = {}
        for b in out.boxes if out else []:
            if b.visible and b.name in names and b.x2 - b.x1 > 3 and b.y2 - b.y1 > 3:
                res[b.name] = [b.x1 * f, b.y1 * f, b.x2 * f, b.y2 * f, b.fraction_visible]
        return i, res

    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, range(len(frames))))


def masks(run_dir: Path, items: list[Item], bx: dict) -> np.ndarray:
    """(S, H, W) int16 label image at full resolution: -1 none, k = items[k]."""
    import modal
    frames = sorted((run_dir / "frames_full").glob("*.jpg"))
    prompts = {}
    for i, d in bx.items():
        for name, b in d.items():
            k = [it.name for it in items].index(name)
            prompts.setdefault(k, {})[int(i)] = b[:4]
    fn = modal.Function.from_name("real2sim", "sam2_masks")
    return np.load(io.BytesIO(fn.remote([f.read_bytes() for f in frames], prompts)))["lab"]


def lift(mesh: o3d.geometry.TriangleMesh, poses: Poses, lab: np.ndarray, n_items: int, min_votes: int = 2):
    """Per-vertex label (-1 = background) by voting over the frames that see each vertex.
    A vertex is seen from a camera if the ray from the camera to it first hits the mesh within the
    reconstruction's resolution of the vertex. Its label is the object that a strict majority of
    those views put it in, seen in at least two views (one view cannot place a point in depth)."""
    V = np.asarray(mesh.vertices)
    Tm = np.asarray(mesh.triangles)
    res = float(np.median(np.linalg.norm(V[Tm[:, [1, 2, 0]]] - V[Tm], axis=2)))
    S, H, W = poses.depth.shape
    Hf, Wf = lab.shape[1:]
    votes = np.zeros((len(V), n_items + 1), np.int32)  # last column: seen, no object
    scene = raycast_scene(mesh)
    for i in range(S):
        R, t = poses.extrinsic[i, :, :3], poses.extrinsic[i, :, 3]
        cam = V @ R.T + t
        z = cam[:, 2]
        K = poses.intrinsic[i]
        u = K[0, 0] * cam[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        v = K[1, 1] * cam[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        inside = np.where((z > 0) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1))[0]
        C = -R.T @ t
        d = V[inside] - C
        dist = np.linalg.norm(d, axis=1)
        rays = np.c_[np.tile(C, (len(inside), 1)), d / dist[:, None]].astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        idx = inside[np.abs(hit - dist) < res]
        uf = np.clip((u[idx] + 0.5) * Wf / W - 0.5, 0, Wf - 1).round().astype(int)
        vf = np.clip((v[idx] + 0.5) * Hf / H - 0.5, 0, Hf - 1).round().astype(int)
        l = lab[i][vf, uf]
        l = np.where(l < 0, n_items, l)
        np.add.at(votes, (idx, l), 1)
    seen = votes.sum(1)
    obj = votes[:, :n_items]
    best = obj.argmax(1)
    bv = obj[np.arange(len(V)), best]
    label = np.where((bv >= min_votes) & (2 * bv > seen), best, -1)
    return label, votes


def cut(mesh: o3d.geometry.TriangleMesh, label: np.ndarray, k: int):
    """Triangles whose three vertices carry label k; connected pieces smaller than the accuracy
    target in every direction are dropped as mislabelled specks."""
    T = np.asarray(mesh.triangles)
    keep = (label[T] == k).all(1)
    if not keep.any():
        return None
    sub = o3d.geometry.TriangleMesh(mesh)
    sub.remove_triangles_by_mask(~keep)
    sub.remove_unreferenced_vertices()
    cl, n, _ = sub.cluster_connected_triangles()
    cl = np.asarray(cl)
    V, F = np.asarray(sub.vertices), np.asarray(sub.triangles)
    small = np.zeros(len(n), bool)
    for c in range(len(n)):
        P = V[F[cl == c]].reshape(-1, 3)
        small[c] = np.ptp(P, axis=0).max() < spec.ACCURACY_M
    if small.all():
        return None
    sub.remove_triangles_by_mask(small[cl])
    sub.remove_unreferenced_vertices()
    return sub


def up_vector(poses: Poses) -> np.ndarray:
    """World 'up' from the phone being held upright: mean of the cameras' -y axes."""
    ups = -poses.extrinsic[:, 1, :3]  # row 1 of R = camera y axis in world coords
    u = ups.mean(0)
    return u / np.linalg.norm(u)


def desk_plane(mesh: o3d.geometry.TriangleMesh, label: np.ndarray, up: np.ndarray):
    """The ground: the largest plane among background vertices that is more horizontal than
    vertical (normal within 45 degrees of the cameras' up). RANSAC inlier distance = the
    reconstruction's resolution. Returns (n, d) with n.x + d = 0, n up."""
    Vall, Tm = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    res = float(np.median(np.linalg.norm(Vall[Tm[:, [1, 2, 0]]] - Vall[Tm], axis=2)))
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Vall[label < 0]))
    best = None
    rest = pc
    while len(rest.points) >= 3 and (best is None or len(rest.points) > best[2]):
        (a, b, c, d), inl = rest.segment_plane(res, 3, 2000)  # iterations: search effort, not a tolerance
        n = np.array([a, b, c])
        if n @ up < 0:
            n, d = -n, -d
        if n @ up > np.cos(np.radians(45)) and (best is None or len(inl) > best[2]):
            best = (n, d, len(inl))
        rest = rest.select_by_index(inl, invert=True)
    if best is None:
        raise RuntimeError("no horizontal plane found")
    return best[0], float(best[1])


def run(run_dir: Path, items_file: str = "objects.json") -> dict:
    """Writes segment/ : objects.json, boxes.json, labels.npz, mesh cut-outs obj_<name>.ply."""
    out = run_dir / "segment"
    out.mkdir(exist_ok=True)
    u0 = dict(llm.usage)
    if (out / items_file).exists():
        items = [Item(**d) for d in json.loads((out / items_file).read_text())]
    else:
        items = inventory(run_dir)
        (out / items_file).write_text(json.dumps([it.model_dump() for it in items], indent=1))
    if (out / "boxes.json").exists():
        bx = {int(k): v for k, v in json.loads((out / "boxes.json").read_text()).items()}
    else:
        bx = boxes(run_dir, items)
        (out / "boxes.json").write_text(json.dumps(bx, indent=1))
    claude = {k: llm.usage[k] - u0[k] for k in u0}
    if (out / "masks.npz").exists():
        lab = np.load(out / "masks.npz")["lab"]
    else:
        lab = masks(run_dir, items, bx)
        np.savez_compressed(out / "masks.npz", lab=lab)
    poses = Poses.load(run_dir / "poses.npz")
    mesh = o3d.io.read_triangle_mesh(str(run_dir / "reference.ply"))
    label, votes = lift(mesh, poses, lab, len(items))
    up = up_vector(poses)
    n, d = desk_plane(mesh, label, up)
    np.savez_compressed(out / "labels.npz", label=label, votes=votes, up=up, plane_n=n, plane_d=d)
    found = {}
    for k, it in enumerate(items):
        sub = cut(mesh, label, k)
        if sub is None or len(sub.triangles) == 0:
            found[it.name] = {"found": False}
            continue
        o3d.io.write_triangle_mesh(str(out / f"obj_{it.name}.ply"), sub)
        found[it.name] = {"found": True, "triangles": len(sub.triangles),
                          "frames_boxed": sum(it.name in bx.get(i, {}) for i in bx)}
    report = {"objects": found, "plane": {"n": n.tolist(), "d": d}, "up": up.tolist(),
              "claude": {**claude, "usd": llm.cost(claude)}}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report
