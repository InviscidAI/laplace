"""Phone video -> one 3D model per object, by a planner agent.

The planner (PLANNER) gets only a working folder with the video in it, and these tools:
  shell(command)            run a command in the working folder
  scan(frames_dir)          frames -> metric scene mesh + cameras (VGGT poses, MoGe-2 scale, fusion)
  segment(name, frame, box) SAM 2 from one box, tracked through the frames, cut out of the scan
  cad(name, instructions)   a writer subagent writes a parametric build123d program; the harness fits its
                            parameters to the object's outlines in every frame (paramfit.py)
  scan_mesh(name)           the object's own scan cut, closed into a solid, no LLM
  render(frame)             a scanned frame, and every finished model drawn into it

The writer (CHEAP) sees the planner's instructions, the frames showing the object with its mask and the
object's scan. Its tool fit(code) returns the fitted values, the outline overlap, the gap to the scan points
and a sheet; it may change the structure and fit again (capped), and ends with done(summary). A separate
reviewer (review.REVIEWER) then decides keep or rebuild; on rebuild a STRONG writer goes again with the reviewer's
problems, and the reviewer picks the better of the two.

Working folder layout: scan/ (frames, cameras, scene.ply), segments/<name>.*, builds/<name>/, models/<name>.ply
(the kept model of each object, in scene coordinates).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import open3d as o3d
import trimesh

from . import geometry as geo
from . import gem, llm, render, review, segment
from .scale_objects import resized_size

# any Claude or Gemini model id; Gemini ids run through gem.loop
PLANNER = "gemini-4-neon"
CHEAP = "gemini-4-hydrogen"
STRONG = "gemini-4-neon"
BUILDER_RUNS = 10  # cap on fit() calls per writer, so a stuck writer ends
N_VIEWS = 6  # frames on a builder's sheet

_log_lock = threading.Lock()


# ---------------------------------------------------------------- agent loop

def loop(model: str, system: str, content: list, tools: list[dict], handle, effort: str = "high",
         log=None, who: str = "", cache_ttl: str = "5m") -> list:
    """A tool-use conversation until the model stops calling tools or a handler returns stop=True.
    handle(name, input) -> (content blocks, stop). Tool calls of one turn run in parallel."""
    if model.startswith("gemini"):
        return gem.loop(model, system, content, tools, handle, effort=effort, log=log, who=who)
    msgs = [{"role": "user", "content": content}]
    while True:
        kw = {"system": system} if system else {}
        with llm.client().messages.stream(
                model=model, max_tokens=32000, tools=tools, messages=msgs, **kw,
                thinking={"type": "adaptive"}, output_config={"effort": effort},
                extra_body={"cache_control": {"type": "ephemeral", "ttl": cache_ttl}}) as s:
            resp = s.get_final_message()
        llm.record(resp, model, who)
        msgs.append({"role": "assistant", "content": resp.content})
        uses = [b for b in resp.content if b.type == "tool_use"]
        if log:
            for b in resp.content:
                if b.type == "text" and b.text.strip():
                    log({"model": model, "text": b.text})
        if resp.stop_reason != "tool_use" or not uses:
            return msgs

        def one(u):
            if log:
                log({"model": model, "tool": u.name, "input": u.input})
            try:
                return handle(u.name, u.input)
            except Exception as e:  # noqa: BLE001  (the error goes back to the model)
                return [{"type": "text", "text": f"tool error: {type(e).__name__}: {e}"}], False

        with ThreadPoolExecutor(len(uses)) as ex:
            out = list(ex.map(one, uses))
        msgs.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": u.id, "content": c} for u, (c, _) in zip(uses, out)]})
        if any(stop for _, stop in out):
            return msgs


def text(s: str) -> dict:
    return {"type": "text", "text": s}


def image(img: np.ndarray) -> dict:
    return llm.image_block(img)[0]


# ---------------------------------------------------------------- the scan

class Scan:
    """The scene in scene coordinates: z up (normal of the largest horizontal plane), z = 0 on it."""

    def __init__(self, work: Path):
        d = work / "scan"
        self.mesh = o3d.io.read_triangle_mesh(str(d / "scene.ply"))
        self.V, self.F = np.asarray(self.mesh.vertices), np.asarray(self.mesh.triangles)
        self.poses = geo.Poses.load(d / "cameras.npz")
        self.frames = sorted((d / "frames_full").glob("*.jpg"))
        self.H, self.W = cv2.imread(str(self.frames[0])).shape[:2]
        self.res = float(np.median(np.linalg.norm(self.V[self.F[:, [1, 2, 0]]] - self.V[self.F], axis=2)))

    def photo(self, i: int) -> np.ndarray:
        return cv2.imread(str(self.frames[i]))

    def K(self, i: int) -> np.ndarray:
        return render.full_K(self.poses, i, self.W, self.H)

    def project(self, i: int, P: np.ndarray) -> np.ndarray:
        E = self.poses.ext4(i)
        c = P @ E[:3, :3].T + E[:3, 3]
        uv = c @ self.K(i).T
        return uv[:, :2] / np.maximum(uv[:, 2:], 1e-6)


def do_scan(work: Path, frames_dir: str) -> str:
    from . import cli
    from . import frames as frames_mod
    src = (work / frames_dir).resolve()
    d = work / "scan"
    if d.exists():
        shutil.rmtree(d)
    n = sum(1 for p in src.iterdir() if p.suffix.lower() in frames_mod.IMAGE_EXTS)
    frames_mod.run(src, d, n=n)
    cli.cmd_poses(SimpleNamespace(run=str(d), model="facebook/VGGT-1B"))
    cli.cmd_scale(SimpleNamespace(run=str(d), ref=None, no_objects=True, object_frames=8, min_object_weight=1.0))
    cli.cmd_fuse(SimpleNamespace(run=str(d), voxel=None, keep=0.9))
    poses = geo.Poses.load(d / "poses.npz")
    mesh = o3d.io.read_triangle_mesh(str(d / "reference.ply"))
    V = np.asarray(mesh.vertices)
    up = segment.up_vector(poses)
    nrm, off = segment.desk_plane(mesh, np.full(len(V), -1), up)
    x = poses.extrinsic[0, 0, :3] - (poses.extrinsic[0, 0, :3] @ nrm) * nrm  # first camera's x, levelled
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(nrm, x), nrm])
    c = V.mean(0)
    o = c - (nrm @ c + off) * nrm
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ o
    mesh.transform(T)
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(d / "scene.ply"), mesh)
    ext = np.stack([(poses.ext4(i) @ np.linalg.inv(T))[:3] for i in range(len(poses.extrinsic))])
    geo.Poses(ext, poses.intrinsic, poses.depth, poses.depth_conf, poses.scale).save(d / "cameras.npz")
    np.save(d / "scene_from_world.npy", T)
    sc = Scan(work)
    lo, hi = sc.V.min(0), sc.V.max(0)
    scale = json.loads((d / "scale.json").read_text())
    return (f"Scanned {len(sc.frames)} frames ({sc.W}x{sc.H} px), numbered 0-{len(sc.frames) - 1} in the order "
            f"of the files in {frames_dir}.\n"
            f"Scene coordinates are metres; z is up (normal of the largest horizontal plane in the scan) and "
            f"z = 0 is that plane. Scale from {scale['used']}.\n"
            f"Scene mesh: {len(sc.V)} vertices, resolution {1000 * sc.res:.1f} mm; extent x {lo[0]:.3f}..{hi[0]:.3f}, "
            f"y {lo[1]:.3f}..{hi[1]:.3f}, z {lo[2]:.3f}..{hi[2]:.3f}.\n"
            f"Files: scan/scene.ply, scan/cameras.npz (extrinsic world-to-camera 3x4 per frame, intrinsic for the "
            f"depth maps' size), scan/frames_full/NNN.jpg.")


def grid_mesh(P: np.ndarray, ok: np.ndarray, max_jump: float = 0.05):
    """Triangles between neighbouring pixels of a depth map's points P (h, w, 3), skipping invalid pixels and
    depth jumps of more than max_jump (relative), so separate surfaces are not joined. Returns the mesh and,
    per vertex, its pixel index (row * w + col)."""
    h, w = ok.shape
    z = P[..., 2]
    idx = np.arange(h * w).reshape(h, w)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    zf, okf = z.ravel(), ok.ravel()

    def good(*q):
        g = np.logical_and.reduce([okf[x] for x in q])
        zs = np.stack([zf[x] for x in q])
        return g & ((zs.max(0) - zs.min(0)) <= max_jump * zs.min(0))
    t1, t2 = np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)
    F = np.vstack([t1[good(*t1.T)], t2[good(*t2.T)]])
    used = np.unique(F)
    remap = np.full(h * w, -1)
    remap[used] = np.arange(len(used))
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(P.reshape(-1, 3)[used]),
                                     o3d.utility.Vector3iVector(remap[F]))
    return mesh, used


def do_scan_fixed(work: Path, frames_dir: str, up: list[float] | None = None, mesh_frame: int | None = None) -> str:
    """A fixed camera: MoGe-2 metric depth and camera intrinsics per frame (one camera for all frames: the median
    of the per-frame estimates), the scene mesh from one frame's depth, levelled so that z is up. Up is given in
    camera axes (x right, y down, z forward); the ground is the largest plane within 45 degrees of it, if any."""
    import io

    import modal
    from . import frames as frames_mod
    src = (work / frames_dir).resolve()
    d = work / "scan"
    if d.exists():
        shutil.rmtree(d)
    (d / "frames_full").mkdir(parents=True)
    paths = sorted(p for p in src.iterdir() if p.suffix.lower() in frames_mod.IMAGE_EXTS)
    for i, p in enumerate(paths):
        cv2.imwrite(str(d / "frames_full" / f"{i:03d}.jpg"), cv2.imread(str(p)), [cv2.IMWRITE_JPEG_QUALITY, 95])
    full = sorted((d / "frames_full").glob("*.jpg"))
    H, W = cv2.imread(str(full[0])).shape[:2]
    w, h = W // 2, H // 2  # depth maps at half resolution
    z = np.load(io.BytesIO(modal.Function.from_name("real2sim", "moge_depth").remote(
        [p.read_bytes() for p in full], (w, h))))
    depth, ok = z["depth"].astype(np.float32), z["mask"]
    Kn = np.median(z["intrinsics"], axis=0)  # normalised: fx/W, fy/H, cx/W, cy/H
    K = np.array([[Kn[0, 0] * w, 0, Kn[0, 2] * w - 0.5], [0, Kn[1, 1] * h, Kn[1, 2] * h - 0.5], [0, 0, 1]])
    k = len(full) - 1 if mesh_frame is None else int(mesh_frame)
    vv, uu = np.mgrid[0:h, 0:w]
    Pc = np.stack([(uu - K[0, 2]) / K[0, 0] * depth[k], (vv - K[1, 2]) / K[1, 1] * depth[k], depth[k]], -1)
    mesh, pix = grid_mesh(Pc, ok[k] & (depth[k] > 0))
    upc = np.asarray(up if up is not None else [0, -1, 0], float)
    upc /= np.linalg.norm(upc)
    try:
        nrm, off = segment.desk_plane(mesh, np.full(len(mesh.vertices), -1), upc)
        plane = True
    except RuntimeError:
        nrm, off, plane = upc, -float(np.percentile(np.asarray(mesh.vertices) @ upc, 1)), False
    x = np.array([1.0, 0, 0]) - nrm[0] * nrm  # the camera's x, levelled
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(nrm, x), nrm])
    V = np.asarray(mesh.vertices)
    c = V.mean(0)
    o = c - (nrm @ c + off) * nrm
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ o  # scene from camera
    mesh.transform(T)
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(d / "scene.ply"), mesh)
    S = len(full)
    E = np.linalg.inv(T)[:3]  # camera from scene, the same for every frame
    geo.Poses(np.repeat(E[None], S, 0), np.repeat(K[None], S, 0), depth, ok.astype(np.float32)).save(d / "cameras.npz")
    np.save(d / "mesh_pixels.npy", pix)
    (d / "meta.json").write_text(json.dumps({"fixed_camera": True, "mesh_frame": k, "up_camera": upc.tolist(),
                                             "ground_plane_found": plane, "depth_size": [w, h]}))
    sc = Scan(work)
    lo, hi = sc.V.min(0), sc.V.max(0)
    cam = -R @ o
    return (f"Fixed camera: {S} frames ({W}x{H} px), numbered 0-{S - 1} in the order of the files in {frames_dir}. "
            f"Camera from MoGe-2: fx {K[0, 0] * W / w:.1f}, fy {K[1, 1] * H / h:.1f} px at full resolution.\n"
            f"Scene coordinates are metres; z is up. "
            + (f"z = 0 is the largest plane within 45 degrees of the up you gave ({upc.round(3).tolist()} in camera "
               "axes: x right, y down, z forward)." if plane else
               f"No plane was found within 45 degrees of the up you gave ({upc.round(3).tolist()} in camera axes: "
               "x right, y down, z forward), so z is that direction and z = 0 is near the lowest points seen.")
            + f"\nThe camera is at {cam.round(3).tolist()} in scene coordinates.\n"
            f"Scene mesh: from frame {k}'s depth (objects are where they are in that frame); {len(sc.V)} vertices; "
            f"extent x {lo[0]:.3f}..{hi[0]:.3f}, y {lo[1]:.3f}..{hi[1]:.3f}, z {lo[2]:.3f}..{hi[2]:.3f}.\n"
            f"Files: scan/scene.ply, scan/cameras.npz (per frame: extrinsic world-to-camera 3x4, all the same; "
            f"intrinsic for the {w}x{h} depth maps; depth: metric depth per frame, MoGe-2, (S, {h}, {w}); "
            f"depth_conf: 1 where the depth is valid), scan/frames_full/NNN.jpg, scan/meta.json.")


# ---------------------------------------------------------------- render (planner)

def outline(img, mask, colour, thick=2):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, colour, thick)


def draw_models(sc: Scan, i: int, meshes: dict[str, trimesh.Trimesh]) -> np.ndarray:
    img = sc.photo(i)
    if not meshes:
        return img
    names = list(meshes)
    gid, t, nrm, dirs = render.cast([(meshes[n].vertices, meshes[n].faces) for n in names], sc.K(i),
                                    sc.poses.ext4(i), sc.W, sc.H)
    hit = gid >= 0
    g = render.shade(nrm, dirs, hit)
    img[hit] = (0.4 * img[hit] + 0.6 * g[hit, None]).astype(np.uint8)
    rng = np.random.default_rng(0)
    for j, n in enumerate(names):
        col = tuple(int(c) for c in rng.integers(60, 255, 3))
        m = gid == j
        outline(img, m, col)
        if m.any():
            ys, xs = np.where(m)
            cv2.putText(img, n, (int(xs.min()), max(15, int(ys.min()) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    return img


def models(work: Path) -> dict[str, trimesh.Trimesh]:
    return {p.stem: trimesh.load(p, force="mesh") for p in sorted((work / "models").glob("*.ply"))}


def do_render(work: Path, frame: int):
    sc = Scan(work)
    ms = models(work)
    photo = sc.photo(frame)
    w, h = resized_size(sc.W, sc.H)
    out = [text(f"Frame {frame}, shown at {w}x{h} px (boxes for segment use these pixels):"), image(photo)]
    if ms:
        out += [text(f"The same frame with the finished models drawn in: {', '.join(ms)}"),
                image(draw_models(sc, frame, ms))]
    return out


# ---------------------------------------------------------------- segment

def do_segment(work: Path, name: str, frame: int, box: list[float]):
    import io

    import modal
    sc = Scan(work)
    w, h = resized_size(sc.W, sc.H)
    f = sc.W / w
    b = [float(v) * f for v in box]
    fn = modal.Function.from_name("real2sim", "sam2_masks")
    lab = np.load(io.BytesIO(fn.remote([p.read_bytes() for p in sc.frames], {0: {frame: b}},
                                       boxed_only=False)))["lab"]
    mask = lab == 0
    meta = work / "scan" / "meta.json"
    if meta.exists() and json.loads(meta.read_text()).get("fixed_camera"):
        # the scene mesh is one frame's depth: the object's part is what its mask covers in that frame
        k = json.loads(meta.read_text())["mesh_frame"]
        dw, dh = json.loads(meta.read_text())["depth_size"]
        small = cv2.resize(mask[k].astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST).ravel() > 0
        label = np.where(small[np.load(work / "scan" / "mesh_pixels.npy")], 0, -1)
    else:
        label, _ = segment.lift(sc.mesh, sc.poses, np.where(mask, 0, -1).astype(np.int16), 1)
    cut = segment.cut(sc.mesh, label, 0)
    d = work / "segments"
    d.mkdir(exist_ok=True)
    np.savez_compressed(d / f"{name}.npz", mask=np.packbits(mask, axis=-1), shape=np.array(mask.shape),
                        label=label, frame=frame, box=np.array(b))
    area = mask.reshape(len(mask), -1).sum(1)
    seen = [int(k) for k in np.nonzero(area)[0]]
    top = sorted(np.argsort(-area)[:4].tolist()) if seen else []
    tiles = []
    for k in top:
        im = sc.photo(k)
        im[mask[k]] = (0.5 * im[mask[k]] + 0.5 * np.array([0, 255, 255])).astype(np.uint8)
        outline(im, mask[k], (0, 255, 255), 3)
        cv2.putText(im, f"frame {k}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        tiles.append(cv2.resize(im, (sc.W // 2, sc.H // 2)))
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    msg = f"'{name}': mask on {len(seen)} of {len(sc.frames)} frames ({seen}). "
    if cut is None:
        msg += "No scan surface was assigned to it (too small, or seen in too few frames)."
    else:
        o3d.io.write_triangle_mesh(str(d / f"{name}.ply"), cut)
        P = np.asarray(cut.vertices)
        lo, hi = P.min(0), P.max(0)
        msg += (f"Scan cut: {len(P)} vertices, bounding box x {lo[0]:.3f}..{hi[0]:.3f}, y {lo[1]:.3f}..{hi[1]:.3f}, "
                f"z {lo[2]:.3f}..{hi[2]:.3f} m (size {1000 * (hi - lo).round(3)} mm). Saved to segments/{name}.ply.")
    out = [text(msg)]
    if tiles:
        out += [text("The mask (yellow) on the frames where it is largest:"),
                image(np.vstack([np.hstack(tiles[j:j + 2]) for j in range(0, len(tiles), 2)]))]
    return out


# ---------------------------------------------------------------- builder

SHEET_TEXT = """The sheet, top to bottom:
- per photo (two per row): [photo with the object's mask outlined in yellow | the model drawn into the same photo
  (grey shading) | silhouettes: green = both, red = real object only, blue = model only; model parts hidden
  behind other scanned surfaces are not counted];
- then the object's scan (grey, top row) and the model (orange, bottom row) from the same three viewpoints.
  The scan is the part of the scene's scan assigned to the object: it has only what the camera saw, and it
  can include bits of neighbouring things."""

BUILDER = """You are writing a parametric 3D model of one real object, filmed in a phone video of a scene.
The object: "{name}". What the planner says about it: {instructions}

You choose the structure; the numbers are fitted for you. Write a build123d program whose dimensions,
positions and angles are named parameters. Calling `fit` runs an optimiser that changes the parameter values
until the model's outline matches the object's outline in every frame where it is seen (hidden parts
allowed for), then shows you the result. You cannot set the final numbers yourself: if the fit is poor,
change the structure (parts, how they connect, which parameters exist) and fit again.

The program must define:
    params = {{"name": (starting value, how far off it might be), ...}}   # metres, or degrees for angles
    def build(p): ...   # p maps each name to a value; return a shape or a list of shapes
`scan` is already defined: the object's scan points, an (N, 3) numpy array, for estimating starting values.

Coordinates: metres, scene frame: z is up and z = 0 is the largest horizontal plane in the scan. The model
goes in place, at the object's real position and orientation. The scan points' bounding box is
x {lo[0]:.3f}..{hi[0]:.3f}, y {lo[1]:.3f}..{hi[1]:.3f}, z {lo[2]:.3f}..{hi[2]:.3f}.

build123d 0.13, ALGEBRA mode; everything from `build123d` is already imported (also math, np). `a + b`
(union), `a - b` (cut), `a & b` (intersect), `Pos(x, y, z) * shape`, `Rot(rx, ry, rz) * shape` (degrees).
Primitives: Box(l, w, h), Cylinder(r, h), Cone(r1, r2, h), Sphere(r), Torus(R, r), Wedge(...); CENTRED on the
origin unless you pass `align=(Align.CENTER, Align.CENTER, Align.MIN)`. Also extrude, revolve, loft, sweep,
offset, fillet(edges, r), chamfer(edges, d), mirror, split, scale; select with `.edges().filter_by(Axis.Z)`,
`.faces().sort_by(Axis.Z)[-1]`. No builder mode (`with BuildPart()`). Shapes must be closed solids.

{sheet_text}

When the fit is good, call `done` with a short summary. You have at most {cap} fits."""

BUILDER_TOOLS = [
    {"name": "fit", "description": "Fit the program's parameters to the photos; returns the fitted values, the "
     "outline overlap and the gap to the scan points, and the sheet.",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "done", "description": "Finish: the last successful fit is the model.",
     "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}},
]


class Target:
    """What a builder and its reviewer see of one object."""

    def __init__(self, work: Path, name: str):
        self.work, self.name, self.sc = work, name, Scan(work)
        z = np.load(work / "segments" / f"{name}.npz")
        self.mask = np.unpackbits(z["mask"], axis=-1)[..., :int(z["shape"][2])].astype(bool)
        label = z["label"]
        self.cut = trimesh.load(work / "segments" / f"{name}.ply", force="mesh")
        sc = self.sc
        keep = ~(label[sc.F] == 0).all(1)  # the rest of the scan, which can hide the model
        self.occluder = (sc.V, sc.F[keep])
        self._views = None

    def views_all(self) -> list[int]:
        return [int(i) for i in np.nonzero(self.mask.reshape(len(self.mask), -1).any(1))[0]]

    @property
    def views(self) -> list[int]:
        if self._views is None:
            self._views = self.pick_views()
        return self._views

    @views.setter
    def views(self, v):
        self._views = v

    def pick_views(self) -> list[int]:
        """Greedy coverage of the object's scan points by viewing direction, up to N_VIEWS frames. A frame sees
        a point if the point is inside the image and not behind anything in the scan (the object included;
        tolerance = scan resolution). Each pick is the frame with the most credit: 1 per point not seen yet,
        and (1 - cos a) / 2 per point already seen, a being the angle between this frame's line of sight to
        the point and the closest line of sight it was already seen along (same direction: 0, opposite: 1)."""
        sc, P = self.sc, self.cut.vertices
        masked = np.nonzero(self.mask.reshape(len(self.mask), -1).any(1))[0]
        cover = np.zeros((len(masked), len(P)), bool)
        ray = np.zeros((len(masked), len(P), 3))
        for j, i in enumerate(masked):
            K, E = sc.K(i), sc.poses.ext4(i)
            gid, t, _, dirs = render.cast([(sc.V, sc.F)], K, E, sc.W, sc.H)
            depth = np.where(gid >= 0, t * np.linalg.norm(dirs, axis=-1), np.inf)
            c = P @ E[:3, :3].T + E[:3, 3]
            uv = c @ K.T
            u = np.round(uv[:, 0] / np.maximum(uv[:, 2], 1e-9)).astype(int)
            v = np.round(uv[:, 1] / np.maximum(uv[:, 2], 1e-9)).astype(int)
            ok = (c[:, 2] > 0) & (u >= 0) & (u < sc.W) & (v >= 0) & (v < sc.H)
            r = P - np.linalg.inv(E)[:3, 3]
            d = np.linalg.norm(r, axis=1)
            ok[ok] = d[ok] <= depth[v[ok], u[ok]] + sc.res
            cover[j], ray[j] = ok, r / d[:, None]
        maxcos = np.full(cover.shape, -1.0)  # per frame and point: cos to the closest line of sight already taken
        seen, picked = np.zeros(len(P), bool), []
        while len(picked) < N_VIEWS:
            gain = (cover * np.where(seen[None], (1 - maxcos) / 2, 1.0)).sum(1)
            gain[picked] = -1
            j = int(np.argmax(gain))
            if gain[j] <= 0:
                break
            picked.append(j)
            cj = cover[j]
            maxcos[:, cj] = np.maximum(maxcos[:, cj], (ray[:, cj] * ray[j, cj][None]).sum(-1))
            seen |= cj
        return sorted(int(masked[j]) for j in picked)

    def sheet(self, model: trimesh.Trimesh | None) -> np.ndarray:
        sc, rows = self.sc, []
        for i in self.views:
            photo, m = sc.photo(i), self.mask[i]
            ov = photo.copy()
            sil = np.full_like(photo, 255)
            box = np.argwhere(m)
            if model is not None:
                gid, t, nrm, dirs = render.cast([(model.vertices, model.faces)], sc.K(i), sc.poses.ext4(i), sc.W, sc.H)
                hit = gid == 0
                g = render.shade(nrm, dirs, hit)
                ov[hit] = (0.35 * ov[hit] + 0.65 * g[hit, None]).astype(np.uint8)
                vis = render.cast_behind([(model.vertices, model.faces)], self.occluder, sc.res, sc.K(i),
                                         sc.poses.ext4(i), sc.W, sc.H)[0] == 0
                sil[m & vis] = (60, 180, 60)
                sil[m & ~vis] = (60, 60, 220)
                sil[vis & ~m] = (220, 120, 40)
                if hit.any():
                    box = np.vstack([box, np.argwhere(hit)]) if len(box) else np.argwhere(hit)
            else:
                sil[m] = (60, 60, 220)
            outline(photo, m, (0, 255, 255), 3)
            if len(box):
                (y0, x0), (y1, x1) = box.min(0), box.max(0)
                pad = int(0.15 * max(y1 - y0, x1 - x0)) + 20
                y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
                y1, x1 = min(sc.H, y1 + pad), min(sc.W, x1 + pad)
            else:
                y0, x0, y1, x1 = 0, 0, sc.H, sc.W
            tiles = [im[y0:y1, x0:x1] for im in (photo, ov, sil)]
            s = 360 / max(y1 - y0, 1)
            tiles = [cv2.resize(t_, (max(1, int((x1 - x0) * s)), 360)) for t_ in tiles]
            row = np.hstack(tiles)
            cv2.putText(row, f"frame {i}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            rows.append(row)
        fit = [self.cut] + ([model] if model is not None else [])
        tt = [render.turntable([self.cut], [(170, 170, 170)], fit=fit)]
        if model is not None:
            tt.append(render.turntable([model], [(60, 140, 255)], fit=fit))
        rw = max(r.shape[1] for r in rows)
        padw = lambda im, wd: np.hstack([im, np.full((im.shape[0], wd - im.shape[1], 3), 255, np.uint8)])
        rows = [padw(r, rw) for r in rows]
        if len(rows) % 2:
            rows.append(np.full_like(rows[0], 255))
        grid = [np.hstack([rows[j], np.full((rows[j].shape[0], 12, 3), 255, np.uint8), rows[j + 1]])
                for j in range(0, len(rows), 2)]
        width = max(r.shape[1] for r in grid + tt)
        return np.vstack([padw(r, width) for r in grid + tt])


REVIEW_FRAME_H = 480  # height each frame crop is shown at in the review images


def face_ids_for(mesh_path: Path) -> np.ndarray | None:
    """The CAD face of each triangle, saved next to a fitted model (fitNN.ply -> fitNN_faces.npy), if any."""
    p = Path(mesh_path).with_name(Path(mesh_path).stem + "_faces.npy")
    return np.load(p) if p.exists() else None


def review_images(tgt: "Target", model: trimesh.Trimesh, face_id: np.ndarray | None = None) -> list[tuple[str, np.ndarray]]:
    """What the reviewer sees, as separate images: six labelled isometric views of the scan and the model,
    then one image per chosen frame: [photo | the same photo with the model drawn in]. With each triangle's
    CAD face (`face_id`) the model is drawn as CAD software draws it: lines where its faces meet and around its
    outline, hidden only by the model itself. Without it, the mesh's visible creases and outline."""
    sc = tgt.sc
    R, t = sc.poses.extrinsic[:, :, :3], sc.poses.extrinsic[:, :, 3]
    cams = -np.einsum("sji,sj->si", R, t)
    c = tgt.cut.vertices.mean(0)
    front = (cams.mean(0) - c)[:2]
    front = np.append(front / (np.linalg.norm(front) + 1e-9), 0.0)
    iso = render.iso_cameras([tgt.cut, model], front)
    crops = []
    for i in tgt.views:
        photo, m = sc.photo(i), tgt.mask[i]
        K, E = sc.K(i), sc.poses.ext4(i)
        pts = [np.argwhere(m)[:, ::-1]]
        uv = sc.project(i, model.vertices)
        cz = model.vertices @ E[:3, :3].T + E[:3, 3]
        pts.append(uv[cz[:, 2] > 0])
        pts = np.vstack([p_ for p_ in pts if len(p_)])
        x0, y0 = np.clip(pts.min(0), 0, [sc.W, sc.H])
        x1, y1 = np.clip(pts.max(0), 0, [sc.W, sc.H])
        pad = int(0.15 * max(y1 - y0, x1 - x0)) + 20
        x0, y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
        x1, y1 = int(min(sc.W, x1 + pad)), int(min(sc.H, y1 + pad))
        s = REVIEW_FRAME_H / max(y1 - y0, 1)
        crop = cv2.resize(photo[y0:y1, x0:x1], (max(1, int((x1 - x0) * s)), REVIEW_FRAME_H),
                          interpolation=cv2.INTER_CUBIC)
        Kc = np.diag([s, s, 1.0]) @ np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ K
        crops.append((i, crop, Kc, E))
    out = [("Six isometric views. In each, left: the raw scan of the object (grey; only what the camera saw); "
            "right: the model (orange, its visible edges drawn dark). 'Front' is the side the video was filmed "
            "from.", render.iso_views(tgt.cut, model, front, face_id=face_id))]
    for i, crop, Kc, E in crops:
        if face_id is not None:
            ov = render.blend_lines(crop.copy(), render.cad_lines(model, face_id, Kc, E, crop.shape[1],
                                                                  crop.shape[0]), (255, 0, 255))
        else:
            ov = render.draw_edges(crop.copy(), model, Kc, E, (255, 0, 255), 2, occluder=tgt.occluder, tol=sc.res)
        out.append((f"Frame {i}. Left: the photo. Right: the same photo with the model's visible edges and outline "
                    "drawn in magenta.", np.hstack([crop, np.full((REVIEW_FRAME_H, 8, 3), 255, np.uint8), ov])))
    return out


def run_fit(work: Path, name: str, code: str, out: Path, frames: list[int] | None = None) -> dict:
    """paramfit in a subprocess (OCC is not thread-safe)."""
    code_path, res_path = out.with_suffix(".py"), out.with_suffix(".json")
    code_path.write_text(code)
    py = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "python"
    r = subprocess.run([str(py), "-m", "real2sim.paramfit", str(work), name, str(code_path), str(res_path)]
                       + ([json.dumps(frames)] if frames is not None else []),
                       cwd=Path(__file__).resolve().parent.parent, capture_output=True, text=True, timeout=1800)
    if not res_path.exists():
        return {"ok": False, "error": r.stderr[-3000:]}
    return json.loads(res_path.read_text())


def fit_text(k: int, r: dict) -> str:
    ps = ", ".join(f"{n} {v:.4g} (from {r['start'][n]:.4g})" for n, v in r["params"].items())
    return (f"fit {k}: outline overlap (IoU) mean {r['mean_iou']:.2f}, worst {r['min_iou']:.2f} over {r['frames']} "
            f"frames (before fitting {r['start_mean_iou'] if r['start_mean_iou'] is None else round(r['start_mean_iou'], 2)}); "
            f"gap from the scan points to the model: median {1000 * r['gap_median_m']:.1f} mm, 90th percentile "
            f"{1000 * r['gap_p90_m']:.1f} mm; {r['evals']} builds in {r['seconds']:.0f} s.\nFitted parameters: {ps}")


def build_once(tgt: Target, instructions: str, model: str, out: Path, log, frames: list[int] | None = None) -> dict:
    """One writer conversation. Returns {"mesh": path or None, "sheet", "summary", "runs", "fit"}."""
    out.mkdir(parents=True, exist_ok=True)
    P = tgt.cut.vertices
    lo, hi = P.min(0), P.max(0)
    system = BUILDER.format(name=tgt.name, instructions=instructions, lo=lo, hi=hi, sheet_text=SHEET_TEXT,
                            cap=BUILDER_RUNS)
    state = {"runs": 0, "mesh": None, "summary": "", "fit": None}

    def handle(name, inp):
        if name == "done":
            state["summary"] = inp.get("summary", "") or "(done, no summary)"
            return [text("ok")], True
        state["runs"] += 1
        k = state["runs"]
        r = run_fit(tgt.work, tgt.name, inp["code"], out / f"fit{k:02d}", frames)
        content = []
        if not r.get("ok"):
            msg = f"fit {k} failed:\n{r.get('error', '')}"
        else:
            m = trimesh.Trimesh(np.asarray(r.pop("vertices")), np.asarray(r.pop("faces")), process=False)
            m.export(out / f"fit{k:02d}.ply")
            state["mesh"], state["fit"] = out / f"fit{k:02d}.ply", r
            np.save(out / f"fit{k:02d}_faces.npy", np.asarray(r.pop("face_ids", []), np.int32))
            (out / f"fit{k:02d}.json").write_text(json.dumps(r, indent=1))
            sheet = tgt.sheet(m)
            cv2.imwrite(str(out / f"fit{k:02d}_sheet.jpg"), sheet)
            msg = fit_text(k, r)
            content.append(image(sheet))
        if k >= BUILDER_RUNS:
            return [text(msg + "\nThat was your last fit.")] + content, True
        return [text(msg)] + content, False

    first = [text("The object (no model yet):"), image(tgt.sheet(None)), text("Write the program and fit it.")]
    loop(model, system, first, BUILDER_TOOLS, handle, log=log, who=f"writer:{tgt.name}")
    if not state["summary"]:  # never called done: out of fits, or the conversation ended (e.g. an answer cut off)
        state["summary"] = (f"(the writer stopped without finishing after {state['runs']} fits; the last successful "
                            "fit, if any, is used)")
    sheet_path = out / "final_sheet.jpg"
    final = trimesh.load(state["mesh"], force="mesh") if state["mesh"] else None
    cv2.imwrite(str(sheet_path), tgt.sheet(final))
    (out / "summary.json").write_text(json.dumps({**state, "mesh": str(state["mesh"])}, indent=1))
    return {"mesh": state["mesh"], "sheet": sheet_path, "summary": state["summary"], "runs": state["runs"],
            "fit": state["fit"]}


def do_build(work: Path, name: str, instructions: str, log, frames: list[int] | None = None):
    """The CHEAP writer writes the program and it is fitted; the reviewer (review.REVIEWER) checks it; on rebuild STRONG writes it
    again with the problems, it is fitted, and the reviewer picks one."""
    if not (work / "segments" / f"{name}.ply").exists():
        return [text(f"No scan cut for '{name}': segment it first (segment's name must match).")]
    tgt = Target(work, name)
    if frames is not None:  # fitted and shown only where it is in these frames
        tgt.views = [i for i in tgt.views_all() if i in frames][:N_VIEWS] or list(frames)[:N_VIEWS]
    d = work / "builds" / name
    a = build_once(tgt, instructions, CHEAP, d / "first", log, frames)
    if a["mesh"] is None:
        return [text(f"The builder made no model for '{name}' in {a['runs']} runs.")]
    imgs = review_images(tgt, trimesh.load(a["mesh"], force="mesh", process=False),
                         face_ids_for(a["mesh"]))
    for k, (_, im) in enumerate(imgs):  # what the reviewer saw, kept with the build
        cv2.imwrite(str(d / "first" / f"review_{k}.jpg"), im)
    v = review.review(imgs, name, instructions)
    chosen, report = a, {"first": {"summary": a["summary"], "runs": a["runs"]}}
    if v is not None:
        report["review"] = v.model_dump()
    if v is not None and v.decision == "rebuild":
        b = build_once(tgt, review.problems_text(v) + "\n" + instructions, STRONG, d / "rebuild", log, frames)
        report["rebuild"] = {"summary": b["summary"], "runs": b["runs"]}
        if b["mesh"] is not None:
            imgs_b = review_images(tgt, trimesh.load(b["mesh"], force="mesh", process=False), face_ids_for(b["mesh"]))
            for k, (_, im) in enumerate(imgs_b):
                cv2.imwrite(str(d / "rebuild" / f"review_{k}.jpg"), im)
            p = review.prefer(imgs, imgs_b, name, instructions)
            report["prefer"] = p.model_dump() if p else None
            if p is None:
                report["prefer_failed"] = True
            if p is not None and p.better == "B":
                chosen = b
    report["kept"] = "rebuild" if chosen is not a else "first"
    (work / "models").mkdir(exist_ok=True)
    shutil.copy(chosen["mesh"], work / "models" / f"{name}.ply")
    lines = [f"'{name}' built. Builder: {a['summary']}"]
    if v is not None:
        lines.append(f"Reviewer: {v.decision}" + "".join(f"\n- [{p.view}] {p.what}" for p in v.problems))
    else:
        lines.append("The review FAILED (no usable answer from the reviewer): this build is kept unreviewed.")
    if "rebuild" in report:
        lines.append(f"Rebuilt by the stronger builder: {report['rebuild']['summary']}\n"
                     f"Kept: {report['kept']}" + (f" ({report['prefer']['why']})" if report.get("prefer") else "")
                     + (" (choosing between the two FAILED: no usable answer; the first build is kept)"
                        if report.get("prefer_failed") else ""))
    if chosen.get("fit"):
        f_ = chosen["fit"]
        lines.append(f"Fit: outline overlap (IoU) mean {f_['mean_iou']:.2f} over {f_['frames']} frames; gap to the scan "
                     f"points median {1000 * f_['gap_median_m']:.1f} mm, 90th percentile {1000 * f_['gap_p90_m']:.1f} mm.")
        report["fit"] = f_
    lines.append(f"Saved to models/{name}.ply (its sheet: {chosen['sheet'].relative_to(work)}).")
    (d / "report.json").write_text(json.dumps(report, indent=1))
    return [text("\n".join(lines))]


def do_scan_mesh(work: Path, name: str):
    """The object's scan cut closed into a solid: its outer boundary extruded down to the cut's lowest point and
    capped, other holes filled (Blender, no LLM)."""
    import modal
    path = work / "segments" / f"{name}.ply"
    if not path.exists():
        return [text(f"No scan cut for '{name}': segment it first.")]
    cut = trimesh.load(path, force="mesh")
    z0 = float(cut.vertices[:, 2].min())
    V = cut.vertices - [0, 0, z0]
    r = modal.Function.from_name("real2sim", "blender_scan").remote(
        "drop_to_floor(bpy.data.objects['scan'])", {"vertices": V.round(5).tolist(), "faces": cut.faces.tolist()})
    if not r.get("ok"):
        return [text(f"closing the scan failed: {r.get('error', '')}")]
    m = trimesh.Trimesh(np.asarray(r["vertices"]) + [0, 0, z0], np.asarray(r["faces"]), process=False)
    (work / "models").mkdir(exist_ok=True)
    m.export(work / "models" / f"{name}.ply")
    tgt = Target(work, name)
    sheet = tgt.sheet(m)
    d = work / "builds" / name
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / "scan_mesh_sheet.jpg"), sheet)
    from .paramfit import gap
    med, p90 = gap(m, cut.vertices)
    return [text(f"'{name}' kept as its closed scan ({len(m.faces)} triangles, closed: {m.is_watertight}); gap to the "
                 f"scan points median {1000 * med:.1f} mm, 90th percentile {1000 * p90:.1f} mm. Saved to "
                 f"models/{name}.ply (its sheet: builds/{name}/scan_mesh_sheet.jpg).")]


# ---------------------------------------------------------------- planner

PLANNER_PROMPT = """Rebuild every object in the video as its own 3D model, in metric scene coordinates, using the
tools. Your working folder is {work}; the video is {video}.

Models are made and changed only by the cad and scan_mesh tools: do not create or edit geometry yourself.
When you are done, write the scene to scene.glb in the working folder, one node per object."""

PLANNER_TOOLS = [
    {"name": "shell", "description": "Run a shell command in the working folder (bash; ffmpeg and a Python with "
     "numpy, opencv, open3d and trimesh are available). Returns the exit code and the end of stdout and stderr.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "scan", "description": "Reconstruct the scene from a folder of frames (images, in file-name order; "
     "relative to the working folder): camera poses, metric scale and a scene mesh. Takes a few minutes. Frames "
     "are then numbered 0.. in that order for the other tools.",
     "input_schema": {"type": "object", "properties": {"frames_dir": {"type": "string"}}, "required": ["frames_dir"]}},
    {"name": "segment", "description": "Segment one object from a box around it in one scanned frame (pixels of the "
     "frame as `render` shows it). SAM 2 tracks it through all frames and its part of the scan is cut out. "
     "Returns where the mask landed and the cut's bounding box.",
     "input_schema": {"type": "object", "properties": {
         "name": {"type": "string", "description": "a short id, letters, digits and underscores"},
         "frame": {"type": "integer"},
         "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                 "description": "[x1, y1, x2, y2]"}}, "required": ["name", "frame", "box"]}},
    {"name": "cad", "description": "Build a segmented object as a parametric CAD program: a writer subagent chooses "
     "the structure and the harness fits its dimensions, positions and angles to the object's outline in every "
     "frame; reviewed before it is kept. Returns the summary, the fit (outline overlap, gap to the scan points), "
     "the review and where its sheet is saved.",
     "input_schema": {"type": "object", "properties": {
         "name": {"type": "string", "description": "the name it was segmented under"},
         "instructions": {"type": "string", "description": "what the object is and anything the writer should know"}},
         "required": ["name", "instructions"]}},
    {"name": "scan_mesh", "description": "Keep a segmented object as its own scan, closed into a solid (no "
     "modelling). Returns the gap to the scan points and where its sheet is saved.",
     "input_schema": {"type": "object", "properties": {
         "name": {"type": "string", "description": "the name it was segmented under"}}, "required": ["name"]}},
    {"name": "render", "description": "Look at a scanned frame, and the same frame with every finished model "
     "drawn in.",
     "input_schema": {"type": "object", "properties": {"frame": {"type": "integer"}}, "required": ["frame"]}},
]


def run(video: Path, work: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    vid = work / video.name
    if not vid.exists():
        shutil.copy(video, vid)
    logf = work / "log.jsonl"
    t0, u0 = time.time(), dict(llm.usage)

    def log(rec):
        with _log_lock, logf.open("a") as f:
            f.write(json.dumps({"t": round(time.time() - t0, 1), **rec}, default=str) + "\n")
        if "tool" in rec:
            arg = {k: (v[:80] + "...") if isinstance(v, str) and len(v) > 80 else v for k, v in rec["input"].items()}
            print(f"[{time.time() - t0:6.0f}s ${llm.usage['usd'] - u0['usd']:.2f}] {rec['model']}: {rec['tool']} {arg}",
                  flush=True)

    llm.call_log = log
    env = dict(os.environ, PATH=f"{Path(__file__).resolve().parent.parent / '.venv' / 'bin'}:{os.environ['PATH']}")

    def handle(name, inp):
        if name == "shell":
            r = subprocess.run(inp["command"], shell=True, cwd=work, capture_output=True, text=True, timeout=1800,
                               env=env)
            return [text(f"exit {r.returncode}\nstdout:\n{r.stdout[-8000:]}\nstderr:\n{r.stderr[-4000:]}")], False
        if name == "scan":
            return [text(do_scan(work, inp["frames_dir"]))], False
        if name == "segment":
            return do_segment(work, inp["name"], int(inp["frame"]), inp["box"]), False
        if name == "cad":
            return do_build(work, inp["name"], inp["instructions"], log), False
        if name == "scan_mesh":
            return do_scan_mesh(work, inp["name"]), False
        if name == "render":
            return do_render(work, int(inp["frame"])), False
        return [text(f"unknown tool {name}")], False

    # 1-hour cache: the planner waits on cad batches that often run past the 5-minute cache lifetime
    loop(PLANNER, "", [text(PLANNER_PROMPT.format(work=work, video=vid.name))], PLANNER_TOOLS, handle, log=log,
         who="planner", cache_ttl="1h")
    llm.call_log = None
    rep = {"wall_s": time.time() - t0, "usd": llm.usage["usd"] - u0["usd"],
           "by_model": {k: dict(v) for k, v in llm.by_model.items()}, "by_agent": {}}
    for line in logf.open():  # per-call usage records, summed by agent kind (planner, writer, review, prefer)
        r = json.loads(line)
        if "usage" in r:
            a = rep["by_agent"].setdefault(f'{r["who"].split(":")[0] or "other"} ({r["model"]})',
                                           {"calls": 0, "usd": 0.0, "input_tokens": 0, "output_tokens": 0})
            a["calls"] += 1
            a["usd"] = round(a["usd"] + (r["usd"] or 0), 4)
            a["input_tokens"] += r["usage"].get("input", 0) + r["usage"].get("cache_read", 0) + r["usage"].get("cache_write", 0)
            a["output_tokens"] += r["usage"].get("output", 0)
    (work / "report.json").write_text(json.dumps(rep, indent=1))
    return rep
