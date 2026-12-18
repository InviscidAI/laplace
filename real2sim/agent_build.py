"""Stage 4, variant (a): Claude rebuilds each object as Blender Python from primitives.

Per object, up to `rounds` times: Claude sees photo crops of the object (from the frames where it
is most visible), its measured extents, and - after the first round - renders of its last
attempt in the same camera views next to the photos, silhouette overlap, and distance to the
reference cut. It writes the full Blender script again; the script runs in headless Blender on a
Modal CPU container. The best-scoring attempt is kept.

Placement is shared with variant (b): the object's frame (origin on its support at the centre of
its footprint, x along the footprint's long side, z up along the desk normal) comes from the
reference cut, so Claude builds in local coordinates and only decides the shape.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import open3d as o3d
import trimesh
from pydantic import BaseModel, Field

from scipy.spatial import ConvexHull

from . import fit, llm, render, spec
from .segment import GROUND, load_supports_json
from .geometry import Poses

SIMPLE = {"box", "cylinder", "thin_slab", "rod"}


class Attempt(BaseModel):
    plan: str = Field(description="2-4 sentences: the parts you model and how; what you changed since last round")
    tool: Literal["build123d", "blender"] = Field(description="what the script is written for")
    code: str = Field(description="the complete script")
    stop: bool = Field(description="true only if the previous attempt already matches the photos and no change would help")


PROMPT = """You are rebuilding one real object as a clean, low-poly 3D model for a physics simulator, by
writing a Blender Python script. The object: "{name}" - {description}

COORDINATES (metres): build the object in its own frame. Origin = the centre of its footprint, on the
surface it rests on. +z = up (gravity is -z). +x = along the longer side of its footprint, +y across.
Measured from a 3D scan of the real object in this frame (only the sides the camera saw were scanned;
the bottom and some far sides may be missing):
  x from {x0:+.3f} to {x1:+.3f}  (length {lx:.3f})
  y from {y0:+.3f} to {y1:+.3f}  (width  {ly:.3f})
  z from {z0:.3f} to {z1:.3f}      (scanned height {lz:.3f})
z = 0 is the top of what the object rests on ({support}). If the scan starts well above z = 0, the
lower part (a stand, legs, the underside) was not scanned: model it so the object stands on z = 0
as the real one does (look at the photos). Nothing may go below z = 0.{carries}
Note: the footprint frame's x axis may be ambiguous for near-square objects; trust the numbers.

RULES
- Use bpy / bmesh / mathutils only (already imported as bpy, bmesh, math, mathutils, Vector, Matrix,
  Euler, np). The scene starts empty. Every mesh object you leave in the scene becomes part of the model;
  do not add cameras, lights, materials or textures, and do not save or export files.
- Use primitives (cubes, cylinders, cones, spheres), extrusions, bmesh edits, and Bevel / Solidify /
  Boolean modifiers; modifiers are applied automatically. Set positions, rotations and scales on objects;
  do not leave anything outside the measured extents by more than {acc_mm:.0f} mm.
- Each part must be a closed solid. Overlapping parts are fine.
- Triangle budget for the whole object: {budget} triangles (a cube is 12; a cylinder with n sides
  is 4n-4). Use as few cylinder sides and bevel segments as keep the shape within {acc_mm:.0f} mm.
- The model will be simulated as a rigid body under gravity, so it must stand stably on z = 0 the way
  the real object does. Complete parts the camera could not see at a realistic size for this kind of
  object: a stand, base or legs spread enough to carry it; hidden sides continue the visible shape; an
  object that carries others is under their centres of mass.
- Model what matters for a robot touching it: overall shape, size, flat faces, handles, lids, openings.
  Ignore printed graphics, text and textures. Thin flat things are thin boxes, at least {min_mm:.0f} mm thick
  (the scan cannot resolve less).

{feedback}
Return the plan and the complete script."""

PROMPT_C = PROMPT.replace(
    "You are rebuilding one real object as a clean, low-poly 3D model for a physics simulator, by\n"
    "writing a Blender Python script.",
    "You are repairing the raw 3D scan of one real object into a clean, low-poly, closed 3D model for a\n"
    "physics simulator, by writing a Blender Python script.").replace(
    "  Euler, np). The scene starts empty. Every mesh object you leave in the scene becomes part of the model;",
    "  Euler, np). The scene starts with ONE mesh object named 'scan': the raw scan of this object, already\n"
    "  in the object frame below ({scan_tris} triangles). It is an open surface of only the sides the camera\n"
    "  saw, typically with: ragged edges and holes, no bottom or back, bumps and noise on faces that are\n"
    "  flat in reality, and sometimes bits of neighbouring objects or of what it rests on. REPAIR it: keep\n"
    "  the scanned shape wherever the photos say it is right, and fix what is wrong or missing. Useful tools:\n"
    "  deleting vertices (bmesh, by region or by plane: bmesh.ops.bisect_plane with clear_outer/clear_inner),\n"
    "  the Mirror modifier for symmetric objects, flattening noisy faces that are flat in reality,\n"
    "  Decimate (ratio, or 'DISSOLVE' planar) to meet the triangle budget, Boolean union with primitives for\n"
    "  parts the camera never saw. A helper is provided: drop_to_floor(obj) fills small holes, extrudes the outer\n"
    "  open boundary straight down to z = 0 and caps the bottom, making the scan a closed solid (apply your\n"
    "  modifiers and clean-up before calling it; decimate after). Keep the object named 'scan' and edit it;\n"
    "  deleting or replacing it is an error. Every mesh object you leave in the scene becomes part of the model;").replace(
    "- Use primitives (cubes, cylinders, cones, spheres), extrusions, bmesh edits, and Bevel / Solidify /\n"
    "  Boolean modifiers; modifiers are applied automatically. Set positions, rotations and scales on objects;\n"
    "  do not leave anything outside the measured extents by more than {acc_mm:.0f} mm.",
    "- Modifiers are applied automatically (in stack order). Do not leave anything outside the measured\n"
    "  extents by more than {acc_mm:.0f} mm, except parts the camera never saw.").replace(
    "- Each part must be a closed solid. Overlapping parts are fine.",
    "- The result must be closed solids (no open scan surface left). Overlapping parts are fine.")
assert PROMPT_C != PROMPT and "{scan_tris}" in PROMPT_C

PROMPT_CAD = """You are building one real object as a clean 3D model for a physics simulator, by writing a script.
It should look like the real object: its shape, proportions and features, not a rough proxy. The object: "{name}" - {description}

COORDINATES (metres): build the object in its own frame. Origin = the centre of its footprint, on the
surface it rests on. +z = up (gravity is -z). +x = along the longer side of its footprint, +y across.
Measured from a 3D scan of the real object in this frame:
  x from {x0:+.3f} to {x1:+.3f}  (length {lx:.3f})
  y from {y0:+.3f} to {y1:+.3f}  (width  {ly:.3f})
  z from {z0:.3f} to {z1:.3f}      (scanned height {lz:.3f})
The scan has only what the camera saw: parts that were hidden, out of frame or poorly seen are missing,
so the real object can be larger than these numbers. Where the photos show more of it, follow the photos.
z = 0 is the top of what the object rests on ({support}). Model the object so it stands on z = 0 as the
real one does; nothing may go below z = 0.{carries}
Note: the footprint frame's x axis may be ambiguous for near-square objects; trust the numbers.

TOOLS: write the script for one of these (field `tool`):
- "build123d" (the default; use it for anything manufactured or rigid): build123d 0.13 in ALGEBRA mode,
  everything from `build123d` already imported (also math, np). Operations name their operands and return
  new shapes: `a + b` (union), `a - b` (cut), `a & b` (intersect), `Pos(x, y, z) * shape`,
  `Rot(rx, ry, rz) * shape` (degrees). Primitives: Box(l, w, h), Cylinder(r, h), Cone(r1, r2, h),
  Sphere(r), Torus(R, r), Wedge(...); they are CENTRED on the origin unless you pass
  `align=(Align.CENTER, Align.CENTER, Align.MIN)` (sits on z = 0). Also extrude, revolve, loft, sweep,
  offset (hollow a solid), fillet(edges, r), chamfer(edges, d), mirror, split; select edges and faces
  with `.edges().filter_by(Axis.Z)`, `.faces().sort_by(Axis.Z)[-1]`, `.group_by(...)`. Do not use
  builder mode (`with BuildPart()`). Put the finished solids in a variable named `result` (a Part, a
  Solid, or a list of them). Solids are turned into triangles with a linear tolerance of {tol_mm:.1f} mm
  and an angular tolerance you may set as `angular_tolerance` (radians, default 0.1); curved faces,
  fillets and chamfers add triangles.
- "blender": Blender Python (bpy, bmesh, math, mathutils, Vector, Matrix, Euler, np imported; the scene starts
  empty). Every mesh object left in the scene is part of the model; modifiers are applied automatically.
  Use it where CAD is awkward: soft, organic or draped shapes.
Do not save or export files, and add no cameras, lights, materials or textures.

RULES
- Every part is a closed solid. Overlapping solids are fine.
- If a part of the object moves in reality (a lid, screen, door, drawer, ...), make it a separate solid
  from the rest, in its current pose.
- Keep the shape within {acc_mm:.0f} mm of the real object.
- The model will be simulated as a rigid body under gravity, so it must stand stably on z = 0 the way
  the real object does. Complete parts the camera could not see at a realistic size for this kind of
  object; an object that carries others is under their centres of mass.
- Model what matters for a robot touching it: overall shape, size, flat faces, handles, lids, openings.
  Ignore printed graphics, text and textures. Thin flat things are at least {min_mm:.0f} mm thick (the scan
  cannot resolve less).

{feedback}
Return the plan, the tool and the complete script."""


FEEDBACK = """PREVIOUS ATTEMPT (round {round}) - the images after the photos show it:
- For each camera view: [photo crop | your model drawn into the photo (grey shading where it is in
  front of everything else) | silhouettes: green = both, red = object in photo only, blue = model only].
- Then 3 views of the scanned reference surface (grey, top row) and of your model (orange, bottom row),
  same viewpoints, in the object's frame (third view from above, x pointing down the image).
Numbers: silhouette IoU per view {ious}; median distance from scanned surface to your model {med:.1f} mm
(90th percentile {p90:.1f} mm); footprint overlap from above {fiou:.2f}; {faces} triangles{budget_note};
model extents x {mx}, y {my}, z {mz} (scan: {sx}, {sy}, {sz}).
Upward-facing surfaces vs the scan: {top}.
Physical checks: {physical}
History (round: IoU, median mm, triangles): {history}
{error}
Previous script:
```python
{code}
```
Improve it: fix what the overlays and numbers show is wrong. Red = missing, blue = too much."""


class ObjectContext:
    def __init__(self, run_dir: Path, k: int, item: dict, shared, mode: str | None = None,
                 building: bool = False, support_from: str = "model"):
        """support_from (when building): where z = 0 comes from for an object resting on another one:
        "model" = the top of the support's finished model (supports built first); "scan" = the support's
        scanned surface next to this object (no object depends on another's model)."""
        """mode: the variant whose models to use. When `building`, the support height comes from
        the support's finished model of that variant if there is one (else the scan) and the frame
        is saved; otherwise the frame the object was built in is loaded."""
        mesh, poses, lab, label, T_desk = shared
        self.name, self.item, self.k = item["name"], item, k
        self.poses, self.lab = poses, lab
        cut = o3d.io.read_triangle_mesh(str(run_dir / "segment" / f"obj_{self.name}.ply"))
        Pd = fit.to_local(T_desk, np.asarray(cut.sample_points_uniformly(4000).points))
        c, s, ang = fit.footprint(Pd)
        on = load_supports_json(run_dir).get(self.name, GROUND)
        self.rests_on = on
        self.res = spec.resolution(run_dir)
        self.support_note = ""
        frame = run_dir / f"fit_{mode}" / f"{self.name}_frame.npz" if mode else None
        if frame is not None and not building and frame.exists():
            z = np.load(frame)
            self.T, self.support = z["T"], float(z["support"])
        else:
            # z = 0 of the object frame: the ground, or the top of its support's finished model
            # (supports are built first). No support model -> the ground, noted in the report.
            self.support = 0.0
            if on != GROUND and support_from == "scan":
                sc = o3d.io.read_triangle_mesh(str(run_dir / "segment" / f"obj_{on}.ply"))
                self.support = support_from_scan(Pd, fit.to_local(T_desk, np.asarray(sc.vertices)))
            elif on != GROUND:
                sup_model = run_dir / f"fit_{mode}" / f"{on}.ply" if mode else None
                if sup_model is not None and sup_model.exists():
                    sm = trimesh.load(sup_model, process=False)
                    sm.apply_transform(np.linalg.inv(T_desk))
                    h = support_from_model(Pd, sm)
                    if h is None:
                        self.support_note = f"{on}'s model is not under this object; placed on the ground"
                    else:
                        self.support = h
                else:
                    self.support_note = f"no model of {on}; placed on the ground"
            self.T = T_desk @ fit.pose(c[0], c[1], self.support, ang)  # world from object
            if frame is not None and building:
                frame.parent.mkdir(exist_ok=True)
                np.savez(frame, T=self.T, support=self.support)
        self.P = fit.to_local(self.T, np.asarray(cut.sample_points_uniformly(4000).points))
        self.cut_local = trimesh.Trimesh(fit.to_local(self.T, np.asarray(cut.vertices)), np.asarray(cut.triangles),
                                         process=False)
        V, F = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
        self.views = self._pick_views(poses, lab, k, np.asarray(cut.vertices))
        from .score import heldout_frames
        held = [i for i in heldout_frames(len(lab)) if (lab[i] == k).any()]
        # Occluders: the reference without this object, limited to what can be in front of it in
        # the frames that are ever rendered (feedback views + held-out frames): triangles inside the
        # image and nearer than the object's farthest point. Exact; keeps renders cheap in big rooms.
        Hf, Wf = lab.shape[1:]
        Vo = np.asarray(cut.vertices)
        near = np.zeros(len(V), bool)
        for i in set(self.views) | set(held):
            K = render.full_K(poses, i, Wf, Hf)
            R_, t_ = poses.extrinsic[i, :, :3], poses.extrinsic[i, :, 3]
            cam = V @ R_.T + t_
            zmax = (Vo @ R_.T + t_)[:, 2].max()
            z = np.maximum(cam[:, 2], 1e-6)
            u, v = K[0, 0] * cam[:, 0] / z + K[0, 2], K[1, 1] * cam[:, 1] / z + K[1, 2]
            near |= (cam[:, 2] > 0) & (cam[:, 2] < zmax) & (u >= 0) & (u < Wf) & (v >= 0) & (v < Hf)
        self.rest = (V, F[~(label[F] == k).all(1) & near[F].any(1)])
        self._cut = cut
        # other objects' scanned surface near this one (object frame): the model must not swallow it
        Vl = fit.to_local(self.T, V)
        lo, hi = self.P.min(0), self.P.max(0)
        span = hi - lo
        box = ((Vl >= lo - span) & (Vl <= hi + span)).all(1)  # generous: the model may extend past the scan
        sel = box & (label >= 0) & (label != k)
        self.others = Vl[sel]
        self.others_lab = label[sel]
        self.names = None  # filled by run(): index -> object name
        self.frames = sorted((run_dir / "frames_full").glob("*.jpg"))
        self.ext = np.percentile(self.P, [1, 99], axis=0)
        self._budget = None

    @staticmethod
    def _pick_views(poses, lab, k, Vo, n_views: int = 3):
        """n_views feedback frames (a cost choice), never held-out ones: the frame where the object is
        largest, then each next one as different in viewing direction as possible. Frames where the
        object is cut by the image border are used only if there are no others."""
        from .score import heldout_frames
        held = set(heldout_frames(len(lab)))
        areas = (lab == k).reshape(len(lab), -1).sum(1)
        cand = [i for i in range(len(lab)) if areas[i] > 0 and i not in held]
        whole = [i for i in cand if not ((lab[i, 0] == k).any() or (lab[i, -1] == k).any()
                                         or (lab[i, :, 0] == k).any() or (lab[i, :, -1] == k).any())]
        cand = whole or cand
        if not cand:
            return []
        c = Vo.mean(0)
        dirs = {}
        for i in cand:
            C = -poses.extrinsic[i, :, :3].T @ poses.extrinsic[i, :, 3]
            dirs[i] = (C - c) / (np.linalg.norm(C - c) + 1e-12)
        views = [max(cand, key=lambda i: areas[i])]
        while len(views) < min(n_views, len(cand)):
            views.append(max((i for i in cand if i not in views),
                             key=lambda i: min(np.arccos(np.clip(dirs[i] @ dirs[j], -1, 1)) for j in views)))
        return [int(i) for i in views]

    @property
    def budget(self) -> int:
        """Triangle budget. Simple shapes: the plan's SIMPLE_FACES. Others: as many triangles as the
        scan needs to keep its shape to within the reconstruction's resolution (median distance),
        found by decimating the scan cut (at most what can be shown to Claude), plus what closing
        that surface into a solid adds."""
        if self._budget is None:
            if self.item["shape"] in SIMPLE:
                self._budget = spec.SIMPLE_FACES
            else:
                cap = min(len(self._cut.triangles), spec.MAX_SCAN_TRIANGLES)
                n, dm = spec.SIMPLE_FACES, None
                while True:
                    d = self._cut.simplify_quadric_decimation(min(n, cap))
                    dm = trimesh.Trimesh(fit.to_local(self.T, np.asarray(d.vertices)), np.asarray(d.triangles),
                                         process=False)
                    if n >= cap or np.median(fit.distances(dm, self.P)) <= self.res:
                        break
                    n *= 2
                # closing it into a solid (drop_to_floor): 2 wall triangles per open edge + 1 cap triangle each
                e = np.sort(dm.edges, axis=1)
                _, cnt = np.unique(e, axis=0, return_counts=True)
                self._budget = max(spec.SIMPLE_FACES, int(len(dm.faces) + 3 * (cnt == 1).sum()))
        return self._budget

    def view_text(self, n: int) -> str:
        """Where the camera of feedback view n was, in this object's frame: which side the photo shows."""
        i = self.views[n]
        R, tt = self.poses.extrinsic[i, :, :3], self.poses.extrinsic[i, :, 3]
        C = trimesh.transform_points((-R.T @ tt)[None], np.linalg.inv(self.T))[0] - self.P.mean(0)
        az = np.degrees(np.arctan2(C[1], C[0]))
        el = np.degrees(np.arctan2(C[2], np.hypot(C[0], C[1])))
        return (f"taken from azimuth {az:+.0f} deg, elevation {el:+.0f} deg in the object's frame "
                f"(azimuth 0 = looking from +x towards -x, +90 = from +y)")

    def crop(self, i):
        return self._crop(self.lab, self.k, i)

    @staticmethod
    def _crop(lab, k, i, margin=0.35):
        ys, xs = np.where(lab[i] == k)
        H, W = lab.shape[1:]
        mx, my = margin * (np.ptp(xs) + 20), margin * (np.ptp(ys) + 20)
        return (max(0, int(xs.min() - mx)), max(0, int(ys.min() - my)),
                min(W, int(xs.max() + mx) + 1), min(H, int(ys.max() + my) + 1))

    def photos(self):
        out = []
        for i in self.views:
            img = cv2.imread(str(self.frames[i]))
            m = (self.lab[i] == self.k).astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, (0, 255, 255), 1)
            x0, y0, x1, y1 = self.crop(i)
            out.append(img[y0:y1, x0:x1])
        return out

    def evaluate(self, model_local: trimesh.Trimesh):
        Vw = trimesh.transform_points(model_local.vertices, self.T)
        d = fit.distances(model_local, self.P)
        ious, tiles, sil_m = [], [], []
        H, W = self.lab.shape[1:]
        for i in self.views:
            K = render.full_K(self.poses, i, W, H)
            gid, t, n, dirs = render.cast_behind([(Vw, model_local.faces)], self.rest, self.res, K,
                                                 self.poses.ext4(i), W, H)
            mod, ph = gid == 0, self.lab[i] == self.k
            iou = float((mod & ph).sum() / max((mod | ph).sum(), 1))
            ious.append(iou)
            cs, _ = cv2.findContours(ph.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            perim = sum(cv2.arcLength(c_, True) for c_ in cs)
            zc = (self.T[:3, :3] @ self.P.mean(0) + self.T[:3, 3]) @ self.poses.extrinsic[i, :, :3].T \
                + self.poses.extrinsic[i, :, 3]
            if perim > 0:
                sil_m.append((1 - iou) * ph.sum() / perim * zc[2] / K[0, 0])
            img = cv2.imread(str(self.frames[i]))
            ov = img.copy()
            g = render.shade(n, dirs, mod)
            ov[mod] = (0.35 * ov[mod] + 0.65 * g[mod, None]).astype(np.uint8)
            sil = np.full_like(img, 255)
            sil[ph & mod], sil[ph & ~mod], sil[~ph & mod] = (60, 180, 60), (60, 60, 230), (230, 120, 40)
            x0, y0, x1, y1 = self.crop(i)
            tiles.append(np.hstack([img[y0:y1, x0:x1], ov[y0:y1, x0:x1], sil[y0:y1, x0:x1]]))
        tt = np.vstack([render.turntable([self.cut_local], [(200, 200, 200)]),
                        render.turntable([model_local], [(60, 140, 255)])])
        ext = np.c_[model_local.vertices.min(0), model_local.vertices.max(0)]
        fiou = fit.footprint_iou(model_local, self.P)
        m = {"ious": ious, "iou": float(np.mean(ious)) if ious else 0.0, "median_m": float(np.median(d)),
             "p90_m": float(np.percentile(d, 90)), "footprint_iou": fiou, "faces": int(len(model_local.faces)),
             "extents": ext.tolist()}
        # One unit for all three errors: metres. A uniform boundary error d changes the IoU of a shape
        # with area A and perimeter L by about d L / A, so (1 - IoU) A / L is the boundary error the
        # IoU implies (in pixels for silhouettes, times depth / focal length for metres).
        m["boundary_m"] = float(np.mean(sil_m)) if sil_m else 0.0
        hull = ConvexHull(self.P[:, :2])
        m["footprint_m"] = (1 - fiou) * hull.volume / hull.area  # 2D hull: volume = area, area = perimeter
        m["score"] = max(m["median_m"], m["boundary_m"], m["footprint_m"])
        m["over_budget"] = m["faces"] > self.budget
        # physical checks: the object stands by itself on flat ground (centre of mass and every point move
        # less than ACCURACY_M), and it does not fill space where another object's surface was scanned
        # (deeper than ACCURACY_M)
        from . import stability
        st = stability.check(model_local)
        m["stands"] = bool(st.get("stable"))
        m["stands_how"] = st.get("how") or st.get("error", "")
        intr = {}
        if len(self.others):
            near = ((self.others >= model_local.bounds[0]) & (self.others <= model_local.bounds[1])).all(1)
            if near.any():
                depth = trimesh.proximity.signed_distance(model_local, self.others[near])  # + inside
                for l in np.unique(self.others_lab[near]):
                    dmax = float(depth[self.others_lab[near] == l].max())
                    if dmax > spec.ACCURACY_M:
                        intr[self.names[l] if self.names else str(l)] = dmax
        m["intrudes"] = intr
        m["top_offset_m"] = top_offset(model_local, self.P)
        m["violations"] = int(not m["stands"]) + int(bool(intr))  # triangle count is reported, not judged
        return m, tiles, tt


def support_from_scan(Pd: np.ndarray, S: np.ndarray) -> float:
    """Height of the surface an object rests on, from scans only (desk frame). The support is hidden under
    the object, so: for each of the object's scanned points, the nearest point of the support's scan in
    plan view; the median of their heights. It cannot be above the object's own lowest scanned points
    (1st percentile, as for the extents) nor below the ground."""
    from scipy.spatial import cKDTree
    _, idx = cKDTree(S[:, :2]).query(Pd[:, :2])
    return float(np.clip(np.median(S[idx, 2]), 0.0, np.percentile(Pd[:, 2], 1)))


def top_offset(model_local: trimesh.Trimesh, P: np.ndarray) -> float | None:
    """How far the model's upward-facing surfaces are above (+) the scanned surface they correspond to
    (object frame, metres): the median over scan points whose nearest model face faces up (normal within
    45 degrees of +z) of model height minus scan height. None if no such points."""
    q, _, tri = trimesh.proximity.closest_point(model_local, P)
    up = model_local.face_normals[tri][:, 2] > np.cos(np.pi / 4)
    if not up.any():
        return None
    return float(np.median(q[up, 2] - P[up, 2]))


def support_from_model(Pd: np.ndarray, support: trimesh.Trimesh, n: int = 300) -> float | None:
    """Height of the support model's top under the object's footprint (desk frame): cast rays
    straight down from above at the object's points; median of the first hits."""
    rng = np.random.default_rng(0)
    xy = Pd[rng.choice(len(Pd), min(n, len(Pd)), replace=False), :2]
    origins = np.c_[xy, np.full(len(xy), support.bounds[1, 2] + 1.0)]
    locs, idx, _ = support.ray.intersects_location(origins, np.tile([0, 0, -1.0], (len(xy), 1)), multiple_hits=False)
    if not len(locs):
        return None
    return float(np.median(locs[:, 2]))


def layers(run_dir: Path, names: list[str]) -> list[list[str]]:
    """Objects grouped so each rests only on the desk or on objects of earlier groups."""
    sp = load_supports_json(run_dir)
    def depth(n, seen=()):
        on = sp.get(n, GROUND)
        return 0 if on == GROUND or on in seen else 1 + depth(on, seen + (n,))
    d = {n: depth(n) for n in names}
    return [[n for n in names if d[n] == k] for k in range(max(d.values()) + 1)] if d else []


def carried_scan(run_dir: Path, name: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Like `carried`, from the scans of the objects resting on `name` (directly or through a stack):
    (name, centroid of its scanned surface, scan vertices), world coordinates."""
    sp = load_supports_json(run_dir)
    out, frontier = [], [name]
    while frontier:
        b = frontier.pop()
        for a, on in sp.items():
            if on == b and a != name and all(a != o[0] for o in out):
                p = run_dir / "segment" / f"obj_{a}.ply"
                if p.exists():
                    V = np.asarray(o3d.io.read_triangle_mesh(str(p)).vertices)
                    out.append((a, V.mean(0), V))
                frontier.append(a)
    return out


def carried(run_dir: Path, name: str, mode: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Objects resting on `name`, directly or through a stack: (name, centre of mass, vertices),
    world coordinates, from their current models of this variant."""
    sp = load_supports_json(run_dir)
    out, frontier = [], [name]
    while frontier:
        b = frontier.pop()
        for a, on in sp.items():
            if on == b and a != name and all(a != o[0] for o in out):
                p = run_dir / f"fit_{mode}" / f"{a}.ply"
                if p.exists():
                    m = trimesh.load(p, process=False)
                    com = m.center_mass if m.is_watertight and m.volume > 0 else m.vertices.mean(0)
                    out.append((a, np.asarray(com), np.asarray(m.vertices)))
                frontier.append(a)
    return out


def carries_text(ctx) -> str:
    """Prompt lines saying what rests on this object, in its own frame."""
    if not getattr(ctx, "carried", None):
        return ""
    inv = np.linalg.inv(ctx.T)
    lines = []
    for n, com, V in ctx.carried:
        c = trimesh.transform_points(com[None], inv)[0]
        v = trimesh.transform_points(V, inv)
        lines.append(f"  {n}: centre of mass at x {c[0]:+.3f}, y {c[1]:+.3f}; footprint x {v[:, 0].min():+.3f}.."
                     f"{v[:, 0].max():+.3f}, y {v[:, 1].min():+.3f}..{v[:, 1].max():+.3f}")
    return ("\nResting on this object (directly, or on top of something that rests on it), in this frame:\n"
            + "\n".join(lines) + "\nReal objects rest stably, so this object's top must reach under each of "
            "those centres of mass, with a margin of a few centimetres. Where the photos do not show this object "
            "there (hidden behind or under other things), extend it so that it does, keeping its real shape.")


def shared_names(run_dir: Path) -> list[str]:
    return [it["name"] for it in json.loads((run_dir / "segment" / "objects.json").read_text())]


def _rng(a, b):
    return f"{a:+.3f}..{b:+.3f}"


def scan_payload(ctx: ObjectContext, max_tris: int = spec.MAX_SCAN_TRIANGLES) -> dict:
    """The object's scan cut in its own frame, decimated for sending to Blender."""
    m = ctx.cut_local
    o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices), o3d.utility.Vector3iVector(m.faces))
    if len(m.faces) > max_tris:
        o = o.simplify_quadric_decimation(max_tris)
    o.remove_unreferenced_vertices()
    return {"vertices": np.asarray(o.vertices).round(5).tolist(), "faces": np.asarray(o.triangles).tolist()}


def rebuild(ctx: ObjectContext, out_dir: Path, rounds: int = 5, mode: str = "cad",
            llm_model: str = llm.MODEL, notes: str = "") -> dict:
    """notes: text put in front of the first round (e.g. a reviewer's findings on an earlier build)."""
    import modal
    runners = {"build123d": modal.Function.from_name("real2sim", "cad_run"),
               "blender": modal.Function.from_name("real2sim", "blender_scan")}
    photos = ctx.photos()
    (x0, y0, _), (x1, y1, z1) = ctx.ext
    z0 = ctx.ext[0][2]
    base = dict(name=ctx.name, description=ctx.item["description"], x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1,
                lx=x1 - x0, ly=y1 - y0, lz=z1 - z0, budget=ctx.budget,
                support="the ground" if ctx.rests_on == GROUND else f"{ctx.rests_on}, whose top is {1000 * ctx.support:.0f} mm above the ground",
                acc_mm=1000 * spec.ACCURACY_M, min_mm=max(1.0, 1000 * ctx.res),
                carries=carries_text(ctx))
    scan = scan_payload(ctx) if mode == "c" else None
    prompt = {"c": PROMPT_C, "cad": PROMPT_CAD}.get(mode, PROMPT)
    base["tol_mm"] = 1000 * ctx.res  # tessellation tolerance (cad): the scene's resolution
    if scan:
        base["scan_tris"] = len(scan["faces"])
    hist, best, prev = [], None, None
    u0 = dict(llm.usage)
    t_blender = 0.0
    for r in range(1, rounds + 1):
        content = []
        for n, ph in enumerate(photos):
            content += [{"type": "text", "text": f"Photo {n + 1} (object outlined in yellow), {ctx.view_text(n)}:"},
                        llm.image_block(ph)[0]]
        fb = notes if r == 1 else ""
        if prev is not None:
            pm = prev["metrics"]
            if pm:
                for n, tile in enumerate(prev["tiles"]):
                    content += [{"type": "text", "text": f"View {n + 1}: photo | model in photo | silhouettes"},
                                llm.image_block(tile)[0]]
                content += [{"type": "text", "text": "Reference scan (top) vs your model (bottom):"},
                            llm.image_block(prev["tt"])[0]]
                e = np.array(pm["extents"])
                fb = FEEDBACK.format(
                    round=r - 1, ious=[round(v, 2) for v in pm["ious"]], med=1000 * pm["median_m"],
                    p90=1000 * pm["p90_m"], fiou=pm["footprint_iou"], faces=pm["faces"],
                    budget_note="" if mode == "cad" else f" (budget {ctx.budget})",
                    mx=_rng(*e[0]), my=_rng(*e[1]), mz=_rng(*e[2]), sx=_rng(x0, x1), sy=_rng(y0, y1),
                    sz=_rng(z0, z1), history=hist_text(hist), error="", code=prev["code"],
                    physical=physical_text(pm), top=top_text(pm, ctx))
            else:
                fb = (f"PREVIOUS ATTEMPT (round {r - 1}) FAILED:\n{prev['error']}\n"
                      f"History: {hist_text(hist)}\nPrevious script:\n```python\n{prev['code']}\n```\nFix it.")
        content.append({"type": "text", "text": prompt.format(**base, feedback=fb)})
        att = llm.parse(content, Attempt, effort="high", max_tokens=32000, model=llm_model)
        if att is None:
            break
        if att.stop and best is not None:
            hist.append({"round": r, "stopped": True})
            break
        t0 = time.time()
        try:
            tool = att.tool if mode == "cad" else "blender"
            res = (runners["build123d"].remote(att.code, ctx.res) if tool == "build123d"
                   else runners["blender"].remote(att.code, scan))
        except Exception as e:  # noqa: BLE001  (timeout, container failure): a failed round, not a lost object
            res = {"ok": False, "error": f"The script did not finish: {type(e).__name__}: {str(e)[:300]}. "
                                         "Keep the script simpler and faster."}
        t_blender += time.time() - t0
        rec = {"round": r, "plan": att.plan, "code": att.code, "tool": tool}
        if not res["ok"]:
            rec.update(error=res["error"], metrics=None)
            hist.append({"round": r, "error": res["error"][-300:]})
            prev = rec
            continue
        model = trimesh.Trimesh(np.array(res["vertices"]), np.array(res["faces"]), process=True)
        if tool == "build123d":
            model = drop_tessellation_strays(model)
        m, tiles, tt = ctx.evaluate(model)
        rec.update(metrics=m, tiles=tiles, tt=tt, error="")
        hist.append({"round": r, "tool": tool, "iou": round(m["iou"], 3), "median_mm": round(1000 * m["median_m"], 1),
                     "faces": m["faces"], "score": m["score"]})
        if best is None or (m["violations"], m["score"]) < (best["metrics"]["violations"], best["metrics"]["score"]):
            best = {**rec, "model": model}
        prev = rec
    used = {k: llm.usage[k] - u0[k] for k in u0}  # approximate under threads; total is exact
    rep = {"name": ctx.name, "llm_model": llm_model, "support_m": ctx.support, "support_note": ctx.support_note, "views": ctx.views,
           "history": hist, "budget": ctx.budget,
           "blender_s": t_blender}
    if best is not None:
        mw = best["model"].copy()
        mw.apply_transform(ctx.T)
        mw.export(out_dir / f"{ctx.name}.ply")
        (out_dir / f"{ctx.name}.py").write_text(best["code"])
        cv2.imwrite(str(out_dir / f"{ctx.name}_views.jpg"), _stack(best["tiles"] + [best["tt"]]))
        rep.update(best_round=best["round"], plan=best["plan"], tool=best["tool"],
                   metrics={k: v for k, v in best["metrics"].items()})
    rep["claude_calls_est"] = used
    return rep


def drop_tessellation_strays(m: trimesh.Trimesh, tol: float = 1e-6) -> trimesh.Trimesh:
    """OpenCASCADE's tessellation of some faces (lofts) leaves loose triangles lying exactly on a
    solid's surface. Pieces that are not closed and lie within `tol` (numerical, 1 micrometre) of a
    closed piece are such leftovers and are dropped; anything else is kept and judged as built."""
    parts = m.split(only_watertight=False)
    closed = [q for q in parts if q.is_watertight]
    if not closed or len(closed) == len(parts):
        return m
    keep = list(closed)
    for q in parts:
        if q.is_watertight:
            continue
        c = q.triangles_center
        if not any(np.abs(trimesh.proximity.signed_distance(s, c)).max() < tol for s in closed):
            keep.append(q)
    return trimesh.util.concatenate(keep)


def top_text(m, ctx) -> str:
    o = m.get("top_offset_m")
    if o is None:
        return "not measurable (no upward-facing surface near the scan)"
    s = f"{1000 * abs(o):.1f} mm {'above' if o > 0 else 'below'} the scanned surface (median)"
    if getattr(ctx, "is_support", False):
        s += (f"; other objects rest on this one, so its upward-facing surfaces must match the scan to within "
              f"{1000 * ctx.res:.1f} mm (the scan's resolution), or everything on it floats or sinks")
    return s


def physical_text(m) -> str:
    out = ["standing alone on flat ground it is stable" if m["stands"] else
           f"standing alone on flat ground it is NOT stable: {m['stands_how']}; the real object stands still, "
           "so fix its base or mass distribution"]
    for n, d in m["intrudes"].items():
        out.append(f"it fills space where {n} was scanned, up to {1000 * d:.0f} mm deep: the real objects "
                   "do not overlap, so remove that part (it was probably not seen and guessed too large)")
    return "; ".join(out) + "."


def hist_text(hist):
    return "; ".join(f"{h['round']}: " + ("error" if "error" in h else f"{h['iou']}, {h['median_mm']}, {h['faces']}")
                     for h in hist if "stopped" not in h) or "none"


def _stack(imgs, width=900):
    rs = [cv2.resize(im, (width, max(1, int(im.shape[0] * width / im.shape[1])))) for im in imgs]
    return np.vstack(rs)


def run(run_dir: Path, rounds: int = 5, only: list[str] | None = None, workers: int = 12,
        mode: str = "cad") -> dict:
    """mode 'cad' (default): build in build123d, or Blender where Claude chooses; 'a': Blender from
    primitives; 'c': repair the object's scan in Blender."""
    seg = run_dir / "segment"
    out = run_dir / f"fit_{mode}"
    out.mkdir(exist_ok=True)
    items = json.loads((seg / "objects.json").read_text())
    L = np.load(seg / "labels.npz")
    mesh = o3d.io.read_triangle_mesh(str(run_dir / "reference.ply"))
    poses = Poses.load(run_dir / "poses.npz")
    lab = np.load(seg / "masks.npz")["lab"]
    shared = (mesh, poses, lab, L["label"], fit.desk_frame(L["plane_n"], float(L["plane_d"])))
    todo = [(k, it) for k, it in enumerate(items)
            if (seg / f"obj_{it['name']}.ply").exists() and (only is None or it["name"] in only)]
    u0, t0 = dict(llm.usage), time.time()

    def one(a):
        k, it = a
        try:
            ctx = ObjectContext(run_dir, k, it, shared, mode=mode, building=True)
            ctx.carried = carried(run_dir, it["name"], mode)
            ctx.names = [x["name"] for x in items]
            return it["name"], rebuild(ctx, out, rounds, mode)
        except Exception as e:  # noqa: BLE001
            import traceback
            return it["name"], {"name": it["name"], "error": traceback.format_exc()[-2000:]}

    reps = {}
    by_name = {it["name"]: (k, it) for k, it in todo}
    for group in layers(run_dir, list(by_name)):  # supports first, so what rests on them sits on their models
        with ThreadPoolExecutor(workers) as ex:
            reps.update(dict(ex.map(one, [by_name[n] for n in group])))
    used = {k: llm.usage[k] - u0[k] for k in u0}
    prev = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() and only else {}
    report = {**prev.get("objects", {}), **reps}
    summary = {"objects": report, "claude": {**used, "usd": llm.cost(used)}, "wall_s": time.time() - t0,
               "blender_s": sum(r.get("blender_s", 0) for r in reps.values())}
    (out / "report.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary
