"""Phase 2 scoring: compare variants (a) (Claude + Blender), (b) (primitive fit) and (c) (Claude
from the scan) on the same measures.

- surface distance: median distance from the reference cut to the model (one-sided: the cut is
  what the camera saw).
- silhouette IoU on held-out frames (one in HOLDOUT_EVERY, never shown to Claude); the model is drawn into the frame with the rest of the reference scene as occluder.
- size error on hand-measured objects.
- faces per object.
- PSNR of the re-rendered frame (reference background + objects in a flat colour: textures are
  Phase 3) against the photo, on the held-out frames.
Physics is tested in physics.py.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh

from . import agent_build, fit, render, spec
from .geometry import Poses


def heldout_frames(n_frames: int) -> list[int]:
    """One frame in HOLDOUT_EVERY, never shown to Claude and never used for textures."""
    return list(range(1, n_frames, spec.HOLDOUT_EVERY))


def heldout_views(ctx):
    """The held-out frames in which this object appears."""
    return [i for i in heldout_frames(len(ctx.lab)) if (ctx.lab[i] == ctx.k).any()]


def silhouette_iou(ctx, model_local, views):
    Vw = trimesh.transform_points(model_local.vertices, ctx.T)
    H, W = ctx.lab.shape[1:]
    ious = []
    for i in views:
        K = render.full_K(ctx.poses, i, W, H)
        gid, *_ = render.cast_behind([(Vw, model_local.faces)], ctx.rest, ctx.res, K, ctx.poses.ext4(i), W, H)
        mod, ph = gid == 0, ctx.lab[i] == ctx.k
        ious.append(float((mod & ph).sum() / max((mod | ph).sum(), 1)))
    return float(np.mean(ious)) if ious else float("nan")


def measure(model_local, P, ctx):
    d = fit.distances(model_local, ctx.P)
    e = model_local.vertices.max(0) - model_local.vertices.min(0)
    return {"median_m": float(np.median(d)), "p90_m": float(np.percentile(d, 90)),
            "faces": int(len(model_local.faces)), "extent_m": e.tolist(),
            "watertight": bool(model_local.is_watertight)}





def size_of(m, what):
    e = m["extent_m"]
    return e[2] if what == "height" else max(e[0], e[1])


def mean_colours(ctx_list, frames):
    """Mean photo colour (BGR) of each object over its mask."""
    out = {}
    for ctx in ctx_list:
        acc, n = np.zeros(3), 0
        for i in range(len(frames)):
            m = ctx.lab[i] == ctx.k
            if m.any():  # pixel-weighted mean: small masks count little by themselves
                img = cv2.imread(str(frames[i]))
                acc += img[m].sum(0)
                n += m.sum()
        out[ctx.name] = acc / max(n, 1)
    return out


def scene_psnr(ref_bg, bg_colours, models_world, colours, poses, frames, views, H, W):
    """Ray-cast background (vertex colours) + flat-coloured objects; PSNR over the frame."""
    Vb, Fb = ref_bg
    vals = []
    for i in views:
        K = render.full_K(poses, i, W, H)
        scene = o3d.t.geometry.RaycastingScene()
        ids = [scene.add_triangles(render._tmesh(Vb, Fb))]
        for m in models_world:
            ids.append(scene.add_triangles(render._tmesh(m.vertices, m.faces)))
        rays = scene.create_rays_pinhole(o3d.core.Tensor(K, o3d.core.float64),
                                         o3d.core.Tensor(poses.ext4(i), o3d.core.float64), W, H)
        r = scene.cast_rays(rays)
        gid = r["geometry_ids"].numpy().astype(np.int64)
        prim = r["primitive_ids"].numpy().astype(np.int64)
        uv = r["primitive_uvs"].numpy()
        img = cv2.imread(str(frames[i])).astype(np.float64)
        out = np.zeros_like(img)
        bg = gid == ids[0]
        tri = Fb[prim[bg]]
        w = np.c_[1 - uv[bg].sum(1), uv[bg]]
        out[bg] = (bg_colours[tri] * w[:, :, None]).sum(1)
        for g, c in zip(ids[1:], colours):
            out[gid == g] = c
        miss = ~np.isin(gid, ids)
        out[miss] = img[miss]  # nothing to compare where nothing was reconstructed
        mse = ((out - img) ** 2).mean()
        vals.append(10 * np.log10(255 ** 2 / max(mse, 1e-9)))
    return float(np.mean(vals))


def convex_parts(m: trimesh.Trimesh, max_parts: int = 12) -> list[trimesh.Trimesh]:
    """Convex pieces for collision (MuJoCo collides with each mesh's convex hull), with CoACD at
    its default concavity threshold. CoACD's preprocessing remeshes on a coarse grid, which can
    inflate thin objects, so it is skipped for closed meshes; and the result must stay within the
    accuracy target of the model: no piece sticks out by more than ACCURACY_M, and the pieces add
    at most a layer ACCURACY_M thick over the model's surface. Otherwise one hull per part.
    max_parts bounds simulation cost, not accuracy."""
    def fallback():
        return [p.convex_hull for p in m.split(only_watertight=False) if len(p.faces) >= 4] or [m.convex_hull]

    def ok(parts):
        if not parts:
            return False
        hv = np.vstack([p.vertices for p in parts])
        if np.abs(np.c_[hv.min(0), hv.max(0)].T - m.bounds).max() > spec.ACCURACY_M:
            return False
        if m.is_watertight and abs(m.volume) > 1e-9:
            return sum(p.volume for p in parts) <= abs(m.volume) + m.area * spec.ACCURACY_M
        return True

    try:
        import coacd
    except ImportError:
        return fallback()
    for mode in (["off", "auto"] if m.is_watertight else ["auto"]):
        try:
            res = coacd.run_coacd(coacd.Mesh(m.vertices, m.faces), max_convex_hull=max_parts, preprocess_mode=mode)
        except Exception:  # noqa: BLE001
            continue
        parts = [p for p in (trimesh.Trimesh(v, f) for v, f in res) if len(p.faces) >= 4 and p.volume > 1e-9]
        if ok(parts):
            return parts
    return fallback()


def depenetrate(model, data, passes: int = 300, tol: float = 0.0005):
    """Scanned objects overlap a little (each other and the desk). Push overlapping objects apart
    along the contact normal (all of it onto the free object when the other is the desk, half each
    otherwise) until nothing penetrates more than `tol`. Child bodies (joints) move with their root
    object. Returns each body's total shift (m), indexed like bodies 1..nbody-1."""
    import mujoco
    nb = model.nbody - 1
    roots = [b for b in range(1, model.nbody) if model.body_parentid[b] == 0 and model.body_jntnum[b] > 0
             and model.jnt_type[model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE]
    adr = {b: model.jnt_qposadr[model.body_jntadr[b]] for b in roots}
    start = data.qpos.copy()
    for _ in range(passes):
        mujoco.mj_forward(model, data)
        push = {}
        for c in data.contact[:data.ncon]:
            if c.dist >= -tol:
                continue
            n = c.frame[:3]  # from geom1 towards geom2
            r1, r2 = (model.body_rootid[model.geom_bodyid[g]] for g in (c.geom1, c.geom2))
            if r1 == r2:
                continue
            dep = -c.dist + 1e-4
            for r, sgn in ((r1, -1), (r2, 1)):
                if r not in adr:
                    continue
                share = 1.0 if (r1 not in adr or r2 not in adr) else 0.5
                v = sgn * share * dep * n
                cur = push.get(r, np.zeros(3))
                push[r] = np.where(np.abs(v) > np.abs(cur), v, cur)
        if not push:
            break
        for r, v in push.items():
            data.qpos[adr[r]:adr[r] + 3] += v
    data.qvel[:] = 0
    shift = np.zeros(nb)
    for b in range(1, model.nbody):
        r = model.body_rootid[b]
        if r in adr:
            shift[b - 1] = np.linalg.norm(data.qpos[adr[r]:adr[r] + 3] - start[adr[r]:adr[r] + 3])
    return shift


def run(run_dir: Path) -> dict:
    seg = run_dir / "segment"
    items = json.loads((seg / "objects.json").read_text())
    L = np.load(seg / "labels.npz")
    mesh = o3d.io.read_triangle_mesh(str(run_dir / "reference.ply"))
    poses = Poses.load(run_dir / "poses.npz")
    lab = np.load(seg / "masks.npz")["lab"]
    T_desk = fit.desk_frame(L["plane_n"], float(L["plane_d"]))
    shared = (mesh, poses, lab, L["label"], T_desk)
    frames = sorted((run_dir / "frames_full").glob("*.jpg"))

    variants = [v for v in ("a", "b", "c", "cad") if (run_dir / f"fit_{v}" / "report.json").exists()]
    known = spec.measurements(run_dir)
    ctxs, rows = [], {}
    for k, it in enumerate(items):
        if not (seg / f"obj_{it['name']}.ply").exists():
            rows[it["name"]] = {"found": False}
            continue
        ctx = agent_build.ObjectContext(run_dir, k, it, shared, mode="c" if "c" in variants else variants[0])
        ctxs.append(ctx)
        held = heldout_views(ctx)
        inv = np.linalg.inv(ctx.T)
        row = {"found": True, "shape_hint": it["shape"], "heldout_views": held}
        for var, d in ((v, run_dir / f"fit_{v}") for v in variants):
            p = d / f"{it['name']}.ply"
            if not p.exists():
                row[var] = None
                continue
            ml = trimesh.load(p, process=False)
            ml.apply_transform(inv)
            m = measure(ml, ctx.P, ctx)
            m["iou_heldout"] = silhouette_iou(ctx, ml, held)
            m["iou_fit_views"] = silhouette_iou(ctx, ml, ctx.views)
            row[var] = m
        if it["name"] in known:
            what, true = known[it["name"]]
            row["known"] = {"what": what, "true_m": true}
            for var in variants:
                if row[var]:
                    row["known"][f"{var}_error_mm"] = 1000 * (size_of(row[var], what) - true)
        rows[it["name"]] = row

    # scene level: PSNR and MuJoCo per variant
    Vr, Fr = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    bg_F = Fr[~(L["label"][Fr] >= 0).all(1)]
    bg_col = np.asarray(mesh.vertex_colors)[:, ::-1] * 255  # RGB -> BGR like cv2
    cols = mean_colours(ctxs, frames)
    H, W = lab.shape[1:]
    psnr_views = heldout_frames(len(frames))
    scene = {}
    for var in variants:
        world, cl = [], []
        for ctx in ctxs:
            p = run_dir / f"fit_{var}" / f"{ctx.name}.ply"
            if not p.exists():
                continue
            mw = trimesh.load(p, process=False)
            world.append(mw)
            cl.append(cols[ctx.name])
        t0 = time.time()
        # physics is tested on the chosen variant by physics.py (Phase 3), with real materials
        scene[var] = {"psnr_db": scene_psnr((Vr, bg_F), bg_col, world, cl, poses, frames, psnr_views, H, W),
                      "objects": len(world)}
        scene[var]["sim_s"] = time.time() - t0
    out = {"objects": rows, "scene": scene}
    (run_dir / "phase2_scores.json").write_text(json.dumps(out, indent=1, default=float))
    return out
