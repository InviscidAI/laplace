"""Stage 5: textures from the real photos.

Each object's model is UV-unwrapped (xatlas). Every texel is a point on the model's surface. A frame
sees it if the ray from the camera to the point first hits this object at the point (all models
plus the background scan occlude) and the point falls inside the object's SAM mask. The texel takes
its colour from the frame that sees it in most detail (most photo pixels per square metre of
surface: cos(angle) / distance^2). The texel size is the finest detail any frame resolves on the
object. Texels no frame sees are filled from their surroundings. Held-out frames (one in
HOLDOUT_EVERY) are never used, so they can score the re-rendered views.

Writes sim/textures/<name>.obj/.mtl/.png (object frame) and sim/scene.glb (desk frame, one node
per object, plus the background scan).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh
import xatlas

from . import physics, render, spec
from .score import heldout_frames as heldout


def unwrap(m: trimesh.Trimesh):
    vmap, idx, uv = xatlas.parametrize(m.vertices.astype(np.float32), m.faces.astype(np.uint32))
    return m.vertices[vmap], idx.astype(np.int64), uv.astype(np.float64)


def atlas_size(area_m2: float, UV, F, texel_m: float, max_size: int = 4096) -> int:
    """Square atlas (power of two) with texels of texel_m on the surface, given how much of the
    unit square the UV charts cover. max_size bounds memory, not quality."""
    t = UV[F]
    used = 0.5 * np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1])
                        - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1])).sum()
    s = np.sqrt(area_m2 / max(used, 1e-9)) / texel_m
    return int(min(max_size, 2 ** np.ceil(np.log2(max(s, 1)))))


def texels(V, F, UV, S):
    """Rasterise the UV layout: texel (row, col), its 3D point and its triangle's index."""
    rows, cols, pts, tri = [], [], [], []
    px = UV * S
    for f, (a, b, c) in enumerate(F):
        p = px[[a, b, c]]
        lo = np.floor(p.min(0)).astype(int)
        hi = np.ceil(p.max(0)).astype(int)
        xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        q = np.c_[xs.ravel() + 0.5, ys.ravel() + 0.5]
        T = np.array([p[1] - p[0], p[2] - p[0]]).T
        if abs(np.linalg.det(T)) < 1e-12:
            continue
        l12 = np.linalg.solve(T, (q - p[0]).T).T
        w = np.c_[1 - l12.sum(1), l12]
        inside = (w >= -1e-9).all(1)  # texel centres inside the triangle; gutters are filled later
        if not inside.any():
            continue
        w = np.clip(w[inside], 0, None)
        w /= w.sum(1, keepdims=True)
        cols.append(xs.ravel()[inside])
        rows.append(S - 1 - ys.ravel()[inside])  # v up in UV, rows down in images
        pts.append(w @ V[[a, b, c]])
        tri.append(np.full(inside.sum(), f))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    ok = (rows >= 0) & (rows < S) & (cols >= 0) & (cols < S)
    return rows[ok], cols[ok], np.concatenate(pts)[ok], np.concatenate(tri)[ok]


def _bilinear(img, u, v):
    h, w = img.shape[:2]
    u = np.clip(u, 0, w - 1.001)
    v = np.clip(v, 0, h - 1.001)
    u0, v0 = u.astype(int), v.astype(int)
    du, dv = (u - u0)[:, None], (v - v0)[:, None]
    return (img[v0, u0] * (1 - du) * (1 - dv) + img[v0, u0 + 1] * du * (1 - dv)
            + img[v0 + 1, u0] * (1 - du) * dv + img[v0 + 1, u0 + 1] * du * dv)


def background(run_dir: Path):
    seg = run_dir / "segment"
    L = np.load(seg / "labels.npz")
    mesh = o3d.io.read_triangle_mesh(str(run_dir / "reference.ply"))
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    Fb = F[~(L["label"][F] >= 0).all(1)]
    return V, Fb, np.asarray(mesh.vertex_colors)


def run(run_dir: Path, blend: bool = True) -> dict:
    out = run_dir / "sim" / "textures"
    out.mkdir(parents=True, exist_ok=True)
    items, ctxs, T_desk = physics.load(run_dir)
    any_ctx = next(iter(ctxs.values()))
    poses, lab, frames = any_ctx.poses, any_ctx.lab, any_ctx.frames
    S_, Hf, Wf = lab.shape
    held = set(heldout(S_))
    use = [i for i in range(S_) if i not in held]
    imgs = {i: cv2.imread(str(frames[i])).astype(np.float32) for i in use}
    Ks = {i: render.full_K(poses, i, Wf, Hf) for i in use}
    centres = {i: -poses.extrinsic[i, :, :3].T @ poses.extrinsic[i, :, 3] for i in use}

    objs = {}
    for name, ctx in ctxs.items():
        m = physics.local_model(run_dir, ctx)
        V, F, UV = unwrap(m)
        objs[name] = {"k": ctx.k, "T": ctx.T, "V": V, "F": F, "UV": UV, "area": m.area,
                      "Vw": trimesh.transform_points(V, ctx.T)}
    Vb, Fb, Cb = background(run_dir)
    names = list(objs)
    scene = o3d.t.geometry.RaycastingScene()
    gids = [scene.add_triangles(render._tmesh(objs[n]["Vw"], objs[n]["F"])) for n in names]
    scene.add_triangles(render._tmesh(Vb, Fb))

    report = {}
    for j, name in enumerate(names):
        o = objs[name]
        # texel size: the finest photo pixel footprint on this object (depth / focal length), over
        # the frames in which it appears
        foot = []
        for i in use:
            if (lab[i] == o["k"]).any():
                z = (o["Vw"] @ poses.extrinsic[i, :, :3].T + poses.extrinsic[i, :, 3])[:, 2]
                if (z > 0).any():
                    foot.append(np.median(z[z > 0]) / Ks[i][0, 0])
        texel = min(foot) if foot else spec.resolution(run_dir)
        S = atlas_size(o["area"], o["UV"], o["F"], texel)
        r, c, P, tri = texels(o["V"], o["F"], o["UV"], S)
        Pw = trimesh.transform_points(P, o["T"])
        fn = np.cross(o["Vw"][o["F"][:, 1]] - o["Vw"][o["F"][:, 0]], o["Vw"][o["F"][:, 2]] - o["Vw"][o["F"][:, 0]])
        fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
        N = fn[tri]
        best = np.zeros(len(P))
        col = np.zeros((len(P), 3))
        wsum = np.zeros(len(P))
        for i in use:
            K = Ks[i]
            R_, t_ = poses.extrinsic[i, :, :3], poses.extrinsic[i, :, 3]
            cam = Pw @ R_.T + t_
            z = cam[:, 2]
            u = K[0, 0] * cam[:, 0] / np.maximum(z, 1e-9) + K[0, 2]
            v = K[1, 1] * cam[:, 1] / np.maximum(z, 1e-9) + K[1, 2]
            cand = np.where((z > 0) & (u >= 0) & (u <= Wf - 1) & (v >= 0) & (v <= Hf - 1))[0]
            if not len(cand):
                continue
            inmask = lab[i][np.round(v[cand]).astype(int), np.round(u[cand]).astype(int)] == o["k"]
            cand = cand[inmask]
            if not len(cand):
                continue
            d = Pw[cand] - centres[i]
            dist = np.linalg.norm(d, axis=1)
            rays = np.c_[np.tile(centres[i], (len(cand), 1)), d / dist[:, None]].astype(np.float32)
            hit = scene.cast_rays(o3d.core.Tensor(rays))
            first = (hit["geometry_ids"].numpy() == gids[j]) & (np.abs(hit["t_hit"].numpy() - dist) < texel)
            cand, dist = cand[first], dist[first]
            cosang = np.clip((N[cand] * (-d[first] / dist[:, None])).sum(1), 0, 1)
            detail = cosang / dist ** 2
            if blend:  # every frame that sees the texel, weighted by the detail it resolves
                ok = detail > 0
                cs_ = cand[ok]
                col[cs_] += detail[ok, None] * _bilinear(imgs[i], u[cs_], v[cs_])
                wsum[cs_] += detail[ok]
                best[cs_] = np.maximum(best[cs_], detail[ok])
            else:      # only the frame that resolves it best
                better = detail > best[cand]
                sel = cand[better]
                best[sel] = detail[better]
                col[sel] = _bilinear(imgs[i], u[sel], v[sel])
        if blend:
            col /= np.maximum(wsum, 1e-30)[:, None]
        tex = np.zeros((S, S, 3), np.float32)
        seen = best > 0
        tex[r[seen], c[seen]] = col[seen]
        known = np.zeros((S, S), np.uint8)
        known[r[seen], c[seen]] = 1
        chart = np.zeros((S, S), np.uint8)
        chart[r, c] = 1
        img = tex.clip(0, 255).astype(np.uint8)
        if known.any():  # unseen texels and chart gutters: grown inward from the nearest seen texels
            img = cv2.inpaint(img, (1 - known).astype(np.uint8), 1, cv2.INPAINT_TELEA)
        cv2.imwrite(str(out / f"{name}.png"), img)
        write_obj(out / f"{name}.obj", o["V"], o["F"], o["UV"], f"{name}.png")
        report[name] = {"atlas": S, "texel_mm": 1000 * texel, "texels": int(len(P)),
                        "seen_frac": float(seen.mean()), "chart_frac": float(chart.mean())}
    glb(run_dir, objs, T_desk, out, (Vb, Fb, Cb))
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


def write_obj(path: Path, V, F, UV, texture: str) -> None:
    """OBJ + its own MTL (named after the object) with one texture."""
    name = path.stem
    (path.parent / f"{name}.mtl").write_text(
        f"newmtl {name}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd {texture}\n")
    lines = [f"mtllib {name}.mtl", f"o {name}"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in V]
    lines += [f"vt {u:.6f} {v:.6f}" for u, v in UV]
    lines.append(f"usemtl {name}")
    lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in F]
    path.write_text("\n".join(lines) + "\n")


def load_obj(path: Path):
    """(V, F, UV) from write_obj's files."""
    V, UV, F = [], [], []
    for ln in path.read_text().splitlines():
        if ln.startswith("v "):
            V.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("vt "):
            UV.append([float(x) for x in ln.split()[1:3]])
        elif ln.startswith("f "):
            F.append([int(t.split("/")[0]) - 1 for t in ln.split()[1:4]])
    return np.array(V), np.array(F), np.array(UV)


def _pil(img_bgr):
    from PIL import Image
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def glb(run_dir: Path, objs: dict, T_desk, tex_dir: Path, bg) -> None:
    """sim/scene.glb in desk coordinates: one node per object (textured) plus 'background'."""
    Dinv = np.linalg.inv(T_desk)
    sc = trimesh.Scene()
    for name, o in objs.items():
        img = cv2.imread(str(tex_dir / f"{name}.png"))
        tm = trimesh.Trimesh(o["V"], o["F"], process=False,
                             visual=trimesh.visual.TextureVisuals(uv=o["UV"], image=_pil(img)))
        sc.add_geometry(tm, node_name=name, geom_name=name, transform=Dinv @ o["T"])
    Vb, Fb, Cb = bg
    used = np.unique(Fb)
    remap = np.full(len(Vb), -1)
    remap[used] = np.arange(len(used))
    bgm = trimesh.Trimesh(trimesh.transform_points(Vb[used], Dinv), remap[Fb], process=False,
                          vertex_colors=(np.c_[Cb[used], np.ones(len(used))] * 255).astype(np.uint8))
    sc.add_geometry(bgm, node_name="background", geom_name="background")
    sc.export(run_dir / "sim" / "scene.glb")


def psnr(run_dir: Path) -> dict:
    """Re-render the held-out frames (textured models + background scan) and compare with the
    photos: whole frame, and object pixels only. Also the same with flat-coloured objects."""
    items, ctxs, T_desk = physics.load(run_dir)
    any_ctx = next(iter(ctxs.values()))
    poses, lab, frames = any_ctx.poses, any_ctx.lab, any_ctx.frames
    S_, Hf, Wf = lab.shape
    tex_dir = run_dir / "sim" / "textures"
    objs = []
    for name, ctx in ctxs.items():
        V, F, UV = load_obj(tex_dir / f"{name}.obj")
        img = cv2.imread(str(tex_dir / f"{name}.png")).astype(np.float32)
        objs.append((name, trimesh.transform_points(V, ctx.T), F, UV, img, ctx.k))
    Vb, Fb, Cb = background(run_dir)
    Cb = Cb[:, ::-1] * 255
    res = {"textured_full": [], "textured_objects": [], "flat_objects": []}
    for i in heldout(S_):
        K = render.full_K(poses, i, Wf, Hf)
        scene = o3d.t.geometry.RaycastingScene()
        ids = [scene.add_triangles(render._tmesh(V, F)) for _, V, F, *_ in objs]
        ids.append(scene.add_triangles(render._tmesh(Vb, Fb)))
        rays = scene.create_rays_pinhole(o3d.core.Tensor(K, o3d.core.float64),
                                         o3d.core.Tensor(poses.ext4(i), o3d.core.float64), Wf, Hf)
        rr = scene.cast_rays(rays)
        gid = rr["geometry_ids"].numpy().astype(np.int64)
        prim = rr["primitive_ids"].numpy().astype(np.int64)
        bu = rr["primitive_uvs"].numpy()
        photo = cv2.imread(str(frames[i])).astype(np.float64)
        outp = photo.copy()
        flat = photo.copy()
        objpix = np.zeros((Hf, Wf), bool)
        for (name, V, F, UV, img, k), g in zip(objs, ids[:-1]):
            sel = gid == g
            if not sel.any():
                continue
            f = F[prim[sel]]
            w = np.c_[1 - bu[sel].sum(1), bu[sel]]
            uv = (UV[f] * w[:, :, None]).sum(1)
            S = img.shape[0]
            outp[sel] = _bilinear(img, uv[:, 0] * S - 0.5, (1 - uv[:, 1]) * S - 0.5)
            m = lab[i] == k
            flat[sel] = photo[m].mean(0) if m.any() else outp[sel].mean(0)
            objpix |= sel
        bg = gid == ids[-1]
        f = Fb[prim[bg]]
        w = np.c_[1 - bu[bg].sum(1), bu[bg]]
        outp[bg] = flat[bg] = (Cb[f] * w[:, :, None]).sum(1)

        def p(a, b, msk=None):
            d = (a - b) ** 2 if msk is None else (a[msk] - b[msk]) ** 2
            return float(10 * np.log10(255 ** 2 / max(d.mean(), 1e-9)))
        res["textured_full"].append(p(outp, photo))
        res["textured_objects"].append(p(outp, photo, objpix))
        res["flat_objects"].append(p(flat, photo, objpix))
        if i == heldout(S_)[1]:
            cv2.imwrite(str(run_dir / "sim" / "psnr_example.jpg"), np.hstack([photo, outp, flat]).astype(np.uint8))
    out = {k: float(np.mean(v)) for k, v in res.items()}
    out["frames"] = heldout(S_)
    (run_dir / "sim" / "psnr.json").write_text(json.dumps(out, indent=1))
    return out


def from_views(mesh: trimesh.Trimesh, views: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
               max_size: int = 1024):
    """Texture one model from photos. views: (photo BGR, K 3x3 for the photo's pixels, E 4x4 camera-from-model,
    object mask bool HxW) per photo. A surface point takes colour from every photo in which it faces the camera,
    is not hidden by the model itself and falls inside the mask, weighted by the detail it resolves there
    (cos(angle) / distance^2). Unseen surface is filled from its surroundings.
    Returns V, F, UV, the texture image (uint8) and the fraction of texels seen."""
    V, F, UV = unwrap(mesh)
    foot = []
    for img, K, E, _ in views:
        z = (V @ E[:3, :3].T + E[:3, 3])[:, 2]
        if (z > 0).any():
            foot.append(np.median(z[z > 0]) / K[0, 0])
    texel = min(foot) if foot else 1e-3
    S = atlas_size(mesh.area, UV, F, texel, max_size)
    r, c, P, tri = texels(V, F, UV, S)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    N = fn[tri]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(render._tmesh(V, F))
    col, wsum = np.zeros((len(P), 3)), np.zeros(len(P))
    for img, K, E, mask in views:
        Hf, Wf = img.shape[:2]
        cam = P @ E[:3, :3].T + E[:3, 3]
        z = cam[:, 2]
        u = K[0, 0] * cam[:, 0] / np.maximum(z, 1e-9) + K[0, 2]
        v = K[1, 1] * cam[:, 1] / np.maximum(z, 1e-9) + K[1, 2]
        cand = np.where((z > 0) & (u >= 0) & (u <= Wf - 1) & (v >= 0) & (v <= Hf - 1))[0]
        cand = cand[mask[np.round(v[cand]).astype(int), np.round(u[cand]).astype(int)]]
        if not len(cand):
            continue
        centre = -E[:3, :3].T @ E[:3, 3]
        d = P[cand] - centre
        dist = np.linalg.norm(d, axis=1)
        rays = np.c_[np.tile(centre, (len(cand), 1)), d / dist[:, None]].astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        first = np.abs(hit - dist) < 2 * texel
        cand, d, dist = cand[first], d[first], dist[first]
        detail = np.clip((N[cand] * (-d / dist[:, None])).sum(1), 0, 1) / dist ** 2
        ok = detail > 0
        cand, detail = cand[ok], detail[ok]
        col[cand] += detail[:, None] * _bilinear(img.astype(np.float32), u[cand], v[cand])
        wsum[cand] += detail
    seen = wsum > 0
    col[seen] /= wsum[seen, None]
    tex = np.zeros((S, S, 3), np.uint8)
    tex[r[seen], c[seen]] = col[seen].clip(0, 255).astype(np.uint8)
    known = np.zeros((S, S), np.uint8)
    known[r[seen], c[seen]] = 1
    if known.any():
        tex = cv2.inpaint(tex, (1 - known).astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return V, F, UV, tex, float(seen.mean()) if len(seen) else 0.0
