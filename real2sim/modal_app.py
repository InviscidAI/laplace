"""Modal GPU functions. Stage 1b: camera poses + depth with VGGT.

Weights are cached in the Modal Volume `real2sim-weights`, so only the first run downloads them.
Run `modal token new` once on this machine before using it.
"""
from __future__ import annotations

import io

import modal

app = modal.App("real2sim")

weights = modal.Volume.from_name("real2sim-weights", create_if_missing=True)

vggt_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.3.1", "torchvision==0.18.1", "numpy<2", "pillow",
        "huggingface_hub", "safetensors", "einops",
    )
    .pip_install("vggt @ git+https://github.com/facebookresearch/vggt")
    .env({"HF_HOME": "/weights/hf"})
)


@app.function(image=vggt_image, gpu="A100-80GB", volumes={"/weights": weights}, timeout=1800)
def vggt_poses(pngs: list[bytes], model_id: str = "facebook/VGGT-1B") -> bytes:
    """pngs: frames at model resolution (sides multiples of 14). Returns an .npz with
    extrinsic (S,3,4, camera-from-world, OpenCV), intrinsic (S,3,3), depth (S,H,W),
    depth_conf (S,H,W). Units are VGGT's normalised scene units (not metres)."""
    import numpy as np
    import torch
    from PIL import Image
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    imgs = [np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.float32) / 255.0 for b in pngs]
    shapes = {im.shape for im in imgs}
    if len(shapes) != 1:
        raise ValueError(f"frames differ in size: {shapes}")
    images = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).cuda()  # S,3,H,W
    # VGGT was trained with width >= height. Portrait frames give a wrong horizontal field of
    # view (fx ~1.8x too small), so pad them to a square with white, as VGGT's own "pad" mode
    # does, and crop the outputs back afterwards.
    H, W = images.shape[-2:]
    pad = (H - W) // 2 if H > W else 0
    if pad:
        images = torch.nn.functional.pad(images, (pad, H - W - pad, 0, 0), value=1.0)

    model = VGGT.from_pretrained(model_id).cuda().eval()
    weights.commit()
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        pred = model(images[None])
    extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])

    K = intrinsic[0].float().cpu().numpy()
    depth = pred["depth"][0, ..., 0].float().cpu().numpy()
    conf = pred["depth_conf"][0].float().cpu().numpy()
    if pad:
        K[:, 0, 2] -= pad
        depth, conf = depth[:, :, pad:pad + W], conf[:, :, pad:pad + W]
    out = io.BytesIO()
    np.savez_compressed(
        out,
        extrinsic=extrinsic[0].float().cpu().numpy(),
        intrinsic=K,
        depth=np.ascontiguousarray(depth),
        depth_conf=np.ascontiguousarray(conf),
    )
    return out.getvalue()


moge_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.3.1", "torchvision==0.18.1", "numpy<2", "pillow", "huggingface_hub")
    .pip_install("moge @ git+https://github.com/microsoft/MoGe.git")
    .env({"HF_HOME": "/weights/hf"})
)


@app.function(image=moge_image, gpu="A100-80GB", volumes={"/weights": weights}, timeout=1800)
def moge_depth(jpgs: list[bytes], size: tuple[int, int], model_id: str = "Ruicheng/moge-2-vitl-normal") -> bytes:
    """Metric depth (metres) per frame with MoGe-2.
    Returns an .npz with depth (S,H,W) and mask (S,H,W) resized to `size` = (W, H), and intrinsics (S,3,3),
    MoGe's normalised camera matrix (focal lengths and principal point as fractions of width and height)."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from moge.model.v2 import MoGeModel

    # The repo removed these MIT weights on 2026-12-11 (now microsoft/moge-2-vitl-normal, CC BY-NC-SA 4.0);
    # pin the last revision that has them.
    model = MoGeModel.from_pretrained(model_id, revision="cb0e8bbd6b1e243589717c78e750b1ba4c093acf").cuda().eval()
    weights.commit()
    W, H = size
    depths, masks, Ks = [], [], []
    for b in jpgs:
        im = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.float32) / 255.0
        x = torch.from_numpy(im).permute(2, 0, 1).cuda()
        with torch.no_grad():
            out = model.infer(x)
        d = out["depth"].float()
        m = out["mask"].float() * torch.isfinite(d).float()
        d = torch.nan_to_num(d, nan=0.0, posinf=0.0)
        d = F.interpolate(d[None, None], size=(H, W), mode="nearest")[0, 0]
        m = F.interpolate(m[None, None], size=(H, W), mode="nearest")[0, 0] > 0.5
        depths.append(d.cpu().numpy())
        masks.append(m.cpu().numpy())
        Ks.append(out["intrinsics"].float().cpu().numpy())
    out = io.BytesIO()
    np.savez_compressed(out, depth=np.stack(depths), mask=np.stack(masks), intrinsics=np.stack(Ks))
    return out.getvalue()


sam2_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy<2", "pillow", "huggingface_hub", "opencv-python-headless", "scipy")
    .env({"SAM2_BUILD_CUDA": "0"})
    .pip_install("SAM-2 @ git+https://github.com/facebookresearch/sam2")
    .env({"HF_HOME": "/weights/hf"})
)


@app.function(image=sam2_image, gpu="A100-80GB", volumes={"/weights": weights}, timeout=1800)
def sam2_masks(jpgs: list[bytes], prompts: dict, model_id: str = "facebook/sam2.1-hiera-large",
               boxed_only: bool = True) -> bytes:
    """Track objects through the frames with SAM 2.
    prompts: {object id: {frame index: [x1, y1, x2, y2]}} in pixels of the given frames.
    Every box is a prompt; masks are propagated forward and backward. A mask is kept only on
    frames where its object was boxed, and only its connected pieces that touch that box (drift
    onto other things is dropped); overlaps go to the highest logit; logit > 0 is SAM's own cut.
    boxed_only=False keeps the propagated mask on every frame (one box can then segment the whole video). Returns an .npz with lab (S, H, W) int16, -1 = no object."""
    import os
    import tempfile

    import numpy as np
    import torch
    from sam2.sam2_video_predictor import SAM2VideoPredictor
    from scipy import ndimage

    d = tempfile.mkdtemp()
    for i, b in enumerate(jpgs):
        with open(os.path.join(d, f"{i:05d}.jpg"), "wb") as f:
            f.write(b)
    prompts = {int(k): {int(f): v for f, v in fr.items()} for k, fr in prompts.items()}
    pred = SAM2VideoPredictor.from_pretrained(model_id)
    weights.commit()
    S = len(jpgs)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = pred.init_state(video_path=d, offload_video_to_cpu=True)
        H, W = state["video_height"], state["video_width"]
        for k, fr in prompts.items():
            for f, box in fr.items():
                pred.add_new_points_or_box(state, frame_idx=f, obj_id=k, box=np.array(box, np.float32))
        ids = None
        logits = {}
        for reverse in (False, True):
            for f, obj_ids, lg in pred.propagate_in_video(state, reverse=reverse):
                ids = list(obj_ids)
                x = lg[:, 0].float().cpu().numpy()
                logits[f] = x if f not in logits else np.maximum(logits[f], x)
    lab = np.full((S, H, W), -1, np.int16)
    for f in range(S):
        if f not in logits:
            continue
        L = logits[f].copy()
        for j, k in enumerate(ids):
            box = prompts[k].get(f)
            if box is None:
                if boxed_only:
                    L[j] = -np.inf
                continue
            x1, y1, x2, y2 = (int(round(c)) for c in box)
            comp, n = ndimage.label(L[j] > 0)
            touch = np.unique(comp[max(0, y1):y2 + 1, max(0, x1):x2 + 1])
            L[j][~np.isin(comp, touch[touch > 0])] = -np.inf
        ok = L.max(0) > 0
        lab[f][ok] = np.array(ids, np.int16)[L.argmax(0)[ok]]
    out = io.BytesIO()
    np.savez_compressed(out, lab=lab)
    return out.getvalue()


blender_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libxrender1", "libxxf86vm1", "libxfixes3", "libxi6", "libxkbcommon0", "libsm6",
                 "libgl1", "libegl1", "libgomp1")
    .pip_install("bpy==4.2.0", "numpy<2")
)


@app.function(image=blender_image, cpu=2, memory=4096, timeout=300, max_containers=64)
def blender_scan(code: str, scan: dict | None = None, points: list | None = None) -> dict:
    """Run model-written Blender Python in an empty scene (headless) and return the evaluated
    geometry of every mesh object it made, joined, in world coordinates, triangulated:
    {"ok", "error", "vertices" (n,3) list, "faces" (m,3) list, "objects"}."""
    import math
    import traceback

    import bpy  # noqa: I001  (bmesh and mathutils exist only after bpy is imported)
    import bmesh
    import mathutils
    import numpy as np

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if scan:  # variant (c): the scan to repair is in the scene as a mesh object named "scan"
        me = bpy.data.meshes.new("scan")
        me.from_pydata([tuple(v) for v in scan["vertices"]], [], [tuple(f) for f in scan["faces"]])
        me.update()
        ob = bpy.data.objects.new("scan", me)
        bpy.context.scene.collection.objects.link(ob)
        bpy.context.view_layer.objects.active = ob
        ob.select_set(True)
    def _hull_area(pts):
        pts = sorted(set(pts))
        if len(pts) < 3:
            return 0.0
        def half(ps):
            h = []
            for p in ps:
                while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                    h.pop()
                h.append(p)
            return h
        hull = half(pts)[:-1] + half(pts[::-1])[:-1]
        return 0.5 * abs(sum(hull[i][0] * hull[i - 1][1] - hull[i - 1][0] * hull[i][1] for i in range(len(hull))))

    def drop_to_floor(obj):
        """Close an open scan into a solid. The scan's outer edge is the open boundary loop with the
        largest footprint seen from above (it surrounds the others); it is extruded straight down to
        z = 0 (world) and the bottom is capped. Every other loop is a hole and is filled."""
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        mw, mi = obj.matrix_world, obj.matrix_world.inverted()
        loops, seen = [], set()
        for e0 in [e for e in bm.edges if e.is_boundary]:
            if e0.index in seen:
                continue
            stack, loop = [e0], []
            while stack:
                e = stack.pop()
                if e.index in seen:
                    continue
                seen.add(e.index)
                loop.append(e)
                for v in e.verts:
                    stack += [f for f in v.link_edges if f.is_boundary and f.index not in seen]
            loops.append(loop)
        if loops:
            area = [_hull_area([tuple((mw @ v.co)[:2]) for e in lp for v in e.verts]) for lp in loops]
            o = max(range(len(loops)), key=lambda j: area[j])
            holes = [e for j, lp in enumerate(loops) if j != o for e in lp]
            outer = loops[o]
            if holes:
                bmesh.ops.holes_fill(bm, edges=holes, sides=0)
            ret = bmesh.ops.extrude_edge_only(bm, edges=outer)
            for v in ret["geom"]:
                if isinstance(v, bmesh.types.BMVert):
                    w = mw @ v.co
                    w.z = 0.0
                    v.co = mi @ w
            bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=0)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()
        return obj

    env = {"bpy": bpy, "bmesh": bmesh, "math": math, "mathutils": mathutils, "np": np,
           "Vector": mathutils.Vector, "Matrix": mathutils.Matrix, "Euler": mathutils.Euler,
           "drop_to_floor": drop_to_floor}
    if points is not None:  # the object's scan points, (N, 3) metres, for measuring in code
        env["scan"] = np.asarray(points, dtype=float)
    try:
        exec(compile(code, "<model>", "exec"), env)
    except Exception:  # noqa: BLE001
        return {"ok": False, "error": traceback.format_exc(limit=4)[-3000:]}
    if scan and bpy.data.objects.get("scan") is None:
        return {"ok": False, "error": "The object named 'scan' is gone. Repair the scan (keep the object "
                "named 'scan' and edit it); add primitives only for parts the camera never saw."}
    dg = bpy.context.evaluated_depsgraph_get()
    V, F, names, off = [], [], [], 0
    for ob in bpy.context.scene.objects:
        if ob.type != "MESH":
            continue
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        mw = ob.matrix_world
        v = [tuple(mw @ x.co) for x in bm.verts]
        f = [[x.index + off for x in t.verts] for t in bm.faces]
        bm.free()
        ev.to_mesh_clear()
        V += v
        F += f
        off += len(v)
        names.append(ob.name)
    if not F:
        return {"ok": False, "error": "the code made no mesh objects"}
    return {"ok": True, "error": "", "vertices": V, "faces": F, "objects": names}



cad_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglu1-mesa", "libxrender1", "libxext6", "libsm6", "libgomp1")
    .pip_install("build123d==0.13.0")
)


@app.function(image=cad_image, cpu=2, memory=4096, timeout=300, max_containers=64)
def cad_run(code: str, tolerance: float, points: list | None = None) -> dict:
    """Run model-written build123d code (algebra mode; `from build123d import *` already done).
    The code must leave its solids in a variable `result` (a Part, a Solid, a Compound, or a list
    of them); it may set `angular_tolerance` (radians, default 0.1). Each solid is tessellated with
    linear deflection `tolerance` (metres) and the triangles are joined:
    {"ok", "error", "vertices", "faces", "solids", "valid"}."""
    import math
    import traceback

    import build123d as bd
    import numpy as np

    env = {k: getattr(bd, k) for k in dir(bd) if not k.startswith("_")}
    env.update(math=math, np=np, bd=bd)
    if points is not None:  # the object's scan points, (N, 3) metres, for measuring in code
        env["scan"] = np.asarray(points, dtype=float)
    try:
        exec(compile(code, "<model>", "exec"), env)
    except Exception:  # noqa: BLE001
        return {"ok": False, "error": traceback.format_exc(limit=4)[-3000:]}
    res = env.get("result")
    if res is None:
        return {"ok": False, "error": "the code did not set `result`"}
    ang = float(env.get("angular_tolerance", 0.1))
    solids = []
    try:
        for it in (res if isinstance(res, (list, tuple)) else [res]):
            if isinstance(it, bd.Shape):
                solids += list(it.solids())
    except Exception:  # noqa: BLE001
        return {"ok": False, "error": traceback.format_exc(limit=4)[-3000:]}
    if not solids:
        return {"ok": False, "error": "`result` contains no solids (closed volumes); sketches, faces and "
                                      "wires do not count"}
    V, F, off, valid = [], [], 0, []
    for s in solids:
        v, f = s.tessellate(tolerance, ang)
        V += [(p.X, p.Y, p.Z) for p in v]
        F += [[a + off, b + off, c + off] for a, b, c in f]
        off += len(v)
        valid.append(bool(s.is_valid))
    if not F:
        return {"ok": False, "error": "tessellation produced no triangles"}
    return {"ok": True, "error": "", "vertices": V, "faces": F, "solids": len(solids), "valid": valid}
