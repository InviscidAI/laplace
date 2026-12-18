"""Stage 6: physics and export.

- Materials: Claude looks at each object's photos, size and volume and estimates its material,
  mass and friction (mass from the object as a whole, so hollow things get light densities).
- Joints: Claude says which objects have parts that move (lids, hinges, drawers) and, for each,
  which parts of the model move and about which axis; checked in simulation by driving the joint.
- Collision: CoACD convex pieces per part.
- Export: an MJCF scene in desk coordinates (z up, desk at z = 0), every object a free body in its
  own frame, plus one URDF and one watertight STL per object.
"""
from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
import open3d as o3d
import trimesh
from pydantic import BaseModel, Field

from . import agent_build, fit, llm, spec
from .geometry import Poses
from .score import convex_parts, depenetrate

VARIANT = "cad"


class Physical(BaseModel):
    material: str = Field(description="main material and build, e.g. 'hollow ABS plastic shell', 'solid oak'")
    hollow: bool
    mass_kg: float = Field(description="best estimate of the real object's total mass")
    friction: float = Field(description="sliding friction coefficient of its outer surface on the surface it rests on, 0.1-1.2")
    why: str


MATERIAL_PROMPT = """These photos show one real object, outlined in yellow: "{name}" - {description}.
Its rebuilt 3D model measures {ex:.3f} x {ey:.3f} x {ez:.3f} m (length x width x height) and encloses
{vol:.0f} cm^3. Estimate its material, whether it is hollow, its real total mass in kg (think about
similar products you know), and the sliding friction coefficient of its outer surface on what it rests on
in the photos."""


class Moving(BaseModel):
    name: str
    moving_part: str = Field(description="what moves, e.g. 'lid', 'screen', 'drawer'; empty if nothing")


class MovingList(BaseModel):
    objects: list[Moving]


class Joint(BaseModel):
    kind: Literal["hinge", "slide", "none"]
    child_parts: list[int] = Field(description="indices of the listed parts that move together (the rest stays)")
    axis_point: list[float] = Field(description="a point on the axis, object frame, metres (hinge only)")
    axis_dir: list[float] = Field(description="axis direction, object frame (hinge: rotation axis; slide: motion)")
    lower: float = Field(description="lower limit relative to the current pose (radians for hinge, metres for slide)")
    upper: float = Field(description="upper limit relative to the current pose")
    open_direction: float = Field(description="+1 or -1: the sign of motion that opens it further")
    holding: float = Field(description="the joint's friction: torque in N*m (hinge) or force in N (slide) "
                           "needed to start moving the part from rest. A hinge that holds a lid or screen at "
                           "any angle needs more than the part's weight times its lever arm; a free-swinging "
                           "door or a smooth drawer needs little")
    why: str


JOINT_PROMPT = """These photos show one real object, outlined in yellow: "{name}" - {description}. Its
{moving} can move. Its rebuilt 3D model is made of these separate parts, in the object's frame
(metres; origin at the centre of its footprint on the surface it rests on, +z up, +x along the longer
footprint side):
{parts}
Choose which parts form the moving {moving}, and the joint: hinge (rotation axis through a point) or
slide (direction). Limits are relative to the pose in the photos (0 = as it is now). If none of the
parts can be the moving piece (it is merged with the rest), answer kind 'none'."""


def load(run_dir: Path):
    seg = run_dir / "segment"
    items = json.loads((seg / "objects.json").read_text())
    L = np.load(seg / "labels.npz")
    mesh = o3d.io.read_triangle_mesh(str(run_dir / "reference.ply"))
    poses = Poses.load(run_dir / "poses.npz")
    lab = np.load(seg / "masks.npz")["lab"]
    T_desk = fit.desk_frame(L["plane_n"], float(L["plane_d"]))
    shared = (mesh, poses, lab, L["label"], T_desk)
    ctxs = {}
    for k, it in enumerate(items):
        if (run_dir / f"fit_{VARIANT}" / f"{it['name']}.ply").exists():
            ctxs[it["name"]] = agent_build.ObjectContext(run_dir, k, it, shared, mode=VARIANT)
    return items, ctxs, T_desk


def local_model(run_dir: Path, ctx) -> trimesh.Trimesh:
    m = trimesh.load(run_dir / f"fit_{VARIANT}" / f"{ctx.name}.ply", process=False)
    m.apply_transform(np.linalg.inv(ctx.T))
    m.merge_vertices()
    return m


def materials(run_dir: Path, ctxs: dict, workers: int = 12) -> dict:
    def one(ctx):
        m = local_model(run_dir, ctx)
        e = m.extents
        vol = abs(m.volume) if m.is_watertight else m.convex_hull.volume
        content = [llm.image_block(p)[0] for p in ctx.photos()]
        content.append({"type": "text", "text": MATERIAL_PROMPT.format(
            name=ctx.name, description=ctx.item["description"], ex=e[0], ey=e[1], ez=e[2], vol=vol * 1e6)})
        out = llm.parse(content, Physical, effort="medium", max_tokens=8000)
        return ctx.name, {**out.model_dump(), "model_volume_m3": float(vol)}

    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, ctxs.values()))


def parts_of(m: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    ps = [p for p in m.split(only_watertight=False) if len(p.faces) >= 4]
    return sorted(ps, key=lambda p: -p.area)


def joints(run_dir: Path, items: list, ctxs: dict) -> dict:
    listing = "\n".join(f"- {it['name']}: {it['description']}" for it in items if it["name"] in ctxs)
    frames = sorted((run_dir / "frames_full").glob("*.jpg"))
    content = [llm.image_block(frames[i])[0] for i in np.linspace(0, len(frames) - 1, 6).round().astype(int)]
    content.append({"type": "text", "text": "For each object below, name the part of it "
                    "that a person can move relative to the rest of the object through a joint (a hinged lid or "
                    "screen, a door, a drawer, a sliding cover), or leave it empty. Separate objects lying on each "
                    f"other do not count; nor do soft parts.\n{listing}"})
    out = llm.parse(content, MovingList, effort="high")
    res = {}
    for mv in (out.objects if out else []):
        if mv.name not in ctxs or not mv.moving_part.strip():
            continue
        ctx = ctxs[mv.name]
        ps = parts_of(local_model(run_dir, ctx))
        desc = "\n".join(f"  part {j}: centre {np.round(p.bounds.mean(0), 3).tolist()}, "
                         f"min {np.round(p.bounds[0], 3).tolist()}, max {np.round(p.bounds[1], 3).tolist()}"
                         for j, p in enumerate(ps))
        if len(ps) < 2:
            res[mv.name] = {"moving_part": mv.moving_part, "kind": "none",
                            "why": "the model is one piece; the moving part is not separate"}
            continue
        content = [llm.image_block(p)[0] for p in ctx.photos()]
        content.append({"type": "text", "text": JOINT_PROMPT.format(
            name=ctx.name, description=ctx.item["description"], moving=mv.moving_part, parts=desc)})
        j = llm.parse(content, Joint, effort="high")
        res[mv.name] = {"moving_part": mv.moving_part, **(j.model_dump() if j else {"kind": "none"})}
    return res


# ---------- export ----------

def _quat(R):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [w, x, y, z]


def _fmt(v):
    return " ".join(f"{x:.6g}" for x in v)


def build(run_dir: Path, items, ctxs, T_desk, mats: dict, jts: dict, out: Path,
          offsets: dict | None = None, poses: dict | None = None) -> dict:
    """Write out/scene.xml (+ assets/), out/urdf/<name>.urdf, out/stl/<name>.stl. Returns per-object info."""
    shutil.rmtree(out / "assets", ignore_errors=True)  # no stale pieces from earlier builds
    (out / "assets").mkdir(parents=True, exist_ok=True)
    (out / "urdf").mkdir(exist_ok=True)
    (out / "stl").mkdir(exist_ok=True)
    Dinv = np.linalg.inv(T_desk)
    assets, bodies, actuators, info, joint_tol = [], [], [], {}, {}
    for name, ctx in ctxs.items():
        m = local_model(run_dir, ctx)
        D = Dinv @ ctx.T  # desk from object
        if offsets and name in offsets:  # resolved start position (no overlaps)
            D = D.copy()
            D[:3, 3] += offsets[name]
        if poses and name in poses:  # resting pose after settling (desk from object)
            D = poses[name]
        mat = mats[name]
        jt = jts.get(name, {"kind": "none"})
        ps = parts_of(m)
        moving = set(jt.get("child_parts", [])) if jt.get("kind") in ("hinge", "slide") else set()
        moving &= set(range(len(ps)))
        if moving == set(range(len(ps))):
            moving = set()
        groups = {"base": [p for j, p in enumerate(ps) if j not in moving],
                  "child": [p for j, p in enumerate(ps) if j in moving]}
        hulls = {g: [h for p in groups[g] for h in convex_parts(p)] for g in groups}
        vol = sum(h.volume for g in hulls for h in hulls[g])
        density = mat["mass_kg"] / max(vol, 1e-9)
        mu = float(np.clip(mat["friction"], 0.1, 1.2))  # the range the prompt asks for

        tex = run_dir / "sim" / "textures" / f"{name}.obj"
        vis = None
        if tex.exists():
            from .textures import load_obj
            Vt, Ft, UVt = load_obj(tex)
            cen = Vt[Ft].mean(1)
            if groups["child"]:  # each textured face goes with the nearest part
                dist = np.stack([np.min([np.abs(trimesh.proximity.signed_distance(p, cen)) for p in groups[g]], 0)
                                 for g in ("base", "child")], 1)
                fg = np.where(dist[:, 1] < dist[:, 0], "child", "base")
            else:
                fg = np.full(len(Ft), "base")
            vis = (Vt, Ft, UVt, fg)
            shutil.copy(tex.with_suffix(".png"), out / "assets" / f"{name}.png")
            assets.append(f'<texture name="{name}" type="2d" file="{name}.png"/>'
                          f'<material name="{name}" texture="{name}"/>')

        def visual(g):
            if vis is None:
                return ""
            from .textures import write_obj
            Vt, Ft, UVt, fg = vis
            F = Ft[fg == g]
            if not len(F):
                return ""
            used = np.unique(F)
            remap = np.full(len(Vt), -1)
            remap[used] = np.arange(len(used))
            write_obj(out / "assets" / f"{name}_{g}_vis.obj", Vt[used], remap[F], UVt[used], f"{name}.png")
            assets.append(f'<mesh name="{name}_{g}_vis" file="{name}_{g}_vis.obj"/>')
            return (f'<geom type="mesh" mesh="{name}_{g}_vis" material="{name}" contype="0" conaffinity="0" '
                    f'group="1" density="0"/>')

        def geoms(g):
            xs = [visual(g)]
            for j, h in enumerate(hulls[g]):
                fn = f"{name}_{g}_{j}.stl"
                h.export(out / "assets" / fn)
                assets.append(f'<mesh name="{name}_{g}_{j}" file="{fn}"/>')
                xs.append(f'<geom type="mesh" mesh="{name}_{g}_{j}" density="{density:.6g}" '
                          f'friction="{mu:.3g} 0.005 0.0001" group="3"/>')  # torsion, rolling: MuJoCo defaults
            return "".join(xs)

        child = ""
        if groups["child"]:
            ax = np.asarray(jt["axis_dir"], float)
            ax /= np.linalg.norm(ax) + 1e-12
            g = 9.81
            ap = np.asarray(jt.get("axis_point", [0, 0, 0]), float)
            m_child = density * sum(h.volume for h in hulls["child"])
            cm = sum(h.volume * h.center_mass for h in hulls["child"]) / max(sum(h.volume for h in hulls["child"]), 1e-12)
            hold = max(0.0, float(jt.get("holding", 0.0)))
            if jt["kind"] == "hinge":
                lever = np.linalg.norm(np.cross(cm - ap, ax))
                r_max = max(np.linalg.norm(np.cross(h.vertices - ap, ax), axis=1).max() for h in hulls["child"])
                tol = spec.ACCURACY_M / max(r_max, 1e-6)  # angle that moves the part's far edge by ACCURACY_M
                load = m_child * g * lever                # largest gravity torque over the range
                inert = 0.0
                for h in hulls["child"]:
                    mh = density * h.volume
                    Ic = h.moment_inertia * density       # trimesh: density 1, about the hull's centre of mass
                    inert += ax @ Ic @ ax + mh * np.linalg.norm(np.cross(h.center_mass - ap, ax)) ** 2
                jx = (f'<joint name="{name}_joint" type="hinge" pos="{_fmt(ap)}" axis="{_fmt(ax)}" '
                      f'range="{jt["lower"]:.4g} {jt["upper"]:.4g}" frictionloss="{hold:.4g}" limited="true"/>')
            else:
                tol = spec.ACCURACY_M
                load = m_child * g * abs(ax[2])
                inert = m_child
                jx = (f'<joint name="{name}_joint" type="slide" axis="{_fmt(ax)}" '
                      f'range="{jt["lower"]:.4g} {jt["upper"]:.4g}" frictionloss="{hold:.4g}" limited="true"/>')
            child = f'<body name="{name}_{jt["moving_part"].replace(" ", "_")}">{jx}{geoms("child")}</body>'
            # The drive must reach any target within `tol` against gravity and the joint's friction:
            # kp * tol >= load + hold. Damping: critical for the part's inertia about the joint.
            kp = (load + hold) / tol
            kv = 2 * np.sqrt(kp * max(inert, 1e-9))
            actuators.append(f'<position name="{name}_drive" joint="{name}_joint" kp="{kp:.4g}" kv="{kv:.4g}" '
                             f'ctrlrange="{jt["lower"]:.4g} {jt["upper"]:.4g}"/>')
            joint_tol[f"{name}_drive"] = tol
        bodies.append(f'<body name="{name}" pos="{_fmt(D[:3, 3])}" quat="{_fmt(_quat(D[:3, :3]))}">'
                      f'<freejoint name="{name}_free"/>{geoms("base")}{child}</body>')
        # watertight STL (desk frame) and URDF (object frame) per object
        md = m.copy()
        md.apply_transform(D)
        md.export(out / "stl" / f"{name}.stl")
        write_urdf(out / "urdf" / f"{name}.urdf", name, m, mat, density, tex if tex.exists() else None)
        info[name] = {"mass_kg": mat["mass_kg"], "friction": mu, "density": density, "parts": len(ps),
                      "collision_hulls": sum(len(v) for v in hulls.values()),
                      "joint": jt.get("kind") if groups["child"] else "none", "watertight": bool(m.is_watertight)}
    plane = 2 * max([np.abs((Dinv @ c.T)[:2, 3]).max() for c in ctxs.values()] + [1.0])
    xml = f"""<mujoco model="{run_dir.name}">
  <!-- MuJoCo defaults except the friction cone: elliptic, impratio 10, from scripts/calibrate_contacts.py
       (the smallest setting at which creep on slopes below the friction angle has converged).
       boundmass/boundinertia only guard tiny pieces. -->
  <compiler meshdir="assets" texturedir="assets" angle="radian" boundmass="0.001" boundinertia="1e-9"/>
  <option cone="elliptic" impratio="10"/>
  <visual><global offwidth="1920" offheight="1080"/></visual>
  <asset>{''.join(assets)}</asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <!-- the ground; friction 0 so each contact uses the object's own coefficient (MuJoCo takes the max) -->
    <geom name="ground" type="plane" size="{plane:.3g} {plane:.3g} 0.01" friction="0 0 0"/>
    {''.join(bodies)}
  </worldbody>
  <actuator>{''.join(actuators)}</actuator>
</mujoco>"""
    (out / "scene.xml").write_text(xml)
    (out / "joint_tol.json").write_text(json.dumps(joint_tol, indent=1))
    return info


def write_urdf(path: Path, name: str, m: trimesh.Trimesh, mat: dict, density: float, tex: Path | None = None):
    """One-link URDF in the object's frame: collision = the model; visual = the textured model."""
    mesh_file = f"{name}_collision.stl"
    m.export(path.parent / mesh_file)
    vis_file = mesh_file
    if tex is not None:
        for ext in (".obj", ".mtl", ".png"):
            shutil.copy(tex.with_suffix(ext), path.parent / f"{name}{ext}")
        vis_file = f"{name}.obj"
    mm = m.copy()
    if mm.is_watertight and mm.volume > 0:
        mm.density = mat["mass_kg"] / mm.volume
        I, com = mm.moment_inertia, mm.center_mass
    else:
        I, com = np.eye(3) * 1e-5, m.bounds.mean(0)
    path.write_text(f"""<?xml version="1.0"?>
<robot name="{name}">
  <link name="{name}">
    <inertial><origin xyz="{_fmt(com)}"/><mass value="{mat['mass_kg']:.4g}"/>
      <inertia ixx="{I[0,0]:.4g}" ixy="{I[0,1]:.4g}" ixz="{I[0,2]:.4g}" iyy="{I[1,1]:.4g}" iyz="{I[1,2]:.4g}" izz="{I[2,2]:.4g}"/></inertial>
    <visual><geometry><mesh filename="{vis_file}"/></geometry></visual>
    <collision><geometry><mesh filename="{mesh_file}"/></geometry></collision>
  </link>
</robot>
""")


# ---------- checks ----------

def resolve_overlaps(xml: Path) -> dict:
    """Push overlapping objects apart in MuJoCo; returns each object's shift (desk frame, metres)."""
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    q0 = data.qpos.copy()
    depenetrate(model, data)
    out = {}
    for b in range(1, model.nbody):
        if model.body_parentid[b] == 0 and model.body_jntnum[b] and \
                model.jnt_type[model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE:
            a = model.jnt_qposadr[model.body_jntadr[b]]
            d = data.qpos[a:a + 3] - q0[a:a + 3]
            if np.linalg.norm(d) > 1e-5:
                out[model.body(b).name] = d.copy()
    return out


def settle(xml: Path, seconds: float = 3.0, tol: float = spec.ACCURACY_M) -> dict:
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    shift = depenetrate(model, data)
    mujoco.mj_forward(model, data)
    data.ctrl[:] = 0.0  # joints held where they are
    x0 = data.xipos.copy()
    free = [b for b in range(1, model.nbody) if model.body_parentid[b] == 0]
    nan = False
    track = []
    for t in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            nan = True
            break
        if t % 100 == 0:
            track.append(np.linalg.norm(data.xipos[free] - x0[free], axis=1))
    moved = np.linalg.norm(data.xipos[free] - x0[free], axis=1)
    names = [model.body(b).name for b in free]
    return {"loads": True, "unstable": nan, "settled": (not nan) and bool((moved <= tol).all()),
            "max_move_m": float(np.nanmax(moved)),
            "moved": {n: round(float(d), 3) for n, d in zip(names, moved) if not d <= tol},
            "shifted_mm": {model.body(b).name: round(1000 * float(s), 1)
                           for b, s in zip(range(1, model.nbody), shift) if s > 0.001},
            "final_speed": float(np.abs(data.qvel).max()) if not nan else None}


def joint_check(xml: Path, seconds: float = 3.0) -> dict:
    """Drive each joint to each of its limits in turn, from its scanned position. A direction passes
    when the joint gets within its tolerance of the limit (the angle or distance that moves the part
    by ACCURACY_M; the same tolerance its drive was sized for), its own object moves less than
    ACCURACY_M, and no other object is pushed more than ACCURACY_M."""
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(xml))
    tols = json.loads((xml.parent / "joint_tol.json").read_text())
    roots = [b for b in range(1, model.nbody) if model.body_parentid[b] == 0]
    res = {}
    for a in range(model.nu):
        j = model.actuator_trnid[a, 0]
        lo, hi = model.jnt_range[j]
        root = model.body_rootid[model.jnt_bodyid[j]]
        tol = tols[model.actuator(a).name]
        out = {}
        q0 = float(mujoco.MjData(model).qpos[model.jnt_qposadr[j]])
        for side, lim in (("upper", hi), ("lower", lo)):
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            q0 = float(data.qpos[model.jnt_qposadr[j]])
            if abs(lim - q0) <= tol:
                continue
            x0 = data.xipos.copy()
            for _ in range(int(seconds / model.opt.timestep)):
                data.ctrl[a] = lim
                mujoco.mj_step(model, data)
            q = float(data.qpos[model.jnt_qposadr[j]])
            mv = np.linalg.norm(data.xipos - x0, axis=1)
            pushed = {model.body(b).name: round(float(mv[b]), 3) for b in roots
                      if b != root and mv[b] > spec.ACCURACY_M}
            ok = bool(np.isfinite(q) and abs(q - lim) <= tol and mv[root] < spec.ACCURACY_M and not pushed)
            out[side] = {"target": float(lim), "reached": q, "tolerance": tol, "object_moved_m": float(mv[root]),
                         "pushed": pushed, "ok": ok}
        res[model.actuator(a).name] = {"start": q0, "range": [float(lo), float(hi)], **out,
                                       "ok": any(v["ok"] for v in out.values())}
    return res


def run(run_dir: Path) -> dict:
    out = run_dir / "sim"
    out.mkdir(exist_ok=True)
    items, ctxs, T_desk = load(run_dir)
    u0 = dict(llm.usage)
    mp, jp = out / "materials.json", out / "joints.json"
    mats = json.loads(mp.read_text()) if mp.exists() else materials(run_dir, ctxs)
    mp.write_text(json.dumps(mats, indent=1))
    jts = json.loads(jp.read_text()) if jp.exists() else joints(run_dir, items, ctxs)
    jp.write_text(json.dumps(jts, indent=1))
    info = build(run_dir, items, ctxs, T_desk, mats, jts, out)
    offsets = resolve_overlaps(out / "scene.xml")
    info = build(run_dir, items, ctxs, T_desk, mats, jts, out, offsets)  # start positions without overlaps
    for n in info:
        if n in offsets:
            info[n]["start_shift_mm"] = round(1000 * float(np.linalg.norm(offsets[n])), 1)
    used = {k: llm.usage[k] - u0[k] for k in u0}
    jc = joint_check(out / "scene.xml")
    for a, r in jc.items():  # name the directions: Claude said which sign opens
        sgn = jts.get(a.removesuffix("_drive"), {}).get("open_direction", 1.0)
        for side in ("upper", "lower"):
            if side in r:
                r[side]["direction"] = "open" if (side == "upper") == (sgn > 0) else "close"
    rep = {"objects": info, "settle": settle(out / "scene.xml"), "joints": jc,
           "claude": {**used, "usd": llm.cost(used)}}
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep
