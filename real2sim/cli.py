"""real2sim CLI. Phase 1: video -> frames -> poses/depth (Modal) -> metric scale -> reference mesh -> checks.

  real2sim recon desk.mp4 runs/desk                       # scale from MoGe-2 metric depth
  real2sim recon desk.mp4 runs/desk --ref 12:101,388:402,377:0.297   # scale from a known length
  real2sim scale runs/desk --ref ...      # (re)set metric scale, then fuse again
  real2sim fuse runs/desk                 # rebuild the reference mesh
  real2sim check runs/desk                # overlays + depth agreement
  real2sim measure runs/desk 12 101,388 402,377
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import open3d as o3d

from . import frames as frames_mod
from . import geometry as geo


def _frames(run: Path) -> list[Path]:
    return sorted((run / "frames").glob("*.png"))


def cmd_frames(a) -> None:
    out = frames_mod.run(Path(a.source), Path(a.run), n=a.n, fps=a.fps)
    print(f"{len(out)} frames -> {Path(a.run) / 'frames'}")


def cmd_poses(a) -> None:
    import cv2
    import modal

    run = Path(a.run)
    frames = _frames(run)
    pngs = [p.read_bytes() for p in frames]
    h, w = cv2.imread(str(frames[0])).shape[:2]
    jpgs = [(run / "frames_full" / f"{p.stem}.jpg").read_bytes() for p in frames]
    vggt = modal.Function.from_name("real2sim", "vggt_poses")
    moge = modal.Function.from_name("real2sim", "moge_depth")
    t0 = time.time()
    poses_call = vggt.spawn(pngs, a.model)
    metric_call = moge.spawn(jpgs, (w, h))
    (run / "poses_raw.npz").write_bytes(poses_call.get())
    K = geo.Poses.load(run / "poses_raw.npz").intrinsic
    ratio = float((K[:, 0, 0] / K[:, 1, 1]).mean())
    if abs(ratio - 1) > 0.05:
        print(f"WARNING: fx/fy = {ratio:.2f}; phone pixels are square, so the poses are suspect")
    (run / "metric_depth.npz").write_bytes(metric_call.get())
    print(f"poses + metric depth for {len(pngs)} frames in {time.time() - t0:.0f}s")


def cmd_scale(a) -> None:
    import numpy as np

    run = Path(a.run)
    raw = geo.Poses.load(run / "poses_raw.npz")
    info: dict = {"refs": a.ref or []}
    auto = None
    if (run / "metric_depth.npz").exists():
        md = np.load(run / "metric_depth.npz")
        auto, stats = geo.scale_from_metric_depth(raw, md["depth"], md["mask"])
        info["auto"] = {"metres_per_unit": auto, **{k: v for k, v in stats.items() if k != "per_frame"}}
        print(f"auto scale (MoGe-2): {auto:.5f} m/unit, spread across frames (IQR) {stats['iqr_pct']:.1f}%")
    objects = None
    if not a.no_objects:
        from . import scale_objects
        objects, rep = scale_objects.run(run, raw, k=a.object_frames, prior=auto)
        scale_objects.save_report(run, rep)
        n = sum(v["used"] for v in rep["votes"])
        info["objects"] = {"metres_per_unit": objects, "votes": len(rep["votes"]), "used": n,
                           "weight": rep.get("weight_used", 0.0)}
        names = sorted({v["object"] for v in rep["votes"] if v["used"]})
        print(f"standard-size objects: {objects if objects is None else round(objects, 5)} m/unit "
              f"from {n}/{len(rep['votes'])} marks ({', '.join(names) or 'none'})")
        if objects and rep.get("weight_used", 0) < a.min_object_weight:
            print(f"  too little evidence (weight {rep['weight_used']:.2f} < {a.min_object_weight}); not used")
            objects = None
    if a.ref:
        s = geo.scale_from_refs(raw, a.ref)
        info["ref_metres_per_unit"] = s
        print(f"reference scale: {s:.5f} m/unit from {len(a.ref)} length(s)")
        if auto:
            info["auto_vs_ref_pct"] = 100 * (auto - s) / s
            print(f"auto differs from reference by {info['auto_vs_ref_pct']:+.1f}%")
        info["used"] = "ref"
        if objects:
            info["objects_vs_ref_pct"] = 100 * (objects - s) / s
            print(f"objects differ from reference by {info['objects_vs_ref_pct']:+.1f}%")
    elif objects:
        s = objects
        info["used"] = "objects"
    elif auto:
        s = auto
        info["used"] = "auto"
    else:
        s = 1.0
        info["used"] = "none"
        print("no metric depth and no --ref: scene stays in model units")
    poses = raw.scaled(s) if s != 1.0 else raw
    poses.save(run / "poses.npz")
    info["metres_per_unit"] = s
    (run / "scale.json").write_text(json.dumps(info, indent=2))


def cmd_fuse(a) -> None:
    run = Path(a.run)
    poses = geo.Poses.load(run / "poses.npz")
    mesh, voxel = geo.fuse(poses, _frames(run), voxel=a.voxel, keep=a.keep)
    o3d.io.write_triangle_mesh(str(run / "reference.ply"), mesh)
    unit = "m" if poses.scale != 1.0 else "units"
    print(f"reference mesh: {len(mesh.vertices)} verts, {len(mesh.triangles)} tris, "
          f"voxel {voxel:.4f} {unit} -> {run / 'reference.ply'}")


def cmd_check(a) -> None:
    run = Path(a.run)
    poses = geo.Poses.load(run / "poses.npz")
    mesh = o3d.io.read_triangle_mesh(str(run / "reference.ply"))
    s = geo.check(mesh, poses, _frames(run), run / "check", keep=a.keep)
    print(f"coverage {s['mean_coverage']:.0%}, median relative depth error "
          f"{s['median_rel_depth_err']:.1%}, metric={s['metric']} -> {run / 'check'}")


def cmd_measure(a) -> None:
    run = Path(a.run)
    poses = geo.Poses.load(run / "poses.npz")
    mesh_path = run / "reference.ply"
    mesh = o3d.io.read_triangle_mesh(str(mesh_path)) if mesh_path.exists() else None
    p1 = [float(v) for v in a.p1.split(",")]
    p2 = [float(v) for v in a.p2.split(",")]
    d = geo.measure(poses, a.frame, p1, p2, mesh)
    unit = "m" if poses.scale != 1.0 else "model units"
    print(f"{d:.4f} {unit}" + (f"  (error {100 * (d - a.expect):+.1f} cm)" if a.expect else ""))


def cmd_recon(a) -> None:
    cmd_frames(a)
    cmd_poses(a)
    cmd_scale(a)
    cmd_fuse(a)
    cmd_check(a)


def cmd_objects(a) -> None:
    """Objects: segment, then rebuild each object with Claude from its scan (variant c), and score.
    --compare also builds variant (a) for the Phase 2 comparison."""
    import json

    from . import agent_build, fit, llm, score, segment
    run = Path(a.run)
    rep = segment.run(run)
    if not (run / "segment" / "supports.json").exists():
        items = [segment.Item(**d) for d in json.loads((run / "segment" / "objects.json").read_text())]
        (run / "segment" / "supports.json").write_text(json.dumps(segment.supports(run, items), indent=1))
    print(f"segmented: {sum(v['found'] for v in rep['objects'].values())} of {len(rep['objects'])} objects")
    fit.run(run)  # variant (b); cheap, and (c)'s placement uses the same frame
    if not a.no_agent:
        from . import build
        r = build.run(run, rounds=a.rounds, poi=tuple(a.poi))
        n_re = sum("rebuild" in v for v in r["objects"].values())
        print(f"built {len(r['objects'])} objects ({n_re} rebuilt after review): "
              f"${r['claude']['usd']:.2f}, {r['wall_s']:.0f} s")
        for mode in (("a", "c") if a.compare else ()):
            r = agent_build.run(run, rounds=a.rounds, mode=mode)
            print(f"agent variant ({mode}): ${r['claude']['usd']:.2f}, {r['wall_s']:.0f} s")
    if not a.no_agent:
        s = score.run(run)
        for k, v in s["scene"].items():
            print(f"{k:7s} PSNR {v['psnr_db']:.1f} dB")
    print(f"Claude total this run: ${llm.cost():.2f}")


def cmd_sim(a) -> None:
    """Textures (stage 5): bake photo textures onto the built models and score them on held-out frames.
    --physics also runs stage 6 (materials and joints with Claude, MJCF/URDF, MuJoCo and Genesis checks);
    it is off until the reconstruction is right."""
    import subprocess
    import sys

    from . import llm, physics, textures
    run = Path(a.run)
    textures.run(run)
    ps = textures.psnr(run)
    print(f"held-out PSNR: {ps['textured_full']:.1f} dB whole frame; objects {ps['textured_objects']:.1f} dB "
          f"textured vs {ps['flat_objects']:.1f} dB flat colour")
    if not a.physics:
        return
    rep = physics.run(run)
    st = rep["settle"]
    print(f"MuJoCo: settles {st['settled']}, largest move {1000 * st['max_move_m']:.0f} mm")
    for k, v in rep["joints"].items():
        dirs = ", ".join(f"{r['direction']} {'ok' if r['ok'] else 'pushes ' + ', '.join(r['pushed']) or 'fails'}"
                         for s_, r in v.items() if isinstance(r, dict))
        print(f"  {k}: {dirs or 'range smaller than its tolerance; not tested'}")
    gpy = Path(__file__).resolve().parent.parent / ".venv-genesis" / "bin" / "python"
    if gpy.exists():
        out = subprocess.run([str(gpy), str(gpy.parent.parent.parent / "scripts" / "genesis_check.py"),
                              str(run / "sim" / "scene.xml")], capture_output=True, text=True)
        print("Genesis:", (out.stdout.strip().splitlines() or [out.stderr[-500:]])[-1])
    else:
        print("Genesis: skipped (no .venv-genesis; see README)", file=sys.stderr)
    print(f"Claude total this run: ${llm.cost():.2f}")


def cmd_agent(a) -> None:
    """The planner agent: video in, one model per object out (real2sim/agent.py)."""
    from . import agent
    r = agent.run(Path(a.video).resolve(), Path(a.work).resolve())
    print(f"done: ${r['usd']:.2f}, {r['wall_s']:.0f} s")


def main() -> None:
    p = argparse.ArgumentParser(prog="real2sim")
    sub = p.add_subparsers(required=True)

    def add(name, fn, *args):
        sp = sub.add_parser(name)
        for arg in args:
            arg(sp)
        sp.set_defaults(fn=fn)
        return sp

    src = lambda sp: sp.add_argument("source", help="video file or folder of photos")
    run = lambda sp: sp.add_argument("run", help="run directory, e.g. runs/desk")
    n = lambda sp: (sp.add_argument("--n", type=int, default=40), sp.add_argument("--fps", type=float, default=4.0))
    model = lambda sp: sp.add_argument("--model", default="facebook/VGGT-1B")
    def ref(sp):
        sp.add_argument("--ref", action="append",
                        help="FRAME:X1,Y1:X2,Y2:METRES, a known length in frames/FRAME.png")
        sp.add_argument("--no-objects", action="store_true",
                        help="skip finding standard-size objects with Claude")
        sp.add_argument("--object-frames", type=int, default=8)
        sp.add_argument("--min-object-weight", type=float, default=1.0,
                        help="evidence needed to trust objects (high=1, medium=0.5, low=0.15 per mark)")
    fuse = lambda sp: (sp.add_argument("--voxel", type=float), sp.add_argument("--keep", type=float, default=0.9,
                     help="fraction of most-confident depth pixels kept per frame"))
    keep = lambda sp: sp.add_argument("--keep", type=float, default=0.7)

    add("frames", cmd_frames, src, run, n)
    add("poses", cmd_poses, run, model)
    add("scale", cmd_scale, run, ref)
    add("agent", cmd_agent, lambda sp: sp.add_argument("video"), lambda sp: sp.add_argument("work"))
    add("sim", cmd_sim, run, lambda sp: sp.add_argument("--physics", action="store_true",
                                                        help="also write and check the physics scene"))
    add("fuse", cmd_fuse, run, fuse)
    add("check", cmd_check, run, keep)
    m = add("measure", cmd_measure, run)
    m.add_argument("frame", type=int)
    m.add_argument("p1")
    m.add_argument("p2")
    m.add_argument("--expect", type=float, help="true length in metres, to print the error")
    add("recon", cmd_recon, src, run, n, model, ref, fuse)
    o = add("objects", cmd_objects, run)
    o.add_argument("--rounds", type=int, default=5, help="agent rebuild rounds per object")
    o.add_argument("--no-agent", action="store_true", help="primitive fit (variant b) only, no Claude")
    o.add_argument("--compare", action="store_true", help="also build variants (a) and (c), to compare")
    o.add_argument("--poi", nargs="*", default=[], help="points of interest: objects built by the strong model")

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
