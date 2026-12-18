"""Score Phases 2-3 on an ARKitScenes capture against its annotated 3D object boxes.

  python scripts/eval_arkit_objects.py runs/arkit_47204559 data/arkitscenes/47204559

Alignment: our camera centres (metric) are matched to ARKit's trajectory (Umeyama, using the time
offset and convention eval_arkit.py found), then our reference mesh is registered onto ARKit's laser
mesh by ICP. That alignment is used only to match objects to boxes. Sizes are compared in metres
from our models' own frames, so an error in our scale shows up.

An annotated box is "found" if the centre of one of our object models (variant c) falls inside it;
if several do, the one whose size is closest. Reported per box: height and footprint (long, short
side) errors. Our objects that match no box are listed too: ARKitScenes annotates only 17 furniture
classes, so most of those are real objects, not mistakes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_arkit import interp, load_traj, umeyama  # noqa: E402
from real2sim.geometry import Poses  # noqa: E402


def align(run: Path, data: Path) -> np.ndarray:
    ev = json.loads((run / "eval_arkit.json").read_text())
    poses = Poses.load(run / "poses.npz")
    R, t = poses.extrinsic[:, :, :3], poses.extrinsic[:, :, 3]
    ours = -np.einsum("sji,sj->si", R, t)
    times = np.array(json.loads((run / "frames.json").read_text())["times_s"])
    ts, c_w2c, c_c2w = load_traj(next(data.glob("*.traj")))
    cs = c_w2c if ev["traj_convention"] == "world-to-camera" else c_c2w
    q = ts[0] + times + ev["time_offset_s"]
    inside = (q >= ts[0] - 0.05) & (q <= ts[-1] + 0.05)
    s, Rm, tm, _ = umeyama(ours[inside], interp(ts, cs, q[inside]), full=True)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s * Rm, tm
    src = o3d.io.read_triangle_mesh(str(run / "reference.ply")).sample_points_uniformly(200000)
    src.transform(T)
    gt = o3d.io.read_triangle_mesh(str(next(data.glob("*_3dod_mesh.ply")))).sample_points_uniformly(400000)
    est = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True)
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
    for thr in (0.10, 0.05, 0.03):
        reg = o3d.pipelines.registration.registration_icp(src, gt, thr, np.eye(4), est, crit)
        src.transform(reg.transformation)
        T = reg.transformation @ T
    return T


def main(run, data):
    run, data = Path(run), Path(data)
    T = align(run, data)
    ann = json.loads(next(data.glob("*_3dod_annotation.json")).read_text())["data"]
    up = T[:3, :3] @ np.load(run / "segment" / "labels.npz")["plane_n"]
    up /= np.linalg.norm(up)
    boxes = []
    for a in ann:
        ob = a["segments"]["obbAligned"]
        ax = np.array(ob["normalizedAxes"]).reshape(3, 3)  # rows: box axes
        L = np.array(ob["axesLengths"])
        v = int(np.argmax(np.abs(ax @ up)))
        h = sorted([L[i] for i in range(3) if i != v], reverse=True)
        boxes.append({"label": a["label"], "c": np.array(ob["centroid"]), "ax": ax, "L": L,
                      "size": np.array([h[0], h[1], L[v]])})
    ours = {}
    for p in sorted((run / "fit_c").glob("*_frame.npz")):
        n = p.name[:-10]
        mp = run / "fit_c" / f"{n}.ply"
        if not mp.exists():
            continue
        m = trimesh.load(mp, process=False)
        Tl = np.load(p)["T"]
        loc = m.copy()
        loc.apply_transform(np.linalg.inv(Tl))
        e = loc.extents
        ours[n] = {"c": trimesh.transform_points(m.bounds.mean(0)[None], T)[0],
                   "size": np.array([max(e[0], e[1]), min(e[0], e[1]), e[2]])}
    rows, used = [], set()
    for b in boxes:
        cand = []
        for n, o in ours.items():
            lc = b["ax"] @ (o["c"] - b["c"])
            if (np.abs(lc) <= b["L"] / 2).all():
                cand.append((np.abs(o["size"] - b["size"]).sum(), n))
        if not cand:
            rows.append({"label": b["label"], "found": False, "true_m": b["size"].round(3).tolist()})
            continue
        _, n = min(cand)
        used.add(n)
        err = ours[n]["size"] - b["size"]
        rows.append({"label": b["label"], "found": True, "ours": n, "true_m": b["size"].round(3).tolist(),
                     "ours_m": ours[n]["size"].round(3).tolist(), "error_mm": (1000 * err).round(0).tolist()})
    found = [r for r in rows if r["found"]]
    out = {"boxes": len(rows), "found": len(found),
           "median_abs_size_error_mm": float(np.median(np.abs([r["error_mm"] for r in found]))) if found else None,
           "within_1cm": int(sum(np.all(np.abs(r["error_mm"]) <= 10) for r in found)),
           "per_box": rows, "our_objects": len(ours), "unmatched_ours": sorted(set(ours) - used)}
    print(json.dumps(out, indent=1))
    (run / "eval_arkit_objects.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
