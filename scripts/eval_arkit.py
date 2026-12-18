"""Score scale estimates on an ARKitScenes capture against ARKit's metric camera trajectory.

  python scripts/eval_arkit.py runs/arkit_41069048 data/arkitscenes/41069048/lowres_wide.traj

Our camera centres (raw VGGT units) are aligned to ARKit's with a similarity transform
(Umeyama); its scale is the true metres-per-unit. The time offset between the .mov and the
trajectory clock is found by searching for the lowest alignment residual.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real2sim.geometry import Poses  # noqa: E402


def load_traj(path):
    rows = np.loadtxt(path)
    ts, aa, t = rows[:, 0], rows[:, 1:4], rows[:, 4:7]
    centres_w2c, centres_c2w = [], []
    for a, tr in zip(aa, t):
        R, _ = cv2.Rodrigues(a)
        centres_w2c.append(-R.T @ tr)   # if the traj stores world-to-camera
        centres_c2w.append(tr)          # if it stores camera-to-world
    return ts, np.array(centres_w2c), np.array(centres_c2w)


def umeyama(src, dst, full=False):
    """s, R, t minimising |dst - (s R src + t)|; returns s and the RMS residual."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum()
    t = mu_d - s * R @ mu_s
    res = np.sqrt(((dst - (s * (R @ src.T).T + t)) ** 2).sum(1).mean())
    return (s, R, t, res) if full else (s, res)


def mesh_scale(run, ours, dst, s, gt_mesh):
    """Refine the trajectory alignment by ICP (with scale) of our mesh onto ARKit's mesh.
    Returns true metres/unit and the median distance (m) to ARKit's mesh at that scale."""
    import open3d as o3d
    s0, R, t, _ = umeyama(ours, dst, full=True)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s0 * R, t
    used = json.loads((run / "scale.json").read_text())["metres_per_unit"]
    m = o3d.io.read_triangle_mesh(str(run / "reference.ply"))
    m.scale(1 / used, center=(0, 0, 0))
    src = m.sample_points_uniformly(200000)
    src.transform(T)
    gt = o3d.io.read_triangle_mesh(str(gt_mesh)).sample_points_uniformly(400000)
    est = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True)
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
    s = s0
    for thr in (0.10, 0.05, 0.03):
        reg = o3d.pipelines.registration.registration_icp(src, gt, thr, np.eye(4), est, crit)
        src.transform(reg.transformation)
        s *= np.cbrt(np.linalg.det(reg.transformation[:3, :3]))
    d = np.asarray(src.compute_point_cloud_distance(gt))
    return float(s), float(np.median(d)), float(reg.fitness)


def interp(ts, xs, q):
    return np.stack([np.interp(q, ts, xs[:, k]) for k in range(3)], 1)


def main(run, traj):
    run = Path(run)
    raw = Poses.load(run / "poses_raw.npz")
    times = np.array(json.loads((run / "frames.json").read_text())["times_s"])
    R, t = raw.extrinsic[:, :, :3], raw.extrinsic[:, :, 3]
    ours = -np.einsum("sji,sj->si", R, t)  # -R^T t
    ts, c_w2c, c_c2w = load_traj(traj)
    best = None
    for name, cs in (("world-to-camera", c_w2c), ("camera-to-world", c_c2w)):
        for off in np.arange(-times.max() - 1, times.max() + 1, 0.02):
            q = ts[0] + times + off
            inside = (q >= ts[0] - 0.05) & (q <= ts[-1] + 0.05)
            if inside.sum() < max(10, 0.35 * len(q)):
                continue
            s, res = umeyama(ours[inside], interp(ts, cs, q[inside]))
            if best is None or res < best[2]:
                best = (s, off, res, name, inside)
    s_true, off, res, conv, inside = best
    ours, times = ours[inside], times[inside]
    extent = np.linalg.norm(ours.max(0) - ours.min(0)) * s_true
    out = {"true_metres_per_unit": s_true, "time_offset_s": round(off, 2), "traj_convention": conv,
           "align_rms_m": res, "camera_path_extent_m": extent, "estimates": {}}
    gt_mesh = next(Path(traj).parent.glob("*_3dod_mesh.ply"), None)
    if gt_mesh is not None:
        cs = c_w2c if conv == "world-to-camera" else c_c2w
        s_mesh, med, fit = mesh_scale(run, ours, interp(ts, cs, ts[0] + times + off), s_true, gt_mesh)
        out.update({"traj_metres_per_unit": s_true, "mesh_metres_per_unit": s_mesh,
                    "traj_vs_mesh_pct": 100 * (s_true / s_mesh - 1), "icp_fitness": fit,
                    "median_dist_to_arkit_mesh_m": med})
        s_true = s_mesh  # the mesh registration is the tighter of the two
        out["true_metres_per_unit"] = s_true
    info = json.loads((run / "scale.json").read_text())
    cands = {"moge2": info.get("auto", {}).get("metres_per_unit"),
             "objects": info.get("objects", {}).get("metres_per_unit"),
             "ref": info.get("ref_metres_per_unit"),
             "used": info.get("metres_per_unit")}
    for k, v in cands.items():
        if v:
            out["estimates"][k] = {"metres_per_unit": v, "error_pct": 100 * (v / s_true - 1)}
    print(json.dumps(out, indent=2))
    (run / "eval_arkit.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:3])
