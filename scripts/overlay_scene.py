"""Draw the reconstructed scene's objects into photos at their scanned poses, each object's outline in its
own colour over the photo.

  python scripts/overlay_scene.py runs/desk [frame ...]

Writes <run>/overlays/frame_<i>.jpg: [photo | models].
Models are hidden only where the reference scan is in front of them by more than its resolution."""
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real2sim import physics, render  # noqa: E402


def main(run, frames=None):
    run = Path(run)
    items, ctxs, T_desk = physics.load(run)
    names = list(ctxs)
    local = {n: physics.local_model(run, ctxs[n]) for n in names}
    scanned = [(trimesh.transform_points(local[n].vertices, ctxs[n].T), local[n].faces) for n in names]
    ctx0 = ctxs[names[0]]
    poses, lab = ctx0.poses, ctx0.lab
    H, W = lab.shape[1:]
    # occluder: the reference scan without any object
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(run / "reference.ply"))
    Vr, Fr = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    labv = np.load(run / "segment" / "labels.npz")["label"]
    bg = (Vr, Fr[~(labv[Fr] >= 0).all(1)])
    rng = np.random.default_rng(1)
    cols = {n: tuple(int(c) for c in rng.integers(60, 255, 3)) for n in names}
    out = run / "overlays"
    out.mkdir(exist_ok=True)
    frames = frames or sorted({ctxs[n].views[0] for n in ("black_wallet", "panda_plush", "monitor", "wet_wipes_pack")
                               if n in ctxs})
    for i in frames:
        img = cv2.imread(str(ctx0.frames[i]))
        K = render.full_K(poses, i, W, H)
        tiles = [img.copy()]
        for objs in (scanned,):
            gid, t, nrm, dirs = render.cast_behind(objs, bg, ctx0.res, K, poses.ext4(i), W, H)
            gid = gid + 1  # 0 = nothing, j + 1 = object j
            ov = img.copy()
            hit = (gid >= 1) & (gid <= len(objs))
            g = render.shade(nrm, dirs, hit)
            ov[hit] = (0.45 * ov[hit] + 0.55 * g[hit, None]).astype(np.uint8)
            for j, n in enumerate(names):
                mk = (gid == j + 1).astype(np.uint8)
                cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(ov, cs, -1, cols[n], 2)
                if mk.any():
                    ys, xs = np.where(mk)
                    cv2.putText(ov, n, (int(xs.mean()) - 30, int(ys.min()) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                cols[n], 1, cv2.LINE_AA)
            tiles.append(ov)
        for tl, label in zip(tiles, ("photo", "reconstruction")):
            cv2.putText(tl, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(tl, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1, cv2.LINE_AA)
        p = out / f"frame_{i:03d}.jpg"
        cv2.imwrite(str(p), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(p)


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]] or None)
