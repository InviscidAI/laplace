"""Same objects, same inputs, same feedback loop; only the modelling language differs.

  python scripts/compare_cad.py runs/desk [arm ...]     arms: a (Blender from primitives), cad (default: build123d, Blender where Claude picks it)

Each arm rebuilds OBJECTS with agent_build.rebuild (5 rounds), in the frames variant (c) was built
in, and is scored together with the existing (c) models on: held-out silhouette IoU, median
distance to the scan, hand-measured sizes, triangles, watertightness, standing, cost and time.
Writes <run>/compare_cad.json.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real2sim import agent_build, fit, llm, score, spec, stability  # noqa: E402
from real2sim.geometry import Poses  # noqa: E402

OBJECTS = ["tumbler", "chopsticks", "blue_pencil", "laptop", "cardboard_box_stack", "panda_plush", "mouse"]


def contexts(run):
    seg = run / "segment"
    items = json.loads((seg / "objects.json").read_text())
    L = np.load(seg / "labels.npz")
    shared = (o3d.io.read_triangle_mesh(str(run / "reference.ply")), Poses.load(run / "poses.npz"),
              np.load(seg / "masks.npz")["lab"], L["label"], fit.desk_frame(L["plane_n"], float(L["plane_d"])))
    out = {}
    for k, it in enumerate(items):
        if it["name"] in OBJECTS:
            ctx = agent_build.ObjectContext(run, k, it, shared, mode="c", building=False)  # (c)'s frames
            ctx.carried = agent_build.carried(run, it["name"], "c")
            ctx.names = [x["name"] for x in items]
            out[it["name"]] = ctx
    return out


MODELS = {"cad": llm.MODEL, "cad_sonnet": "claude-sonnet-5-5", "cad_haiku": "claude-haiku-5-5"}


def build(run, ctxs, arm):
    out = run / f"cmp_{arm}"
    out.mkdir(exist_ok=True)
    u0, t0 = dict(llm.usage), time.time()
    with ThreadPoolExecutor(len(ctxs)) as ex:
        reps = dict(ex.map(lambda n: (n, agent_build.rebuild(ctxs[n], out, 5, "cad" if arm in MODELS else arm,
                                                                   llm_model=MODELS.get(arm, llm.MODEL))), ctxs))
    used = {k: llm.usage[k] - u0[k] for k in u0}
    rep = {"objects": reps, "claude": {**used, "usd": llm.cost(used)}, "wall_s": time.time() - t0}
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep


def evaluate(run, ctxs, d):
    meas = spec.measurements(run)
    rows = {}
    for n, ctx in ctxs.items():
        p = d / f"{n}.ply"
        if not p.exists():
            rows[n] = None
            continue
        m = trimesh.load(p, process=False)
        m.apply_transform(np.linalg.inv(ctx.T))
        r = score.measure(m, ctx.P, ctx)
        r["heldout_iou"] = score.silhouette_iou(ctx, m, score.heldout_views(ctx))
        r["stands"] = bool(stability.check(m).get("stable"))
        if n in meas:
            what, true = meas[n]
            r["size_err_mm"] = 1000 * (score.size_of(r, what) - true)
        rows[n] = r
    return rows


def main(run, arms):
    run = Path(run)
    ctxs = contexts(run)
    for arm in arms:
        print(f"building arm {arm} ...", flush=True)
        build(run, ctxs, arm)
    res = {}
    for arm, d in [("c", run / "fit_c"), ("a", run / "cmp_a"), ("cadquery", run / "cmp_cadquery"),
                   ("cad", run / "cmp_cad"), ("cad_sonnet", run / "cmp_cad_sonnet"),
                   ("cad_haiku", run / "cmp_cad_haiku")]:
        if not d.exists():
            continue
        rep = json.loads((d / "report.json").read_text())
        res[arm] = {"rows": evaluate(run, ctxs, d),
                    "rounds": {n: len(rep["objects"].get(n, {}).get("history", [])) for n in ctxs},
                    "errors": {n: sum("error" in h for h in rep["objects"].get(n, {}).get("history", []))
                               for n in ctxs}}
        if arm != "c":
            res[arm].update(usd=rep["claude"]["usd"], wall_s=rep["wall_s"])
    (run / "compare_cad.json").write_text(json.dumps(res, indent=1, default=float))
    for arm, v in res.items():
        print(f"\n== {arm}  " + (f"${v['usd']:.2f}, {v['wall_s']:.0f} s" if "usd" in v else "(existing)"))
        for n, r in v["rows"].items():
            if r is None:
                print(f"  {n:20s} no model")
                continue
            se = f"{r['size_err_mm']:+.0f} mm" if "size_err_mm" in r else ""
            print(f"  {n:20s} held-out IoU {r['heldout_iou']:.2f}  median {1000 * r['median_m']:.1f} mm  "
                  f"{r['faces']:5d} tris  watertight {r['watertight']!s:5s} stands {r['stands']!s:5s} "
                  f"rounds {v['rounds'][n]} errors {v['errors'][n]}  {se}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
