"""Load the exported MJCF scene in Genesis (CPU), step it, and report whether objects stay put.

  .venv-genesis/bin/python scripts/genesis_check.py runs/desk/sim/scene.xml
"""
import json
import sys

import numpy as np


def main(xml, seconds=2.0, joints=None):
    import genesis as gs
    gs.init(backend=gs.cpu, logging_level="warning")
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.002),
                     rigid_options=gs.options.RigidOptions(friction_cone=gs.friction_cone.elliptic,
                                                           enable_torsional_friction=True),
                     show_viewer=False)
    ent = scene.add_entity(gs.morphs.MJCF(file=xml))
    scene.build()
    links = ent.links
    p0 = np.array([l.get_pos().cpu().numpy() for l in links])
    for _ in range(int(seconds / 0.002)):
        scene.step()
    p1 = np.array([l.get_pos().cpu().numpy() for l in links])
    mv = np.linalg.norm(p1 - p0, axis=1)
    out = {"loads": True, "links": len(links), "finite": bool(np.isfinite(p1).all()),
           "max_move_m": float(np.nanmax(mv)),
           "moved_over_2cm": [l.name for l, d in zip(links, mv) if not d <= 0.02]}
    # open each joint (the passing direction from the MuJoCo report) with a position drive
    for name, target in (joints or {}).items():
        j = ent.get_joint(name)
        dof = j.dofs_idx_local
        ent.set_dofs_kp(np.full(len(dof), 200.0), dof)
        ent.set_dofs_kv(np.full(len(dof), 20.0), dof)
        q0 = float(ent.get_dofs_position(dof).cpu().numpy()[0])
        for _ in range(int(seconds / 0.002)):
            ent.control_dofs_position(np.full(len(dof), target), dof)
            scene.step()
        q = float(ent.get_dofs_position(dof).cpu().numpy()[0])
        out.setdefault("joints", {})[name] = {"start": q0, "target": target, "reached": q,
                                              "ok": abs(q - target) < 0.1 * abs(target - q0) + 1e-3}
    print(json.dumps(out))


if __name__ == "__main__":
    from pathlib import Path
    xml = Path(sys.argv[1])
    rep = xml.parent / "report.json"
    targets = {}
    if rep.exists():
        for a, r in json.loads(rep.read_text())["joints"].items():
            ok = [v for v in r.values() if isinstance(v, dict) and v.get("ok") and v.get("direction") == "open"]
            if ok:
                targets[a.removesuffix("_drive") + "_joint"] = ok[0]["target"]
    main(str(xml), joints=targets)
