"""Does a model stand on its own? Drop it (object frame, z up, resting on z = 0) onto flat ground in
MuJoCo (default settings, uniform density: only the shape is judged) and see whether it moves.
Only the convex hull can touch flat ground, so it is the contact shape.
Stable = after `seconds`, no point of the model has moved more than ACCURACY_M."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import trimesh

from . import spec


def check(model_local: trimesh.Trimesh, seconds: float = 2.0) -> dict:
    import mujoco
    # On flat ground only the convex hull can touch, so the hull is the exact contact shape; the
    # centre of mass and inertia come from the model itself (uniform density, 1 kg).
    hull = model_local.convex_hull
    solid = model_local if model_local.is_watertight and model_local.volume > 0 else hull
    com = solid.center_mass
    I = solid.moment_inertia / max(solid.volume, 1e-12)  # trimesh: density 1 -> per unit mass
    with tempfile.TemporaryDirectory() as d:
        hull.export(Path(d) / "h.stl")
        xml = f"""<mujoco><compiler meshdir="{d}" boundmass="0.001" boundinertia="1e-9"/>
  <asset><mesh name="h" file="h.stl"/></asset>
  <worldbody><geom type="plane" size="5 5 0.01"/>
    <body pos="0 0 {max(0.0, -float(model_local.bounds[0, 2]))}"><freejoint/>
      <inertial pos="{com[0]} {com[1]} {com[2]}" mass="1" fullinertia="{I[0,0]} {I[1,1]} {I[2,2]} {I[0,1]} {I[0,2]} {I[1,2]}"/>
      <geom type="mesh" mesh="h" mass="0"/></body>
  </worldbody></mujoco>"""
        (Path(d) / "s.xml").write_text(xml)
        try:
            m = mujoco.MjModel.from_xml_path(str(Path(d) / "s.xml"))
        except Exception as e:  # noqa: BLE001
            return {"stable": False, "error": str(e)[:300]}
    data = mujoco.MjData(m)
    mujoco.mj_forward(m, data)

    def pts():
        return model_local.vertices @ data.xmat[1].reshape(3, 3).T + data.xpos[1]
    p0 = pts()
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, data)
        if not np.isfinite(data.qpos).all():
            return {"stable": False, "error": "simulation blew up"}
    move = float(np.linalg.norm(pts() - p0, axis=1).max())
    up = data.xmat[1].reshape(3, 3)[:, 2]
    tilt = float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))
    stable = move <= spec.ACCURACY_M
    how = "" if stable else (f"it tips over by {tilt:.0f} degrees" if tilt > 1
                             else "it slides or rocks") + f"; parts of it move {100 * move:.1f} cm"
    return {"stable": stable, "max_point_move_m": move, "tilt_deg": tilt, "how": how}
