"""Pick MuJoCo's friction-cone settings from a test with a known answer, not from a scene.

A 45 g block with friction 0.4 (friction angle 21.8 deg) sits on slopes of 3, 10, 18 and 25 deg for
3 s. Physically it must stay put below 21.8 deg and slide above it. MuJoCo's soft contacts let it
creep below the friction angle; elliptic cones with a larger impratio reduce the creep. We use the
smallest impratio whose creep is within 0.1 mm of the converged value (impratio 50).

  .venv/bin/python scripts/calibrate_contacts.py
"""
import mujoco
import numpy as np

MU = 0.4


def slip(slope, opt):
    a = np.radians(slope)
    xml = f"""<mujoco><option {opt}/><worldbody>
<body euler="0 {slope} 0"><geom type="box" size="1 1 0.01" friction="0 0 0"/></body>
<body pos="0 0 {0.01 / np.cos(a) + 0.01}" euler="0 {slope} 0"><freejoint/>
  <geom type="box" size="0.025 0.025 0.01" mass="0.045" friction="{MU} 0.005 0.0001"/></body>
</worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    x0 = d.xipos[2].copy()
    for _ in range(int(3 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return float(np.linalg.norm(d.xipos[2] - x0))


def main():
    below = [3, 10, 18]
    ref = max(slip(s, 'cone="elliptic" impratio="50"') for s in below)
    for r in (1, 2, 5, 10, 20, 50):
        worst = max(slip(s, f'cone="elliptic" impratio="{r}"') for s in below)
        slides = slip(25, f'cone="elliptic" impratio="{r}"') > 0.1
        print(f"impratio {r:3d}: worst creep below friction angle {1000 * worst:.2f} mm; slides above it: {slides}")
        if worst - ref <= 1e-4 and slides:
            print(f"-> impratio {r}")
            return r


if __name__ == "__main__":
    main()
