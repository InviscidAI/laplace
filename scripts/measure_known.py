"""Measure hand-measured objects in a run: Claude marks each object's end points in every frame
where it is fully visible; each segment is measured in the reconstruction (metric poses.npz);
the median per object is compared with the true length.

  python scripts/measure_known.py runs/desk "chopsticks (pair, lying on the desk):tip to tip, full length:0.248" ...
"""
import base64
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import anthropic
import cv2
import numpy as np
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real2sim.geometry import Poses, conf_masks  # noqa: E402
from real2sim.scale_objects import edge_length, resized_size  # noqa: E402


class Found(BaseModel):
    name: str
    fully_visible: bool
    x1: float
    y1: float
    x2: float
    y2: float
    certainty: Literal["high", "medium", "low"]


class Answer(BaseModel):
    objects: list[Found]


def ask(client, img_path, objects):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    rw, rh = resized_size(w, h)
    if (rw, rh) != (w, h):
        img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
    data = base64.standard_b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()).decode()
    listing = "\n".join(f"- name '{o['name']}': {o['what']}; segment: {o['segment']}" for o in objects)
    prompt = f"""This image ({rw} x {rh} px) is a frame of a phone video of a desk. For each object below,
say whether the whole segment described is visible (both ends in view and unoccluded). If it is,
give the two end points of that segment in absolute pixel coordinates of this image (x right,
y down), placed exactly on the object's ends. If not, set fully_visible false and points to 0.
Return one entry per object, using the given name.
{listing}"""
    r = client.messages.parse(
        model="claude-opus-5-5", max_tokens=16000, output_config={"effort": "high"},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
            {"type": "text", "text": prompt}]}],
        output_format=Answer)
    return (r.parsed_output.objects if r.parsed_output else []), (rw, rh)


def main(run, specs):
    run = Path(run)
    objects = []
    for s in specs:
        what, segment, metres = s.rsplit(":", 2)
        objects.append({"name": what.split(" (")[0], "what": what, "segment": segment, "metres": float(metres)})
    poses = Poses.load(run / "poses.npz")
    S, H, W = poses.depth.shape
    masks = conf_masks(poses, 0.9)
    frames = sorted((run / "frames").glob("*.png"))
    client = anthropic.Anthropic()

    def one(i):
        src = run / "frames_full" / f"{frames[i].stem}.jpg"
        return i, *ask(client, src, objects)

    with ThreadPoolExecutor(10) as ex:
        res = list(ex.map(one, range(len(frames))))
    rows = []
    for i, found, (rw, rh) in res:
        for f in found:
            if not f.fully_visible or f.certainty == "low":
                continue
            a, b = (f.x1 * W / rw, f.y1 * H / rh), (f.x2 * W / rw, f.y2 * H / rh)
            L = edge_length(poses, i, a, b, masks)
            if L:
                rows.append({"frame": i, "name": f.name, "metres": L, "px": float(np.hypot(a[0] - b[0], a[1] - b[1])),
                             "certainty": f.certainty, "p1": a, "p2": b})
    summary = {}
    for o in objects:
        ms = [r["metres"] for r in rows if r["name"] == o["name"]]
        if not ms:
            summary[o["name"]] = {"true_m": o["metres"], "n": 0}
            continue
        med = float(np.median(ms))
        summary[o["name"]] = {"true_m": o["metres"], "n": len(ms), "median_m": med,
                              "error_mm": 1000 * (med - o["metres"]), "error_pct": 100 * (med / o["metres"] - 1),
                              "iqr_mm": 1000 * float(np.subtract(*np.percentile(ms, [75, 25])))}
    out = {"scale": json.loads((run / "scale.json").read_text()).get("used"), "summary": summary, "rows": rows}
    (run / "known_objects.json").write_text(json.dumps(out, indent=2))
    for k, v in summary.items():
        if v["n"]:
            print(f"{k:12s} true {1000*v['true_m']:6.1f} mm  measured {1000*v['median_m']:6.1f} mm  "
                  f"error {v['error_mm']:+6.1f} mm ({v['error_pct']:+.1f}%)  n={v['n']} IQR {v['iqr_mm']:.1f} mm")
        else:
            print(f"{k:12s} not found")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
