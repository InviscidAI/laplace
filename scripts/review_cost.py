"""What a fresh-eyes reviewer costs, and what it catches.

  python scripts/review_cost.py runs/desk cmp_cad_haiku cmp_cad [--effort high]

For each object an arm built, one new Opus thread sees only the object's name and description and
the final feedback sheet (per view: photo | model drawn into the photo | silhouettes; then the scan
and the model from three sides) and returns a verdict. No history, no builder reasoning.
Writes <run>/<arm>/review.json.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import cv2
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real2sim import llm  # noqa: E402


class Problem(BaseModel):
    view: str = Field(description="which view or panel shows it")
    what: str = Field(description="the defect, concretely: what is missing, extra, too long, too short, by roughly how much")


class Verdict(BaseModel):
    verdict: Literal["pass", "fail"]
    problems: list[Problem]
    confidence: float = Field(description="0-1: how sure you are of the verdict")


PROMPT = """You are checking a 3D model built by someone else. It stands in for one real object in a robot
physics simulator: "{name}" - {description}.

The image is a sheet, top to bottom:
- one row per camera view: [photo of the real scene | the model drawn into the same photo (grey shading)
  | silhouettes: green = both, red = real object only, blue = model only];
- then the raw 3D scan of the object (grey, top row) and the model (orange, bottom row), from the same
  three viewpoints. The scan has only what the camera saw, so it can be missing parts of the object.

The model is meant to be a clean, low-poly stand-in: right overall shape and size (to about 1 cm), right
flat faces, handles, lids and openings. Printed graphics, texture and fine surface detail do not matter.

Fail it only for a defect you can name and point to in a view, that would change how a robot touches or
sees the object: a part missing or extra, wrong length, width or height by more than about 1 cm, wrong
shape. Silhouette edges a few pixels off, or red/blue fringes along the outline, are not defects."""


def review(run: Path, arm: str, name: str, item: dict, effort: str):
    sheet = cv2.imread(str(run / arm / f"{name}_views.jpg"))
    u0 = dict(llm.usage)
    v = llm.parse([llm.image_block(sheet)[0],
                   {"type": "text", "text": PROMPT.format(name=name, description=item["description"])}],
                  Verdict, effort=effort, max_tokens=8000)
    return name, {**v.model_dump(), "usd_est": llm.usage["usd"] - u0["usd"]}


def main(run, arms, effort="high"):
    run = Path(run)
    items = {i["name"]: i for i in json.loads((run / "segment" / "objects.json").read_text())}
    for arm in arms:
        names = sorted(p.name[:-10] for p in (run / arm).glob("*_views.jpg"))
        u0 = dict(llm.usage)
        with ThreadPoolExecutor(len(names)) as ex:
            res = dict(ex.map(lambda n: review(run, arm, n, items[n], effort), names))
        used = {k: llm.usage[k] - u0[k] for k in u0}
        out = {"effort": effort, "claude": used, "objects": res}
        (run / arm / f"review_{effort}.json").write_text(json.dumps(out, indent=1))
        print(f"\n== {arm} (effort {effort}): ${used['usd']:.3f} for {len(names)} objects, "
              f"{used['input_tokens']} in / {used['output_tokens']} out")
        for n, r in res.items():
            print(f"  {n:20s} {r['verdict']:4s} {r['confidence']:.2f}  " +
                  "; ".join(f"[{p['view']}] {p['what']}" for p in r["problems"])[:300])


if __name__ == "__main__":
    a = sys.argv[1:]
    eff = "high"
    if "--effort" in a:
        i = a.index("--effort"); eff = a[i + 1]; a = a[:i] + a[i + 2:]
    main(a[0], a[1:], eff)
