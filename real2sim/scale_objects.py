"""Metric scale from objects of standard size, found by a vision model (Claude).

Claude looks at full-resolution frames and marks edges of objects whose real size is
standardised (keyboard key pitch, 96-well plates, A4/Letter paper, doors, outlets, ...).
Each edge is measured in the reconstruction; metres / measured length is one vote for the
scale. Votes are combined with a weighted median, and the MoGe-2 estimate is used only to
throw out votes that disagree with it wildly (wrong object, wrong edge).
"""
from __future__ import annotations

import base64
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import anthropic
import cv2
import numpy as np
from pydantic import BaseModel, Field

from .geometry import Poses

MODEL = "claude-opus-5-5"
MAX_EDGE, MAX_TOKENS = 2576, 4784  # high-resolution vision tier (Claude 4.7 and later)

PROMPT = """You are helping set the metric scale of a 3D reconstruction from a phone video.

Find objects in this image whose real-world size is STANDARDISED, so a dimension is known without
measuring. Good examples: keyboard key pitch (19.05 mm between key centres; measure across several
keys, e.g. 10 keys = 190.5 mm), ANSI/ISO keyboard width for a known layout, A4 (210 x 297 mm) or US
Letter (215.9 x 279.4 mm) paper, ID-1 cards (85.6 x 54 mm), SBS microplates / tip racks
(127.76 x 85.48 mm), standard interior doors (US 2032 mm tall, EU 1981-2040 mm: lower confidence),
wall outlets and switch plates (US single-gang plate 114.3 x 69.9 mm), standard bricks, ceiling
tiles (600 x 600 mm or 2 x 2 ft), floor tiles only if the size is evident, US soda cans
(122 mm tall, 66 mm wide), standard bottles of a recognisable product, toilet seat height
(~400-430 mm: low confidence), kitchen counter height (~900-915 mm: low confidence).

Rules:
- Only include an object if its size really is standardised. Furniture, people, plants, monitors of
  unknown model, or "typical" sizes with wide variation are NOT acceptable unless low confidence.
- For each object give ONE straight dimension you can see clearly, with both endpoints visible and
  unoccluded, ideally on a face roughly facing the camera. Put endpoints exactly on the ends of that
  dimension (corners or edges), in absolute pixel coordinates of this image (x right, y down).
- Prefer longer dimensions: a 30 cm edge beats a 2 cm one.
- Return an empty list if nothing qualifies. Never guess.
"""


class Mark(BaseModel):
    object: str = Field(description="what it is, e.g. 'A4 sheet', 'keyboard (10 key pitches)'")
    dimension: str = Field(description="which dimension, e.g. 'long edge', 'height of door leaf'")
    metres: float = Field(description="the standard length of that dimension in metres")
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: Literal["high", "medium", "low"]
    why_standard: str


class Marks(BaseModel):
    marks: list[Mark]


WEIGHT = {"high": 1.0, "medium": 0.5, "low": 0.15}


def resized_size(width: int, height: int, max_edge: int = MAX_EDGE, max_tokens: int = MAX_TOKENS):
    """The size Claude processes an image at (from the Claude vision-coordinates guide)."""
    def fits(w, h):
        return (math.ceil(w / 28) * 28 <= max_edge and math.ceil(h / 28) * 28 <= max_edge
                and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens)
    if fits(width, height):
        return width, height
    if height > width:
        h, w = resized_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def ask(client: anthropic.Anthropic, image_path: Path) -> tuple[list[Mark], tuple[int, int]]:
    """Send one frame at exactly the size Claude processes, so coordinates need no rescaling
    on Claude's side. Returns marks in that image's pixels and its (w, h)."""
    img = cv2.imread(str(image_path))
    h, w = img.shape[:2]
    rw, rh = resized_size(w, h)
    if (rw, rh) != (w, h):
        img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    data = base64.standard_b64encode(buf.tobytes()).decode()
    resp = client.messages.parse(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "high"},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
            {"type": "text", "text": PROMPT + f"\nThe image is {rw} x {rh} pixels."},
        ]}],
        output_format=Marks,
    )
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        return [], (rw, rh)
    return resp.parsed_output.marks, (rw, rh)


def edge_length(poses: Poses, i: int, p1, p2, conf_keep: np.ndarray | None = None,
                samples: int = 60) -> float | None:
    """3D length of the image segment p1-p2 in frame i (model-resolution pixels).
    Along the image of a 3D line, inverse depth is affine in the segment parameter, so we fit
    1/z = a + b*t robustly on the inner 10-90% of the segment (away from depth jumps at the
    corners) and evaluate it at the endpoints."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    D = poses.depth[i]
    H, W = D.shape
    t = np.linspace(0.1, 0.9, samples)
    pts = p1[None] + t[:, None] * (p2 - p1)[None]
    u = np.clip(np.round(pts[:, 0]).astype(int), 0, W - 1)
    v = np.clip(np.round(pts[:, 1]).astype(int), 0, H - 1)
    z = D[v, u]
    ok = z > 0
    if conf_keep is not None:
        ok &= conf_keep[i][v, u]
    if ok.sum() < samples // 3:
        return None
    t, inv = t[ok], 1.0 / z[ok]
    # robust line fit: iteratively drop the worst residuals
    keep = np.ones(len(t), bool)
    for _ in range(3):
        b, a = np.polyfit(t[keep], inv[keep], 1)
        r = np.abs(inv - (a + b * t))
        keep = r <= max(np.percentile(r, 80), 1e-9)
    z_end = 1.0 / np.array([a, a + b])
    if np.any(z_end <= 0):
        return None
    A, B = poses.unproject(i, np.stack([p1, p2]), z_end)
    return float(np.linalg.norm(A - B))


def pick_frames(n_frames: int, k: int) -> list[int]:
    return sorted(set(np.linspace(0, n_frames - 1, k).round().astype(int).tolist()))


def run(run_dir: Path, raw: Poses, k: int = 8, prior: float | None = None,
        workers: int = 8) -> tuple[float | None, dict]:
    """Returns (metres per model unit or None, report). `prior` (e.g. MoGe-2) only filters."""
    from .geometry import conf_masks

    frames = sorted((run_dir / "frames").glob("*.png"))
    S, H, W = raw.depth.shape
    idx = pick_frames(len(frames), k)
    client = anthropic.Anthropic()

    def one(i):
        full = run_dir / "frames_full" / f"{frames[i].stem}.jpg"
        src = full if full.exists() else frames[i]
        marks, (rw, rh) = ask(client, src)
        return i, marks, (rw, rh)

    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(one, idx))

    masks = conf_masks(raw, 0.9)
    votes = []
    for i, marks, (rw, rh) in results:
        sx, sy = W / rw, H / rh
        for m in marks:
            a = (m.x1 * sx, m.y1 * sy)
            b = (m.x2 * sx, m.y2 * sy)
            px = math.dist(a, b)
            L = edge_length(raw, i, a, b, masks) if px >= 15 else None
            vote = {"frame": i, **m.model_dump(), "pixels_model_res": round(px, 1),
                    "model_units": L, "metres_per_unit": (m.metres / L) if L else None}
            votes.append(vote)

    usable = [v for v in votes if v["metres_per_unit"]]
    if prior:
        for v in usable:
            v["vs_prior_pct"] = 100 * (v["metres_per_unit"] / prior - 1)
        usable = [v for v in usable if abs(v["vs_prior_pct"]) < 40]
    if len(usable) >= 3:  # drop votes far from the rest (MAD in log space)
        lg = np.log([v["metres_per_unit"] for v in usable])
        med = np.median(lg)
        mad = np.median(np.abs(lg - med)) + 1e-6
        usable = [v for v, x in zip(usable, lg) if abs(x - med) <= 3 * 1.4826 * mad or abs(x - med) < 0.03]
    for v in votes:
        v["used"] = v in usable
    report = {"frames_asked": idx, "votes": votes}
    if not usable:
        return None, report
    vals = np.array([v["metres_per_unit"] for v in usable])
    w = np.array([WEIGHT[v["confidence"]] for v in usable])
    order = np.argsort(vals)
    cw = np.cumsum(w[order]) / w.sum()
    s = float(vals[order][np.searchsorted(cw, 0.5)])
    report.update({"metres_per_unit": s, "n_used": len(usable),
                   "weight_used": float(w.sum())})
    return s, report


def save_report(run_dir: Path, report: dict) -> None:
    (run_dir / "scale_objects.json").write_text(json.dumps(report, indent=2, default=float))
