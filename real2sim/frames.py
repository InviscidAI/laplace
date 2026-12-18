"""Stage 1a: pick sharp, evenly spread frames from a phone video (or a folder of photos).

Frames are resized so both sides are multiples of 14 (the VGGT patch size) without
cropping, so pixel coordinates in the saved frames match the model's depth maps exactly.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

PATCH = 14
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".webp"}


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian: higher is sharper."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def model_size(w: int, h: int, width: int = 518) -> tuple[int, int]:
    """Target size with width `width` (for landscape) or height `width` (for portrait),
    both sides rounded to a multiple of PATCH."""
    if w >= h:
        nw = width
        nh = round(h * width / w / PATCH) * PATCH
    else:
        nh = width
        nw = round(w * width / h / PATCH) * PATCH
    return nw, nh


def _extract(video: Path, fps: float, workdir: Path) -> list[Path]:
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(video), "-vf", f"fps={fps}",
         "-q:v", "2", str(workdir / "f_%05d.jpg")],
        check=True,
    )
    return sorted(workdir.glob("f_*.jpg"))


def select_frames(candidates: list[Path], n: int) -> list[Path]:
    """Split candidates into n equal time bins and keep the sharpest frame of each."""
    if len(candidates) <= n:
        return list(candidates)
    scores = []
    for p in candidates:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        scale = 640 / max(g.shape)
        if scale < 1:
            g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        scores.append(sharpness(g))
    bins = np.array_split(np.arange(len(candidates)), n)
    return [candidates[b[int(np.argmax([scores[i] for i in b]))]] for b in bins if len(b)]


def run(source: Path, out_dir: Path, n: int = 40, fps: float = 4.0, width: int = 518) -> list[Path]:
    """Write out_dir/frames/000.png ... (model resolution) and frames_full/ (original)."""
    frames_dir = out_dir / "frames"
    full_dir = out_dir / "frames_full"
    frames_dir.mkdir(parents=True, exist_ok=True)
    full_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        if source.is_dir():
            candidates = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        else:
            candidates = _extract(source, fps, Path(tmp))
        if not candidates:
            raise SystemExit(f"no frames found in {source}")
        picked = select_frames(candidates, n)
        index = {c: k for k, c in enumerate(candidates)}
        times = None if source.is_dir() else [index[p] / fps for p in picked]
        (out_dir / "frames.json").write_text(json.dumps(
            {"source": str(source), "fps": fps, "times_s": times,
             "names": [p.name for p in picked]}, indent=1))
        out = []
        for i, p in enumerate(picked):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            nw, nh = model_size(w, h, width)
            small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            dst = frames_dir / f"{i:03d}.png"
            cv2.imwrite(str(dst), small)
            cv2.imwrite(str(full_dir / f"{i:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            out.append(dst)
    return out
