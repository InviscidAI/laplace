"""Dev set for Physics-IQ-style prediction, built from Morpheus real videos (MIT licence).

Each clip is cut into an input part and a future part, the same shape as Physics-IQ's 3 s + 5 s:
input = first 3/8 of the clip (at most 3 s), future = what follows (at most 5 s). A predictor reads
input.mp4 and writes a video of the future's length; `score` compares it with future.mp4 using the
Physics-IQ metric functions (motion masks -> spatial IoU, spatiotemporal IoU, weighted spatial IoU,
plus pixel MSE). Morpheus has one take per experiment, so scores are raw, not normalised by a second
real take as in Physics-IQ.

Run with the Physics-IQ environment:
  .venv-physiq/bin/python real2sim/devset.py split
  .venv-physiq/bin/python real2sim/devset.py baselines
  .venv-physiq/bin/python real2sim/devset.py score runs/dev/pred/<method>
  .venv-physiq/bin/python real2sim/devset.py compare real.mp4 generated.mp4   (prints the metrics as JSON)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/physics-IQ-benchmark"))
from physiq.calculate_and_write_metrics_to_csv import (  # noqa: E402
    compute_weighted_spatial_iou, mse_per_frame, spatial_binary_masks, spatiotemporal_iou_per_frame,
    weighted_spatial_mask)

SRC = ROOT / "data/morpheus/real-world-cropped"
DEV = ROOT / "runs/dev"
FPS = 30
IN_FRAC, IN_MAX, OUT_MAX = 3 / 8, 3 * FPS, 5 * FPS


def read(path: Path) -> np.ndarray:
    cap, fr = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    cap.release()
    return np.stack(fr)


def write(path: Path, frames: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    for f in frames:
        out.write(f)
    out.release()


def clips() -> list[Path]:
    return sorted((DEV / "clips").iterdir())


def split() -> None:
    for v in sorted(SRC.glob("*/*/cropped_video.mp4")):
        fr = read(v)
        n_in = min(IN_MAX, round(len(fr) * IN_FRAC))
        n_out = min(OUT_MAX, len(fr) - n_in)
        d = DEV / "clips" / f"{v.parent.parent.name}__{v.parent.name}"
        write(d / "input.mp4", fr[:n_in])
        write(d / "future.mp4", fr[n_in:n_in + n_out])
        (d / "meta.json").write_text(json.dumps({"source": str(v.relative_to(ROOT)), "experiment": v.parent.parent.name,
                                                 "input_frames": n_in, "future_frames": n_out, "fps": FPS}))
    print(len(clips()), "clips in", DEV / "clips")


def baselines() -> None:
    """freeze: the last input frame held still. loop: the input played over and over."""
    for d in clips():
        x, n = read(d / "input.mp4"), json.loads((d / "meta.json").read_text())["future_frames"]
        write(DEV / "pred/freeze" / f"{d.name}.mp4", np.repeat(x[-1:], n, axis=0))
        write(DEV / "pred/loop" / f"{d.name}.mp4", np.stack([x[i % len(x)] for i in range(n)]))


def motion_mask(frames: np.ndarray, threshold: int = 10) -> np.ndarray:
    """Physics-IQ's motion mask (binary_mask_generator.generate_mask), in memory: running-average
    background on blurred grey frames, |frame - background| > threshold, then open and close."""
    k, out = np.ones((5, 5), np.uint8), []
    avg = None
    for f in frames:
        g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if avg is None:
            avg = g.astype("float")
            out.append(np.zeros_like(g))
            continue
        cv2.accumulateWeighted(g, avg, 0.3)
        _, b = cv2.threshold(cv2.absdiff(g, cv2.convertScaleAbs(avg)), threshold, 255, cv2.THRESH_BINARY)
        out.append(cv2.morphologyEx(cv2.morphologyEx(b, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k))
    return np.stack(out)


def metrics(real: np.ndarray, gen: np.ndarray) -> dict:
    """As Physics-IQ's load_view + compute_view_metrics, against one real take: frames and masks
    resized to a quarter, masks thresholded at 127."""
    h, w = real.shape[1:3]
    size = (w // 4, h // 4)
    small = lambda v: np.stack([cv2.resize(f, size) for f in v])
    mr, mg = small(motion_mask(real)) > 127, small(motion_mask(gen)) > 127
    return {"spatial_iou": spatiotemporal_iou_per_frame(spatial_binary_masks(mr)[None], spatial_binary_masks(mg)[None])[0],
            "spatiotemporal_iou": float(np.mean(spatiotemporal_iou_per_frame(mr, mg))),
            "weighted_spatial_iou": float(compute_weighted_spatial_iou(weighted_spatial_mask(mr), weighted_spatial_mask(mg))),
            "mse": float(np.mean(mse_per_frame(small(real) / 255.0, small(gen) / 255.0)))}


def score(pred_dir: Path) -> None:
    rows, by_exp = {}, defaultdict(list)
    for d in clips():
        p = pred_dir / f"{d.name}.mp4"
        if not p.exists():
            continue
        real, gen = read(d / "future.mp4"), read(p)
        if gen.shape != real.shape:
            raise ValueError(f"{p}: shape {gen.shape}, expected {real.shape}")
        rows[d.name] = m = metrics(real, gen)
        by_exp[d.name.split("__")[0]].append(m)
    keys = ["spatial_iou", "spatiotemporal_iou", "weighted_spatial_iou", "mse"]
    mean = lambda ms: {k: float(np.mean([m[k] for m in ms])) for k in keys}
    exp = {e: mean(ms) for e, ms in sorted(by_exp.items())}
    report = {"clips": len(rows), "mean_over_experiments": mean(list(exp.values())), "by_experiment": exp, "by_clip": rows}
    (pred_dir / "score.json").write_text(json.dumps(report, indent=1))
    print(f"{pred_dir.name}: {len(rows)} clips")
    print(f"{'experiment':26}" + "".join(f"{k[:12]:>14}" for k in keys))
    for e, m in list(exp.items()) + [("MEAN (experiments equal)", report["mean_over_experiments"])]:
        print(f"{e:26}" + "".join(f"{m[k]:14.4f}" for k in keys))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "baselines", "score", "compare"])
    ap.add_argument("paths", nargs="*")
    a = ap.parse_args()
    if a.cmd == "compare":
        print(json.dumps(metrics(read(Path(a.paths[0])), read(Path(a.paths[1])))))
    else:
        {"split": split, "baselines": baselines}.get(a.cmd, lambda: score(Path(a.paths[0])))()
