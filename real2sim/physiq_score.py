"""Physics-IQ Verified score for the scenarios a run has finished so far (a tranche), next to two trivial baselines.

  .venv-physiq/bin/python -m real2sim.physiq_score <out> <run name>

The official evaluator (tools/physics-IQ-benchmark/physiq/run_physics_iq.py) insists on all 198 videos. This calls
its own building blocks (mask generation, per-view metrics, IQTable) on the scenarios whose three views all have a
valid prediction, so every scenario-view gets exactly the score it gets in the full run; the Verified score is their
mean. Baselines, from each clip's own input: freeze (the last input frame held) and loop (the input played over and
over). Clips scoring below a baseline are listed: the harness may be changed for those, as well as for crashes.

Test videos and masks are read from data/physiq_verified/, which the agents' sandbox cannot see.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "physics-IQ-benchmark"))
from physiq.binary_mask_generator import generate_binary_masks  # noqa: E402
from physiq.calculate_and_write_metrics_to_csv import process_videos  # noqa: E402
from physiq.calculate_iq_score_stable import IQTable  # noqa: E402

DATA = ROOT / "data" / "physiq_verified"
W, H, FPS, FUTURE = 1280, 720, 30, 150


def done(w: Path) -> bool:
    r = w / "report.json"
    return r.exists() and json.loads(r.read_text()).get("prediction_ok", False)


def write(path: Path, frames: list[np.ndarray]):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r",
                          str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", str(path)],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    assert p.wait() == 0


def read(path: Path) -> list[np.ndarray]:
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(cv2.resize(f, (W, H)) if f.shape[:2] != (H, W) else f)


def score_arm(videos: Path, real: Path, work: Path) -> pd.DataFrame:
    """Per scenario-view Verified scores for the videos in `videos` (named <id>_<view>_<scenario>.mp4)."""
    masks = work / "masks"
    shutil.rmtree(masks, ignore_errors=True)
    generate_binary_masks(str(videos), str(masks), False)
    csv = work / "metrics.csv"
    process_videos(str(real), str(videos), str(DATA / "video-masks" / "real" / "30FPS"), str(masks), str(csv), FPS,
                   "first", n_processes=0)
    t = IQTable.from_csv(str(csv))
    s = t.compute_scores_scenario_by_view()
    return s, t.get_output_dict()["final_score_view"]


VIEWS = ("left", "center", "right")  # IQTable's per-view scores: scenario-major, views in this order


def table(sw: Path, arms: dict) -> pd.DataFrame:
    """One row per clip (scenario and view): each arm's Verified per-view score."""
    scen = pd.read_csv(sw / "run" / "metrics.csv")["scenario"].tolist()
    for k in arms:  # every arm must list the scenarios in the same order
        assert pd.read_csv(sw / k / "metrics.csv")["scenario"].tolist() == scen, k
    rows = [{"clip": f"{scen[i // 3][len('trimmed-'):-4]} ({VIEWS[i % 3]})",
             **{k: float(arms[k][0].iloc[i]["final_arithmetic"]) for k in arms}} for i in range(3 * len(scen))]
    return pd.DataFrame(rows)


def main(out: Path, name: str):
    out = out.resolve()
    clips = sorted((out / "clips").iterdir())
    by_scen = defaultdict(list)
    for c in clips:
        by_scen[c.name.split("_trimmed-", 1)[1]].append(c)
    ready = {s: cs for s, cs in by_scen.items() if len(cs) == 3 and all(done(out / "work" / name / c.name) for c in cs)}
    if not ready:
        sys.exit("no scenario has all three views finished")
    sw = out / "score" / name
    shutil.rmtree(sw, ignore_errors=True)
    real = sw / "real"
    real.mkdir(parents=True)
    for f in (DATA / "split-videos" / "testing" / "30FPS").glob("*.mp4"):
        if f.name.split("_trimmed-", 1)[1][:-4] in ready:
            os.symlink(f, real / f.name)
    arms = {}
    for arm in ("run", "freeze", "loop"):
        v = sw / arm / "videos"
        v.mkdir(parents=True)
        for cs in ready.values():
            for c in cs:
                o = v / f"{c.name}.mp4"
                if arm == "run":
                    x = read(out / "work" / name / c.name / "prediction.mp4")[:FUTURE]
                else:
                    x = read(c / "input.mp4")
                    x = [x[-1]] * FUTURE if arm == "freeze" else [x[i % len(x)] for i in range(FUTURE)]
                write(o, x)
        arms[arm] = score_arm(v, real, sw / arm)
    df = table(sw, arms)
    df["below"] = [", ".join(b for b in ("freeze", "loop") if row["run"] < row[b]) for _, row in df.iterrows()]
    df.to_csv(sw / "per_clip.csv", index=False)
    summary = {"run": name, "scenarios": len(ready), "clips": 3 * len(ready),
               **{f"verified_{k}": round(100 * v[1], 2) for k, v in arms.items()},
               "clips_below_a_baseline": int((df["below"] != "").sum())}
    (sw / "summary.json").write_text(json.dumps(summary, indent=1))
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
