"""Physics-IQ Verified (v2v) adapter: their conditioning videos in, their 5 s submission videos out.

  python -m real2sim.physiq prepare <split-videos/conditioning/30FPS dir> <descriptions csv> <out>
      One clip folder per scenario view in <out>/clips/: input.mp4 (all conditioning frames, downscaled to
      1280x720, 30 fps) and meta.json, with the scenario's take-1 description from the csv (we use the
      benchmark's bpp base file, descriptions/best_practice/descriptions_base.csv, unchanged). Nothing else from
      the benchmark is copied, so the agents (which only see their working folder) cannot reach the testing
      videos or masks. Existing input.mp4 files are kept.
  python -m real2sim.physiq run <out> <run name> [-j 8] [--agy] [--ids 1-25]
      Runs real2sim.predict on every clip that has no finished prediction in <out>/work/<run name>/; with --agy,
      on the Antigravity CLI (predict.run_agy); with --ids, only that tranche of clip ids. A failed attempt is
      renamed <clip>.failedN (kept for the report) and the clip starts again from nothing.
  python -m real2sim.physiq collect <out> <run name> <dest folder>
      Copies each prediction to <dest>/<id>_perspective-<view>_trimmed-<scenario>.mp4: exactly 150 frames,
      30 fps, 5.000 s, and writes <dest>/../descriptions.csv (scenario, description, generated_video_name) as the
      submission needs. Stops and lists the clips without a valid prediction; nothing is filled in for them.
"""
import csv, json, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

FPS, W, H, FUTURE = 30, 1280, 720, 150
ROOT = Path(__file__).resolve().parent.parent
NAME = re.compile(r"^(\d{4})_.*perspective-([a-z]+)_.*?trimmed-(.+)\.mp4$")


def frames(p: Path) -> int:
    cap = cv2.VideoCapture(str(p)); n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def descriptions(path: Path) -> dict[str, tuple[str, str]]:
    """Take-1 description per clip id ("0001"): (scenario, description)."""
    out = {}
    for r in csv.DictReader(open(path)):
        if "take-1" in r["scenario"]:
            out[r["scenario"][:4]] = (r["scenario"], r["description"])
    return out


def prepare(src: Path, desc_csv: Path, out: Path):
    vids = sorted(src.glob("*.mp4"))
    assert vids, f"no .mp4 in {src}"
    desc = descriptions(desc_csv)
    for v in vids:
        m = NAME.match(v.name)
        assert m, f"unexpected file name {v.name}"
        assert m[1] in desc, f"no take-1 description for {m[1]}"
        d = out / "clips" / f"{m[1]}_perspective-{m[2]}_trimmed-{m[3]}"
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "input.mp4").exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(v), "-vf", f"scale={W}:{H}:flags=area", "-r",
                            str(FPS), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", str(d / "input.mp4")],
                           check=True)
        n = frames(d / "input.mp4")
        (d / "meta.json").write_text(json.dumps({"source": f"Physics-IQ Verified conditioning video {v.name}",
                                                 "scenario": desc[m[1]][0], "description": desc[m[1]][1],
                                                 "fps": FPS, "input_frames": n, "future_frames": FUTURE}))
        print(d.name, n, "frames")


def done(work: Path) -> bool:
    r = work / "report.json"
    return r.exists() and json.loads(r.read_text()).get("prediction_ok", False)


def prune(w: Path) -> int:
    """Disk: a finished clip leaves ~330 MB, mostly the agent's rendered frames. Delete those (every .png, and .jpg
    outside builds/ and frames/) and large arrays (.npz/.npy over 20 MB, e.g. the scan's depth maps, which `scan`
    can recompute). Kept: the prediction, report, logs, scripts, models, builds and sheets. Returns bytes freed."""
    freed = 0
    for f in w.rglob("*"):
        if not f.is_file() or f.is_symlink():
            continue
        top = f.relative_to(w).parts[0]
        big_array = f.suffix in (".npz", ".npy") and f.stat().st_size > 20e6
        if f.suffix == ".png" or (f.suffix == ".jpg" and top not in ("builds", "frames")) or big_array:
            freed += f.stat().st_size
            f.unlink()
    return freed


def run(out: Path, name: str, jobs: int = 8, agy: bool = False, ids: tuple[int, int] | None = None):
    out = out.resolve()  # predict runs from the project folder
    clips = sorted((out / "clips").iterdir())
    if ids:  # a tranche: clips whose 4-digit id is in [first, last], in benchmark order
        clips = [c for c in clips if ids[0] <= int(c.name[:4]) <= ids[1]]
    todo = [c for c in clips if not done(out / "work" / name / c.name)]
    for c in todo:  # a failed attempt is kept, renamed, for the report; the clip starts again from nothing
        w = out / "work" / name / c.name
        if w.exists():
            k = 1 + sum(1 for x in w.parent.glob(f"{c.name}.failed*") if x.is_dir())
            for f, tail in [(w, ""), (w.parent / f"{c.name}.log", ".log"), (w.parent / f"{c.name}.agy.jsonl", ".agy.jsonl")]:
                if f.exists():
                    f.rename(w.parent / f"{c.name}.failed{k}{tail}")
    print(f"{len(todo)} clips to run, {jobs} at a time", flush=True)

    def one(c: Path):
        w = out / "work" / name / c.name; w.mkdir(parents=True, exist_ok=True)
        with open(w.with_suffix(".log"), "a") as log:
            r = subprocess.run([sys.executable, "-m", "real2sim.predict", str(c), str(w)] + (["--agy"] if agy else []),
                               cwd=ROOT, stdout=log, stderr=log)
        freed = prune(w)
        print(f"{c.name} exit={r.returncode} ok={done(w)} pruned={freed / 1e6:.0f}MB", flush=True)

    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(one, todo))


def collect(out: Path, name: str, dest: Path):
    clips = sorted((out / "clips").iterdir())
    bad = [c.name for c in clips if not done(out / "work" / name / c.name)]
    if bad:
        sys.exit(f"{len(bad)} clips have no valid prediction, nothing collected:\n" + "\n".join(bad))
    dest.mkdir(parents=True, exist_ok=True)
    for c in clips:
        o = dest / f"{c.name}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out / "work" / name / c.name / "prediction.mp4"),
                        "-vf", f"scale={W}:{H}", "-r", str(FPS), "-frames:v", str(FUTURE), "-an", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "14", str(o)], check=True)
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(o)],
                                   capture_output=True, text=True, check=True).stdout)
        n = frames(o)
        assert n == FUTURE and abs(dur - FUTURE / FPS) <= 0.001, f"{o.name}: {n} frames, {dur:.4f} s"
    with open(dest.parent / "descriptions.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["scenario", "description", "generated_video_name"])
        for c in clips:
            meta = json.loads((c / "meta.json").read_text())
            wr.writerow([meta["scenario"], meta["description"], f"{c.name}.mp4"])
    print(f"{len(clips)} videos in {dest}; descriptions in {dest.parent / 'descriptions.csv'}")


if __name__ == "__main__":
    cmd, a = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if cmd == "prepare":
        prepare(Path(a[0]), Path(a[1]), Path(a[2]))
    elif cmd == "run":
        agy = "--agy" in a
        a = [x for x in a if x != "--agy"]
        ids = None
        if "--ids" in a:  # e.g. --ids 1-25
            i = a.index("--ids"); ids = tuple(int(x) for x in a[i + 1].split("-")); a = a[:i] + a[i + 2:]
        run(Path(a[0]), a[1], int(a[3]) if len(a) > 3 and a[2] == "-j" else 8, agy, ids)
    elif cmd == "collect":
        collect(Path(a[0]), a[1], Path(a[2]))
    else:
        sys.exit(__doc__)
