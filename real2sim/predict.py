"""Predict the future of a fixed-camera clip: the planner rebuilds the objects (scan, segment, cad, scan_mesh, as in
agent.py), writes its own physics simulation in a sandboxed shell, and renders it into the camera.

New tools here:
  texture(name, views)        colour a model from frames (each with the model's pose in that frame)
  render(poses, out, ...)     draw the models at given poses per frame into the camera, over a background
  check(video, first_frame)   score a video against the real input frames it covers (the benchmark's metrics)
  look(paths)                 show the planner images it made

The planner's shell runs in bubblewrap: it sees its working folder (read-write), the system and the project's
Python environment and code (read-only), and has no network. The held-out future is never in its folder.

  python -m real2sim.predict <clip dir with input.mp4 and meta.json> <working folder>
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh

from . import agent, llm, render, textures
from .agent import Scan, image, text

ROOT = Path(__file__).resolve().parents[1]
FPS = 30  # set per clip from its meta.json in run()
PLANNER_CALLS = 120  # cap on the planner's tool calls, so a clip always ends
PARALLEL = 4  # clips run at once on the first machine (no longer sets MEM_CAP)
MEM_CAP = 13_483_311_104  # memory cap per clip (its whole agy process tree), 12.6 GiB: fixed so that every clip of a
# run gets the same cap on any machine (it was 80% of the first machine's 62.8 GiB / PARALLEL)
LOOK_MAX = 6


# ---------------------------------------------------------------- sandboxed shell

def sandbox_cmd(work: Path, command: str) -> list[str]:
    ro = [p for p in ("/usr", "/etc", "/opt") if Path(p).exists()]
    args = ["systemd-run", "--user", "--scope", "-q", f"-pMemoryMax={MEM_CAP}", "-pMemorySwapMax=0",
            "bwrap", "--unshare-all", "--die-with-parent", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for p in ro:
        args += ["--ro-bind", p, p]
    for p in ("bin", "lib", "lib64", "sbin"):  # merged-/usr symlinks
        q = Path("/") / p
        if q.is_symlink():
            args += ["--symlink", os.readlink(q), str(q)]
        elif q.exists():
            args += ["--ro-bind", str(q), str(q)]
    args += ["--ro-bind", str(ROOT / ".venv"), str(ROOT / ".venv"),
             "--ro-bind", str(ROOT / "real2sim"), str(ROOT / "real2sim"),
             "--bind", str(work), str(work), "--chdir", str(work),
             "--setenv", "HOME", str(work), "--setenv", "PYTHONPATH", str(ROOT),
             "--setenv", "PATH", f"{ROOT / '.venv' / 'bin'}:/usr/bin:/bin", "--setenv", "MUJOCO_GL", "egl",
             "bash", "-c", command]
    return args


def do_shell(work: Path, command: str) -> str:
    try:
        r = subprocess.run(sandbox_cmd(work, command), capture_output=True, text=True, timeout=1800,
                           env={k: os.environ[k] for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS") if k in os.environ})
        return f"exit {r.returncode}\nstdout:\n{r.stdout[-8000:]}\nstderr:\n{r.stderr[-4000:]}"
    except subprocess.TimeoutExpired:
        return "the command timed out after 30 minutes and was stopped"


# ---------------------------------------------------------------- texture

def mask_of(work: Path, name: str) -> np.ndarray:
    z = np.load(work / "segments" / f"{name}.npz")
    return np.unpackbits(z["mask"], axis=-1)[..., :int(z["shape"][2])].astype(bool)


def mat(x) -> np.ndarray:
    return np.asarray(x, float).reshape(4, 4)


def do_texture(work: Path, name: str, views: list[dict]):
    path = work / "models" / f"{name}.ply"
    if not path.exists():
        return [text(f"No model for '{name}' (models/{name}.ply): build it first.")]
    sc, mesh, mask = Scan(work), trimesh.load(path, force="mesh", process=False), mask_of(work, name)
    vs = []
    for v in views:
        i = int(v["frame"])
        T = mat(v.get("pose", np.eye(4)))
        vs.append((sc.photo(i), sc.K(i), sc.poses.ext4(i) @ T, mask[i]))
    V, F, UV, tex, seen = textures.from_views(mesh, vs)
    cv2.imwrite(str(work / "models" / f"{name}.png"), tex)
    textures.write_obj(work / "models" / f"{name}.obj", V, F, UV, f"{name}.png")
    shots = [render_frame(sc, {name: (V, F, UV, tex)}, {name: mat(v.get("pose", np.eye(4)))}, int(v["frame"]),
                          sc.photo(int(v["frame"])))[0] for v in views[:2]]
    tt = render.turntable([trimesh.Trimesh(V, F, process=False)], [(170, 170, 170)])
    return [text(f"'{name}' textured from frames {[int(v['frame']) for v in views]}: {100 * seen:.0f}% of its surface "
                 f"was seen; the rest is filled from its surroundings. Saved to models/{name}.obj (+ {name}.png, the "
                 f"texture; same coordinates as models/{name}.ply). Below: the textured model drawn into the first "
                 f"frame(s) you gave, then its shape from three sides (grey, untextured).")] + \
        [image(s) for s in shots] + [image(tt)]


# ---------------------------------------------------------------- render

def load_models(work: Path, names) -> dict:
    out = {}
    for n in names:
        obj, ply = work / "models" / f"{n}.obj", work / "models" / f"{n}.ply"
        if obj.exists():
            V, F, UV = textures.load_obj(obj)
            out[n] = (V, F, UV, cv2.imread(str(work / "models" / f"{n}.png")))
        elif ply.exists():
            m = trimesh.load(ply, force="mesh", process=False)
            out[n] = (m.vertices, m.faces, None, None)
        else:
            raise FileNotFoundError(f"no model for '{n}' in models/")
    return out


def render_frame(sc: Scan, models: dict, poses: dict, cam: int, background: np.ndarray):
    """The models, each moved by its 4x4 pose, ray-cast into camera `cam` over `background`: textured models take
    their texture's colour, untextured ones flat grey shading. Returns the image and the object id per pixel
    (-1 = background, else the index in `models`' order)."""
    names = list(models)
    scene = o3d.t.geometry.RaycastingScene()
    for n in names:
        V, F = models[n][0], models[n][1]
        scene.add_triangles(render._tmesh(trimesh.transform_points(V, poses[n]), F))
    K, E = sc.K(cam), sc.poses.ext4(cam)
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        o3d.core.Tensor(K, o3d.core.float64), o3d.core.Tensor(E, o3d.core.float64), sc.W, sc.H)
    hit = scene.cast_rays(rays)
    gid = hit["geometry_ids"].numpy().astype(np.int32)
    gid[~np.isfinite(hit["t_hit"].numpy())] = -1
    prim, bary = hit["primitive_ids"].numpy(), hit["primitive_uvs"].numpy()
    img = background.copy()
    for j, n in enumerate(names):
        m = gid == j
        if not m.any():
            continue
        V, F, UV, tex = models[n]
        if tex is None:
            nrm = hit["primitive_normals"].numpy()
            dirs = rays.numpy()[..., 3:]
            g = render.shade(nrm, dirs, m)
            img[m] = np.repeat(g[m, None], 3, 1)
            continue
        f = F[prim[m]]
        b1, b2 = bary[m, 0], bary[m, 1]
        uv = (1 - b1 - b2)[:, None] * UV[f[:, 0]] + b1[:, None] * UV[f[:, 1]] + b2[:, None] * UV[f[:, 2]]
        S = tex.shape[0]
        img[m] = textures._bilinear(tex.astype(np.float32), uv[:, 0] * S - 0.5,
                                    S - 1 - (uv[:, 1] * S - 0.5)).clip(0, 255).astype(np.uint8)
    return img, gid


def do_render(work: Path, poses_path: str, out: str, background: str | None):
    sc = Scan(work)
    P = json.loads((work / poses_path).read_text())
    n_frames = int(P["frames"])
    objs = P["objects"]
    models = load_models(work, objs)
    fixed = json.loads((work / "scan" / "meta.json").read_text()).get("fixed_camera", False) \
        if (work / "scan" / "meta.json").exists() else False
    bg_img, bg_cap = None, None
    if background:
        b = work / background
        if b.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"):
            bg_cap = cv2.VideoCapture(str(b))
        else:
            bg_img = cv2.imread(str(b))
    outp = work / out
    outp.parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(outp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (sc.W, sc.H))
    ids, samples = [], []
    for k in range(n_frames):
        if bg_cap is not None:
            ok, bg = bg_cap.read()
            if not ok:
                raise ValueError(f"the background video has fewer than {n_frames} frames")
        else:
            bg = bg_img.copy() if bg_img is not None else np.zeros((sc.H, sc.W, 3), np.uint8)
        if bg.shape[:2] != (sc.H, sc.W):
            bg = cv2.resize(bg, (sc.W, sc.H))
        cam = k if (k < len(sc.frames) and not fixed) else 0
        img, gid = render_frame(sc, models, {n: mat(objs[n][k]) for n in objs}, cam, bg)
        wr.write(img)
        ids.append(gid.astype(np.int8))
        if k in np.linspace(0, n_frames - 1, 4).round().astype(int):
            samples.append((k, img))
    wr.release()
    np.savez_compressed(outp.with_suffix(".ids.npz"), ids=np.stack(ids), names=np.array(list(objs)))
    return [text(f"Rendered {n_frames} frames ({sc.W}x{sc.H}, {FPS} fps) to {out}; object id per pixel in "
                 f"{outp.with_suffix('.ids.npz').name} (ids: index in {list(objs)}, -1 = background). Frames "
                 f"{[k for k, _ in samples]}:")] + [image(im) for _, im in samples]


# ---------------------------------------------------------------- check and look

def read_video(path: Path) -> np.ndarray:
    cap, fr = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    cap.release()
    return np.stack(fr) if fr else np.zeros((0,))


def write_video(path: Path, frames: np.ndarray) -> None:
    h, w = frames.shape[1:3]
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    for f in frames:
        wr.write(f)
    wr.release()


def do_check(work: Path, clip: Path, video: str, first_frame: int):
    real_all = read_video(clip / "input.mp4")
    gen = read_video(work / video)
    if gen.ndim != 4:
        return [text(f"{video}: no frames could be read")]
    n = len(gen)
    if first_frame < 0 or first_frame + n > len(real_all):
        return [text(f"{video} has {n} frames; starting at input frame {first_frame} that runs past the input "
                     f"({len(real_all)} frames). check compares only with real input frames.")]
    real = real_all[first_frame:first_frame + n]
    if gen.shape != real.shape:
        return [text(f"{video} is {gen.shape[2]}x{gen.shape[1]}, the input is {real.shape[2]}x{real.shape[1]}")]
    with tempfile.TemporaryDirectory() as d:
        write_video(Path(d) / "real.mp4", real)
        write_video(Path(d) / "gen.mp4", gen)
        r = subprocess.run([str(ROOT / ".venv-physiq" / "bin" / "python"), str(ROOT / "real2sim" / "devset.py"),
                            "compare", str(Path(d) / "real.mp4"), str(Path(d) / "gen.mp4")],
                           capture_output=True, text=True, timeout=1800)
    if r.returncode:
        return [text(f"scoring failed: {r.stderr[-2000:]}")]
    m = json.loads(r.stdout.strip().splitlines()[-1])
    ks = np.linspace(0, n - 1, min(4, n)).round().astype(int)
    half = lambda im: cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2))
    rows = []
    for k in ks:
        a, b = half(real[k]), half(gen[k])
        cv2.putText(a, f"real, input frame {first_frame + k}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(b, f"yours, frame {k} of {video}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        rows.append(np.hstack([a, np.full((a.shape[0], 8, 3), 255, np.uint8), b]))
    return [text(f"{video} ({n} frames) against input frames {first_frame}-{first_frame + n - 1}:\n"
                 f"motion where (spatial IoU) {m['spatial_iou']:.3f}; motion where and when (spatiotemporal IoU, mean "
                 f"per frame) {m['spatiotemporal_iou']:.3f}; motion for how long (weighted spatial IoU) "
                 f"{m['weighted_spatial_iou']:.3f}; pixel MSE {m['mse']:.5f} (0-1 colour scale). IoUs: 1 is perfect.\n"
                 f"Below, real (left) and yours (right) at frames {ks.tolist()} of your video:")] + \
        [image(r_) for r_ in rows]


def do_look(work: Path, paths: list[str]):
    out = []
    for p in paths[:LOOK_MAX]:
        q = (work / p).resolve()
        if not str(q).startswith(str(work.resolve())) or not q.exists():
            out.append(text(f"{p}: not found in the working folder"))
            continue
        im = cv2.imread(str(q))
        if im is None:
            out.append(text(f"{p}: not an image"))
            continue
        blk, (w, h), f = llm.image_block(im)
        out += [text(f"{p} ({im.shape[1]}x{im.shape[0]} px, shown at {w}x{h}):"), blk]
    if len(paths) > LOOK_MAX:
        out.append(text(f"(only the first {LOOK_MAX} shown)"))
    return out


# ---------------------------------------------------------------- the planner

PROMPT = """Predict the future of a real video. input.mp4 in your working folder ({work}) is the first {n_in} frames
({s_in:.2f} s at {fps} fps, {W}x{H}) of a clip filmed by a camera that does not move. Write prediction.mp4 in the
working folder: the next {n_out} frames ({s_out:.2f} s), {fps} fps, {W}x{H}, as that camera would film them.

The way to do it: rebuild the objects that matter as metric 3D models, simulate what happens next with physics
and render the simulation into the camera over the real background. Blender (run `blender -b --python
script.py`, CPU only) is installed for both: rigid bodies, liquids, smoke and fire, cloth and soft bodies, force
fields, and path-traced rendering with refraction, reflections, shadows and volumes. You write the simulation,
choosing objects, materials, starting state and physical constants. Models from `cad` and `texture` are meshes;
take mass, centre of mass and inertia from the build123d solid rather than letting Blender estimate them.
Measure rather than guess: depth, sizes, positions and how things move during the input are all available
to you (scan, segment, cad, and your own scripts on their files). Before predicting the future, simulate the input period itself and compare it with the
real frames using `check`; fix what disagrees (shapes, starting state, physical constants, rendering), then run
the simulation on from the end of the input and render the future.

How the prediction will be scored: motion masks (pixels whose blurred grey level differs by more than 10/255 from a
running average of the previous frames) are compared with the real future's: where things move, where and when
(frame by frame), and for how long; plus the pixel-wise mean squared error. So the timing and path of the motion
matter, and so does how moving things look (their colours, and what they cover and uncover).

Coordinates and poses: models from cad and scan_mesh are saved as models/<name>.ply in scene coordinates, where the
object is in the frames they were fitted to. A pose is a 4x4 matrix (row-major, scene coordinates) that moves a
model from there to where it is in some frame; the identity leaves it in place. To track an object through the
input, you can run the fit yourself on chosen frames:
  python -m real2sim.paramfit {work} <name> <program.py> <out.json> '[frame, ...]'
with a program in the cad format (`params` and `build(p)`; cad's programs are in builds/<name>/*/fitNN.py) in which
the shape is fixed and only the pose is free. out.json has the fitted params and the outline overlap (mean_iou).

Your shell is sandboxed: only the working folder, no network. You have at most {calls} tool calls in all.
When prediction.mp4 is written, check its frame count and size, and stop."""

TOOLS = [copy.deepcopy(t) for t in agent.PLANNER_TOOLS if t["name"] in ("shell", "segment", "scan_mesh")]
for t in TOOLS:
    if t["name"] == "shell":
        t["description"] = ("Run a shell command in the working folder (bash, sandboxed: only the working folder, "
                            "no network). ffmpeg, blender, and a Python with numpy, scipy, opencv, open3d, trimesh, "
                            "mujoco, build123d and this project's code (package real2sim) are available. Returns the exit "
                            "code and the end of stdout and stderr.")
    if t["name"] == "segment":
        t["description"] = ("Segment one object from a box around it in one scanned frame (pixels of the frame "
                            "image, scan/frames_full/NNN.jpg). SAM 2 tracks it through all frames (masks saved in "
                            "segments/<name>.npz: mask packed with np.packbits along the last axis, shape (S, H, W)); "
                            "its part of the scene mesh (in the scan's mesh frame) is cut out.")
TOOLS += [
    {"name": "scan", "description": "Reconstruct the scene seen by the fixed camera from a folder of frames (images, "
     "in file-name order, relative to the working folder): metric depth per frame and the camera (MoGe-2), and a "
     "scene mesh from one frame's depth, levelled so that z is up. Frames are then numbered 0.. in that order.",
     "input_schema": {"type": "object", "properties": {
         "frames_dir": {"type": "string"},
         "up": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
                "description": "which way is up, seen from the camera (x right, y down, z forward); default "
                               "[0, -1, 0], an upright camera. Looking straight down: [0, 0, -1]."},
         "mesh_frame": {"type": "integer", "description": "the frame whose depth makes the scene mesh; default the "
                                                          "last. Objects are cut and fitted where they are in it."}},
         "required": ["frames_dir"]}},
    {"name": "cad", "description": "Build a segmented object as a parametric CAD program: a writer subagent chooses "
     "the structure and the harness fits its dimensions, positions and angles to the object's outline; reviewed "
     "before it is kept. For an object that moves, give the frames to fit it in (where it is in those frames, "
     "e.g. the scan's mesh frame). Saved to models/<name>.ply.",
     "input_schema": {"type": "object", "properties": {
         "name": {"type": "string", "description": "the name it was segmented under"},
         "instructions": {"type": "string", "description": "what the object is and anything the writer should know"},
         "frames": {"type": "array", "items": {"type": "integer"},
                    "description": "fit and show only these frames (default: every frame with a mask)"}},
         "required": ["name", "instructions"]}},
    {"name": "texture", "description": "Colour a model from frames of the video. For each frame give the model's "
     "pose in it (4x4, as in render; omit for the identity, where it was fitted). Each surface point takes its colour "
     "from the frames that see it (inside the object's mask, not hidden by the model itself), weighted by the detail "
     "they show; unseen surface is filled from its surroundings. Saves models/<name>.obj and .png, which render "
     "then uses.",
     "input_schema": {"type": "object", "properties": {
         "name": {"type": "string"},
         "views": {"type": "array", "items": {"type": "object", "properties": {
             "frame": {"type": "integer"},
             "pose": {"type": "array", "items": {"type": "number"}, "minItems": 16, "maxItems": 16}},
             "required": ["frame"]}}},
         "required": ["name", "views"]}},
    {"name": "render", "description": "Draw models into the camera, frame by frame, over a background, and write a "
     "video. `poses` is a JSON file: {\"frames\": N, \"objects\": {\"<name>\": [pose of frame 0, ..., pose of frame "
     "N-1], ...}}, each pose 16 numbers (a 4x4, row-major) moving models/<name> from where it was fitted. Textured "
     "models (texture) take their colours, others are drawn in grey. No lighting or shadows are added. `background`: "
     "an image or a video (at least N frames) in the working folder; default black. Also writes the object id of "
     "every pixel (<out>.ids.npz) for compositing your own way.",
     "input_schema": {"type": "object", "properties": {
         "poses": {"type": "string"}, "out": {"type": "string", "description": "the video to write, e.g. sim/a.mp4"},
         "background": {"type": "string"}}, "required": ["poses", "out"]}},
    {"name": "check", "description": "Score a video against the real input frames it covers, with the same metrics as "
     "the final scoring: frame 0 of the video is compared with input frame `first_frame`, and so on. Returns the "
     "metrics and real and yours side by side at a few frames. Only the input can be checked.",
     "input_schema": {"type": "object", "properties": {
         "video": {"type": "string"}, "first_frame": {"type": "integer"}}, "required": ["video", "first_frame"]}},
    {"name": "look", "description": f"Look at images in the working folder (up to {LOOK_MAX} per call): frames, your "
     "renders, plots, textures.",
     "input_schema": {"type": "object", "properties": {"paths": {"type": "array", "items": {"type": "string"}}},
                      "required": ["paths"]}},
]


def run(clip: Path, work: Path, model: str | None = None) -> dict:
    global FPS
    meta = json.loads((clip / "meta.json").read_text())
    FPS = meta.get("fps", 30)
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy(clip / "input.mp4", work / "input.mp4")
    cap = cv2.VideoCapture(str(clip / "input.mp4"))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    n_in, n_out = meta["input_frames"], meta["future_frames"]
    logf = work / "log.jsonl"
    t0, u0 = time.time(), dict(llm.usage)
    calls = {"n": 0}

    def log(rec):
        with agent._log_lock, logf.open("a") as f:
            f.write(json.dumps({"t": round(time.time() - t0, 1), **rec}, default=str) + "\n")
        if "tool" in rec:
            arg = {k: (v[:80] + "...") if isinstance(v, str) and len(v) > 80 else v for k, v in rec["input"].items()}
            print(f"[{time.time() - t0:6.0f}s ${llm.usage['usd'] - u0['usd']:.2f}] {rec['model']}: {rec['tool']} {arg}",
                  flush=True)

    llm.call_log = log

    def handle(name, inp):
        calls["n"] += 1
        try:
            out = dispatch(name, inp)
        except Exception as e:  # noqa: BLE001  (a failed tool is reported to the planner, not hidden)
            out = [text(f"{name} failed: {type(e).__name__}: {e}")]
        if calls["n"] >= PLANNER_CALLS:
            return out + [text("That was your last tool call.")], True
        return out, False

    def dispatch(name, inp):
        if name == "shell":
            return [text(do_shell(work, inp["command"]))]
        if name == "scan":
            return [text(agent.do_scan_fixed(work, inp["frames_dir"], inp.get("up"), inp.get("mesh_frame")))]
        if name == "segment":
            return agent.do_segment(work, inp["name"], int(inp["frame"]), inp["box"])
        if name == "cad":
            return agent.do_build(work, inp["name"], inp["instructions"], log, inp.get("frames"))
        if name == "scan_mesh":
            return agent.do_scan_mesh(work, inp["name"])
        if name == "texture":
            return do_texture(work, inp["name"], inp["views"])
        if name == "render":
            return do_render(work, inp["poses"], inp["out"], inp.get("background"))
        if name == "check":
            return do_check(work, clip, inp["video"], int(inp["first_frame"]))
        if name == "look":
            return do_look(work, inp["paths"])
        return [text(f"unknown tool {name}")]

    prompt = with_description(PROMPT.format(work=work, n_in=n_in, n_out=n_out, s_in=n_in / FPS, s_out=n_out / FPS,
                                            fps=FPS, W=W, H=H, calls=PLANNER_CALLS), meta)
    agent.loop(model or agent.PLANNER, "", [text(prompt)], TOOLS, handle, log=log, who="planner")
    llm.call_log = None
    pred = work / "prediction.mp4"
    got = read_video(pred) if pred.exists() else np.zeros((0,))
    ok = got.ndim == 4 and got.shape == (n_out, H, W, 3)
    rep = {"clip": clip.name, "wall_s": time.time() - t0, "usd": llm.usage["usd"] - u0["usd"], "tool_calls": calls["n"],
           "prediction_ok": bool(ok), "prediction_shape": list(got.shape)}
    (work / "report.json").write_text(json.dumps(rep, indent=1))
    return rep


def with_description(prompt: str, meta: dict) -> str:
    """The clip's text description, when it has one (Physics-IQ gives one per clip), after the first paragraph."""
    if not meta.get("description"):
        return prompt
    head, rest = prompt.split("\n\n", 1)
    return f"{head}\n\nWhat happens in the clip, as described by whoever filmed it: {meta['description']}\n\n{rest}"


# ---------------------------------------------------------------- the planner on the Antigravity CLI

AGY = Path.home() / ".local" / "bin" / "agy"
AGY_MODEL = "gemini-4-neon-high"  # the API planner's model and thinking level
AGY_HOURS = 3  # the time the planner is told it has; not enforced (agy's limit is 30 days: its 0 ends the run when the
# planner goes idle, abandoning background subagents), the run is watched for deadlocks
AGY_API = os.environ.get("R2S_AGY_API") == "1"  # bill the Gemini API (GEMINI_API_KEY from .env) instead of the agy quota
# on the API agy connects as to an enterprise model gateway pointed at the Gemini API, the one route whose "flash" tier
# (cad-writer) can be set: agy's own API-key mode fixes it to gemini-3.8-flash. Same models as on the quota.
AGY_GATEWAY = {"AGY_LLM_GATEWAY_URL": "https://generativelanguage.googleapis.com",
               "AGY_LLM_GATEWAY_TIER_FLASH": "gemini-4-hydrogen-high"}
AGY_GATEWAY_MODEL = ["--model", "gemini-4-neon", "--effort", "high"]  # the gateway takes no effort suffix
AGY_CAD = """`cad` is a subagent here: to build a segmented object as a parametric CAD program, invoke the subagent
cad-reviewer with the object's name (as segmented), what the object is and anything the writer should know, and
optionally the frames to fit it in (for an object that moves: where it is in those frames, e.g. the scan's mesh
frame). A writer subagent chooses the structure and the harness fits its dimensions, positions and angles to the
object's outline; the reviewer checks it before it is kept. Saved to models/<name>.ply."""
AGY_TOOLS = """Your tools scan, segment, scan_mesh, texture, render and check are on the MCP server real2sim. Your shell is
sandboxed: only the working folder (plus the project's Python environment and code, read-only), no network. In
it, python is the project's Python (numpy, scipy, opencv, open3d, trimesh, mujoco, build123d and this project's
code, package real2sim), and blender and ffmpeg are installed. You have {hours} hours in all."""


def agy_quota() -> float | None:
    """The Gemini group's weekly quota left (0-1), or None."""
    try:
        r = subprocess.run([str(AGY), "usage", "--json"], capture_output=True, text=True, timeout=60)
        for g in json.loads(r.stdout)["command"]["data"]["groups"]:
            if g["name"].startswith("Gemini"):
                return next(b["remaining_fraction"] for b in g["buckets"] if b["window"] == "weekly")
    except Exception:  # noqa: BLE001  (quota is informational)
        return None



def agy_credits() -> int | None:
    """The account's AI credits left (spent past the plan's quota), or None."""
    try:
        r = subprocess.run([str(AGY), "-p", "/credits", "--output-format", "json"], capture_output=True, text=True,
                           timeout=60, cwd=tempfile.gettempdir())
        return int(json.loads(r.stdout)["command"]["data"]["remaining_credits"])
    except Exception:  # noqa: BLE001  (informational)
        return None


COMMAND_LIMIT_S = 1800  # the API path's per-command timeout (sandbox_cmd)


def command_watchdog(root: int, stop: threading.Event, work: Path):
    """agy has no per-command time limit, so a hung command (an unstable simulation, say) can leave the agent
    waiting until the whole clip times out. As in the API path, a shell command (agy's `bash -c`, whose parent agy process is named exe) older than
    COMMAND_LIMIT_S is killed with everything it started; the agent sees it fail and carries on."""
    while not stop.wait(30):
        try:
            ps = subprocess.run(["ps", "-eo", "pid=,ppid=,etimes=,comm="], capture_output=True, text=True).stdout
        except Exception:  # noqa: BLE001
            continue
        rows = [l.split(None, 3) for l in ps.splitlines() if len(l.split(None, 3)) == 4]
        info = {int(p): (int(pp), int(t), c) for p, pp, t, c in rows}
        kids: dict[int, list[int]] = {}
        for p, (pp, _, _) in info.items():
            kids.setdefault(pp, []).append(p)
        tree, todo = [], [root]
        while todo:
            p = todo.pop(); tree.append(p); todo += kids.get(p, [])
        for p in tree:
            pp, age, comm = info.get(p, (0, 0, ""))
            if comm in ("bash", "sh") and info.get(pp, (0, 0, ""))[2] in ("agy", "exe") and age > COMMAND_LIMIT_S:
                sub, todo = [], [p]
                while todo:
                    q = todo.pop(); sub.append(q); todo += kids.get(q, [])
                for q in reversed(sub):
                    try:
                        os.kill(q, 9)
                    except OSError:
                        pass
                with open(work / "command_timeouts.jsonl", "a") as f:
                    f.write(json.dumps({"t": time.time(), "pid": p, "age_s": age, "killed": len(sub)}) + "\n")


def run_agy(clip: Path, work: Path) -> dict:
    """The same task on the Antigravity CLI: the planner and cad's writer and reviewer are agy agents
    (agy_agents/), the harness's computation is MCP tools (mcp_server.py), and agy's terminal sandbox (no network,
    only the working folder and the project's environment and code, read-only) runs the shell."""
    global FPS
    meta = json.loads((clip / "meta.json").read_text())
    FPS = meta.get("fps", 30)
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy(clip / "input.mp4", work / "input.mp4")
    cap = cv2.VideoCapture(str(clip / "input.mp4"))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    n_in, n_out = meta["input_frames"], meta["future_frames"]
    agents = work / ".agents" / "agents"
    agents.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "real2sim" / "agy_agents").glob("*.md"):
        (agents / f.name).write_text(f.read_text().replace("@PY@", str(ROOT / ".venv" / "bin" / "python"))
                                     .replace("@WORK@", str(work)).replace("@CLIP@", str(clip.resolve()))
                                     .replace("@ROOT@", str(ROOT)))
    prompt = PROMPT.format(work=work, n_in=n_in, n_out=n_out, s_in=n_in / FPS, s_out=n_out / FPS, fps=FPS, W=W, H=H,
                           calls=PLANNER_CALLS)
    head = prompt.rsplit("\n\nYour shell is sandboxed", 1)[0]  # the API version's last paragraph: tools and limits
    prompt = (with_description(head, meta) + "\n\n" + AGY_CAD + "\n\n" + AGY_TOOLS.format(hours=AGY_HOURS)
              + "\nWhen prediction.mp4 is written, check its frame count and size, and stop.")
    settings = {"enableTerminalSandbox": True, "toolPermission": "proceed-in-sandbox",
                "useG1Credits": True,  # past the plan's quota, spend the account's AI credits (overage)
                "permissions": {"allow": [f"read_file({ROOT / '.venv'})", f"read_file({ROOT / 'real2sim'})",
                                          "mcp(real2sim/*)", "mcp(real2sim-reviewer/*)", "mcp(real2sim-writer/*)"],
                                "deny": ["read_url(*)", "execute_url(*)"]}}
    if AGY_API:
        from . import gem
        gem.load_key()
        settings["permissions"]["allow"].append(f"write_file({work})")  # agy's API-key mode mounted the workspace
        # read-only unless allowed; kept until a gateway run shows it is not needed
    env = {**os.environ, "PATH": f"{ROOT / '.venv' / 'bin'}:{os.environ.get('PATH', '/usr/bin:/bin')}",
           "PYTHONPATH": str(ROOT)}
    if AGY_API:
        env.update(AGY_GATEWAY, AGY_LLM_GATEWAY_HEADERS=f"x-goog-api-key: {os.environ['GEMINI_API_KEY']}")
    cmd = ["systemd-run", "--user", "--scope", "-q", f"-pMemoryMax={MEM_CAP}", "-pMemorySwapMax=0", "-pOOMPolicy=continue",
           str(AGY), "-p", prompt, "--agent", "planner", "--mode", "accept-edits", "--sandbox",
           *(AGY_GATEWAY_MODEL if AGY_API else ["--model", AGY_MODEL]), "--settings", json.dumps(settings), "--output-format", "stream-json", "--print-timeout", "720h"]
    stream = work.parent / f"{work.name}.agy.jsonl"
    q0, c0, t0 = (None, None, time.time()) if AGY_API else (agy_quota(), agy_credits(), time.time())
    with stream.open("w") as out, open(work.parent / f"{work.name}.agy.stderr", "w") as err:
        proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=out, stderr=err, text=True)
        stop = threading.Event()
        dog = threading.Thread(target=command_watchdog, args=(proc.pid, stop, work), daemon=True)
        dog.start()
        proc.wait()
        stop.set()
    r = subprocess.CompletedProcess(cmd, proc.returncode, "", (work.parent / f"{work.name}.agy.stderr").read_text())
    res, steps = {}, {}
    for line in stream.read_text().splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("event") == "result":
            res = e.get("result", {})
        su = e.get("step_update") or {}
        if su.get("state") == "DONE":
            steps[su.get("step_type")] = steps.get(su.get("step_type"), 0) + 1
    pred = work / "prediction.mp4"
    got = read_video(pred) if pred.exists() else np.zeros((0,))
    ok = got.ndim == 4 and got.shape == (n_out, H, W, 3)
    billing = ({"billing": "gemini api (gateway)", "models": {"planner": "gemini-4-neon high",
                                                              "flash": AGY_GATEWAY["AGY_LLM_GATEWAY_TIER_FLASH"]}}
               if AGY_API else {"billing": "agy quota", "quota_weekly_before": q0, "quota_weekly_after": agy_quota(),
                                "credits_before": c0, "credits_after": agy_credits()})
    rep = {"clip": clip.name, "planner": f"agy {AGY_MODEL}", **billing, "wall_s": time.time() - t0, "exit": r.returncode,
           "status": res.get("status"), "usage": res.get("usage"), "steps": steps, "stderr_tail": r.stderr[-2000:],
           "prediction_ok": bool(ok), "prediction_shape": list(got.shape)}
    (work / "report.json").write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    a = sys.argv[1:]
    use_agy = "--agy" in a
    a = [x for x in a if x != "--agy"]
    clip, work = Path(a[0]), Path(a[1])
    print(json.dumps(run_agy(clip, work) if use_agy else run(clip, work), indent=1))
