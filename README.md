# Laplace

**Laplace predicts what happens next in a video by simulating it, not by generating it.**

Give it a few seconds of video from a fixed camera. An LLM agent rebuilds the scene as metric 3D models, writes a
physics simulation of what happens next, and renders that simulation back into the original camera view.

| Physics-IQ Verified (v2v) | Score |
|---|---|
| **Laplace** (mean ± std of 4 runs, all 198 clips, no selection) | **69.30 ± 0.50** |
| Loop the input video | 36.71 |
| Freeze the last input frame | 30.48 |

The full write-up, with per-scenario analysis and test-data isolation, is in
[results/physics-iq-verified/REPORT.md](results/physics-iq-verified/REPORT.md).

---

## How it works

```
 input.mp4 (3 s)  +  text description
         │
         ▼
 ┌─────────────────────────── one planner agent per clip ───────────────────────────┐
 │                                                                                  │
 │  1. Rebuild    scan → segment → cad / scan_mesh → texture                        │
 │                (metric depth, object masks, 3D models, colours)                  │
 │                                                                                  │
 │  2. Simulate   writes its own simulation (Blender rigid bodies, fluids, cloth,   │
 │                soft bodies, or custom Python), with mass and inertia from the    │
 │                CAD solids                                                        │
 │                                                                                  │
 │  3. Calibrate  re-simulates the 3 s it was given and compares with `check`;      │
 │                tunes friction, restitution, damping, starting state              │
 │                                                                                  │
 │  4. Predict    runs the simulation forward and path-traces the next 5 s          │
 │                over a clean background plate                                     │
 │                                                                                  │
 └──────────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
 prediction.mp4 (150 frames)
```

The planner is **Gemini 4 Neon** running headless in the **Antigravity CLI** (`agy`). It works in a sandboxed
folder that holds only the input video and its description. Its tools are MCP servers backed by this package:

| Tool | What it does | Code |
|---|---|---|
| `scan` | Metric depth and camera for each frame (MoGe-2), plus a levelled scene mesh (z up) | `agent.do_scan_fixed`, `modal_app.moge_depth` |
| `segment` | Tracks one object through every frame from a single box (SAM 2) and cuts it out of the scene mesh | `agent.do_segment`, `modal_app.sam2_masks` |
| `cad` | Builds an object as a parametric build123d program (see below) | `mcp_server.py`, `paramfit.py`, `review.py` |
| `scan_mesh` | Uses the scanned mesh directly for objects that don't need CAD | `agent.do_scan_mesh` |
| `texture` | Colours a model from the frames that see it | `predict.do_texture`, `textures.py` |
| `render` | Draws models at given poses into the camera, over a background | `predict.do_render` |
| `check` | Scores a video against the real **input** frames with the benchmark's metrics | `predict.do_check`, `devset.py` |
| shell | Sandboxed bash: Python (numpy, scipy, OpenCV, Open3D, trimesh, MuJoCo, build123d), Blender 5.3, ffmpeg | agy's sandbox |

### How `cad` builds a model

`cad` is a small team of subagents, defined in [`real2sim/agy_agents/`](real2sim/agy_agents/):

1. **Writer** (`cad-writer`, Gemini 4 Hydrogen) decides the object's *structure*: a build123d program whose
   dimensions, positions and angles are named parameters.
2. **Fitter** (`paramfit.py`, no LLM) chooses the *numbers*: Nelder-Mead adjusts the parameters until the model's
   outline matches the object's SAM masks across frames (silhouette IoU).
3. **Reviewer** (`cad-reviewer`, Gemini 4 Neon) looks at the result and either keeps it or lists the problems.
   On a rebuild, a stronger writer (`cad-writer-strong`) tries again, and the reviewer keeps the better of
   the two models.

---

## Repository layout

```
real2sim/
  predict.py        One clip, end to end: prompt, sandbox, agy launch, watchdog, report   ← start here
  mcp_server.py     The tools as MCP servers (roles: planner, writer, reviewer)
  agy_agents/       Planner and CAD subagent definitions for agy
  agent.py          Shared tool code: scan, segment, CAD build loop, scan_mesh
  paramfit.py       Fits a CAD program's parameters to an object's outlines
  textures.py       Bakes photo textures onto models
  render.py         Ray-casting and drawing helpers
  modal_app.py      GPU functions on Modal: MoGe-2, SAM 2 (and VGGT for the earlier pipeline)
  physiq.py         Physics-IQ driver: prepare / run / collect
  physiq_score.py   Scores a run with the benchmark's own code
  devset.py         The benchmark's metrics on any pair of videos (used by `check`)
  gem.py, llm.py    Gemini and Anthropic clients, with cost tracking
  review.py         Reviewer prompts and verdict schemas
  …                 cli.py, build.py, physics.py, …: the earlier pipeline (see below)
results/            Benchmark report, per-clip scores, summary
scripts/            One-off evaluation and calibration scripts
tests/              Unit tests
```

---

## Setup

**You need:** Linux, with [bubblewrap](https://github.com/containers/bubblewrap) (the agent's shell sandbox) and
systemd user scopes (the memory cap for each clip). macOS and Windows are not supported.

```bash
# 1. Python environment
python3 -m venv .venv && .venv/bin/pip install -e . build123d

# 2. Blender 5.3, reachable as .venv/bin/blender

# 3. GPU functions (MoGe-2, SAM 2) on Modal
.venv/bin/modal token new
.venv/bin/modal deploy real2sim/modal_app.py

# 4. API key for the CAD subagents and API billing
echo "GEMINI_API_KEY=..." > .env
```

Then install the **Antigravity CLI** at `~/.local/bin/agy`, and either sign in or set it up to use an API key.

---

## Usage

### Predict one clip

A clip folder holds `input.mp4` and a `meta.json`:

```json
{"fps": 30, "input_frames": 90, "future_frames": 150,
 "description": "A ball rolls down a ramp and hits a block."}
```

```bash
python -m real2sim.predict path/to/clip path/to/workdir --agy
```

The prediction is written to `workdir/prediction.mp4`, and a summary to `workdir/report.json`. Without `--agy`,
the same task runs on the package's own tool-use loop instead of the Antigravity CLI.

### Reproduce Physics-IQ Verified

Download the benchmark from
[Hugging Face](https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified) into
`data/physiq_verified/`, then:

```bash
# 1. Make one folder per clip (conditioning video + description only)
python -m real2sim.physiq prepare data/physiq_verified/split-videos/conditioning/30FPS \
    data/physiq_verified/descriptions/best_practice/descriptions_base.csv runs/physiq/verified

# 2. Run one agent per clip, 4 at a time
python -m real2sim.physiq run runs/physiq/verified run_01 --agy -j 4

# 3. Gather the predictions
python -m real2sim.physiq collect runs/physiq/verified run_01 runs/physiq/submission/videos

# 4. Score (needs the benchmark repo in tools/physics-IQ-benchmark, its requirements in .venv-physiq)
.venv-physiq/bin/python -m real2sim.physiq_score runs/physiq/verified run_01
```

`prepare` copies only the conditioning videos and descriptions. The real future videos stay in `data/`, which
the agents can't see.

---

## The earlier pipeline: scene to sim-ready assets

The tools above grew out of an earlier pipeline, still in the package. It turns a handheld phone video of a
scene into one clean, textured, physics-ready model for each object:

```bash
real2sim recon desk.mp4 runs/desk      # frames → camera poses (VGGT) → metric scale (MoGe-2) → fused mesh
real2sim objects runs/desk             # find and segment objects, rebuild each as CAD, review
real2sim sim runs/desk --physics       # photo textures, materials, joints, MJCF/URDF export, MuJoCo check
```

It was developed on desk-scale scenes, and its object listing, materials and reviews use Claude, so it needs
an Anthropic API key. Run `real2sim --help` to see all of its commands.

---

## Licences

This code is MIT-licensed. The models it calls have their own terms:

| Model | Used by | Licence |
|---|---|---|
| MoGe-2 (`Ruicheng/moge-2-vitl-normal`, pinned to revision `cb0e8bbd`) | `scan` | Microsoft now lists the weights under CC BY-NC-SA 4.0 |
| SAM 2 | `segment` | Apache-2.0 |
| VGGT-1B | earlier pipeline only | Non-commercial |

Check these terms before any commercial use.
