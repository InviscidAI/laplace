# Laplace

Laplace predicts what happens next in a video by simulating it. It doesn't generate video. Given a few seconds
from a fixed camera, an LLM agent rebuilds the scene as metric 3D models, writes a physics simulation of what
happens next, and renders that simulation back into the original camera.

**Physics-IQ Verified (v2v): 69.84**, from one run of all 198 clips with no selection. Freezing the last frame
scores 30.48 and looping the input 36.71. See [results/physics-iq-verified/REPORT.md](results/physics-iq-verified/REPORT.md).

## How it works

Each clip gets one agent: a planner, Gemini 4 Neon, running in the Antigravity CLI (`agy`). It works in a
sandboxed folder holding only the input video and a text description. Its tools are MCP servers backed by this
package:

| Tool | Module | What it does |
|---|---|---|
| `scan` | `modal_app.moge_depth`, `agent.py` | Metric depth and camera per frame (MoGe-2), and a levelled scene mesh |
| `segment` | `segment.py`, `modal_app.sam2_masks` | Tracks an object through all frames from a box (SAM 2) |
| `cad` | `agent_build.py`, `fit.py`, `review.py` | A writer subagent writes a parametric build123d program, the harness fits it to the object's outline, a reviewer keeps it or asks for a rebuild |
| `scan_mesh` | `agent.py` | Uses the scanned mesh directly |
| `texture` | `textures.py` | Colours a model from the frames that see it |
| `render` | `render.py` | Draws models at given poses into the camera |
| `check` | `predict.py`, `score.py` | Scores a video against the input frames with the benchmark's metrics |
| `paramfit` | `paramfit.py` | Tracks a fixed-shape model's pose on chosen frames |

The agent writes its own simulation, in Blender (rigid bodies, fluids, cloth, soft bodies) or in its own Python
code. It fits physical constants by re-simulating the input period and comparing with `check`, then runs the
simulation on and path-traces the future.

- `predict.py`: one clip, end to end (prompt, sandbox, agy launch, watchdog, report).
- `mcp_server.py`: the tools as MCP servers.
- `agy_agents/`: the planner and CAD subagent definitions.

The rest of the package (`cli.py`, `build.py`, `physics.py`, ...) is the earlier video-to-simulation-scene
pipeline the tools grew out of.

## Setup

Linux with bubblewrap (the agent's shell sandbox) and systemd user scopes (the per-clip memory cap).

```bash
python3 -m venv .venv && .venv/bin/pip install -e . build123d
# Blender 5.3, reachable as .venv/bin/blender
.venv/bin/modal token new && .venv/bin/modal deploy real2sim/modal_app.py   # GPU functions: MoGe-2, SAM 2
echo "GEMINI_API_KEY=..." > .env                                            # the CAD subagents and API billing
```

You also need the Antigravity CLI (`agy`) installed at `~/.local/bin/agy`, signed in or set up for API-key use.

## Reproducing Physics-IQ Verified

```bash
# benchmark data from https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified in data/physiq_verified/
python -m real2sim.physiq prepare data/physiq_verified/split-videos/conditioning/30FPS \
    data/physiq_verified/descriptions/best_practice/descriptions_base.csv runs/physiq/verified
python -m real2sim.physiq run runs/physiq/verified run_01 --agy -j 4      # one agent per clip
python -m real2sim.physiq collect runs/physiq/verified run_01 runs/physiq/submission/videos
# scoring: the benchmark repo cloned into tools/physics-IQ-benchmark, its requirements in .venv-physiq
.venv-physiq/bin/python -m real2sim.physiq_score runs/physiq/verified run_01
```

`prepare` copies only the conditioning videos and descriptions into the clip folders. The testing videos stay in
`data/`, which the agents can't see.

## Model licences

This code is MIT-licensed. The models it calls have their own terms:
- MoGe-2 (`Ruicheng/moge-2-vitl-normal`) is pinned to revision `cb0e8bbd`. Microsoft now lists the weights under
  CC BY-NC-SA 4.0.
- VGGT-1B, used only by the earlier pipeline, is non-commercial.
- SAM 2 is Apache-2.0.

Check these terms before any commercial use.
