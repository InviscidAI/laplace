# Laplace on Physics-IQ Verified (v2v): predicting the future by simulating it

**Physics-IQ Verified score: 69.30 ± 0.50** (mean and sample standard deviation of 4 runs, all 198 clips each, no
selection). Baselines on the same scorer:
freezing the last input frame scores 30.48, looping the input scores 36.71.

Laplace does not generate video. For each clip, an LLM agent rebuilds the scene as metric 3D models, writes a
physics simulation of what happens next, and renders that simulation into the original camera over the real
background. No video model is used anywhere: each prediction is a rendered simulation composited into the real
scene.

## Method

Each of the 198 clips (66 scenarios × 3 views) is an independent run of one agent:

- **Input:** the benchmark's conditioning video (the 3 s before the switch frame, downscaled to 1280×720 at
  30 fps) and the scenario's description from the benchmark's best-practice prompt file
  (`descriptions/best_practice/descriptions_base.csv`, unchanged).
- **Output:** `prediction.mp4`, the next 150 frames (5 s) as the same fixed camera would film them.
- **Planner:** Gemini 4 Neon (thinking level high) running in the Antigravity CLI, headless.

The planner is told to rebuild the objects that matter, simulate, check its simulation against the input, then
predict. It works through these tools:

| Tool | What it does |
|---|---|
| `scan` | Metric depth and camera per frame (MoGe-2), and a levelled scene mesh |
| `segment` | Tracks one object through all frames from a box (SAM 2) and cuts it out of the scene mesh |
| `cad` | Builds a segmented object as a parametric CAD program (build123d). A writer subagent (Gemini 4 Hydrogen) picks the structure, the harness fits dimensions, positions and angles to the object's outline across frames, and a reviewer subagent keeps it or asks for a rebuild |
| `scan_mesh` | Uses the scanned mesh directly for objects that don't need CAD |
| `texture` | Colours a model from the video frames that see it |
| `render` | Draws models at given poses into the camera over a background |
| `check` | Scores a video against the real **input** frames it covers, with the benchmark's metrics |
| `paramfit` | Tracks a fixed-shape model's pose on chosen input frames |
| shell | Sandboxed bash with Python (numpy, scipy, OpenCV, Open3D, trimesh, MuJoCo, build123d) and Blender 5.3 (CPU) |

The agent writes its own simulation. Most use Blender's rigid-body, fluid, cloth and soft-body solvers; some
write their own solver in Python, for example a Hertzian-contact Newton's cradle or a paint height-field dragged
by a brush. It reads masses and inertias from the CAD solids, measures starting positions and velocities from the
input, and fits constants such as friction, restitution and damping by simulating the input period and comparing
it with the real frames using `check`. It then runs the simulation on from the end of the input and path-traces
the future frames, usually compositing them over a clean background plate of the scene.

## Test-data isolation

- The agent only ever sees its own working folder. Its shell runs in bubblewrap with no network, and only the
  project's code and Python environment are mounted read-only alongside it. Web access is denied in the agent's
  settings.
- The working folder holds only the conditioning video and the description. The testing videos (the real future)
  and their masks are never copied into it, and no file the agent can read contains them.
- `check` compares only against the input period the agent was given.
- No best-of-N selection, no prompt rewriting, and no tuning on Physics-IQ (Verified or Original). The harness
  was developed on our own videos and other datasets. Each clip has exactly one prediction per run.

## Results

Scored with the benchmark's own code (mask generation, per-view metrics and `IQTable`, Verified workflow).

| Run | Antigravity CLI | Physics-IQ Verified |
|---|---|---|
| 1 | 1.5.28 | 69.84 |
| 2 | 1.6.0 | 69.44 |
| 3 | 1.6.0 | 68.63 |
| 4 | 1.6.0 | 69.30 |
| **Mean ± std (n = 4)** | | **69.30 ± 0.50** |
| Freeze last input frame | | 30.48 |
| Loop the input | | 36.71 |

The four runs use the same harness, prompts and model; only the Antigravity CLI version differs between run 1 and
runs 2–4. Each run has one prediction per clip, with no selection. The analysis below is of run 1.

Per scenario, averaged over its three views, 19 of the 66 scenarios score 0.9 or more, and 19 score below 0.5.

- **Strongest: rigid-body mechanics.** Rolling, collisions, falling and stacking scenes score near the maximum,
  e.g. weight-on-paper, roll-in-box, balls-collide, two-balls-pass and stable-blocks. So do static scenes and
  slow processes the agent models directly, such as paper-smoke and magnet-wrench.
- **Weakest: optics, mixing liquids and complex combustion.**
  - Rotating mirrors and reflective objects: mirror-ball-rotate 0.12, mirror-teapot-rotate 0.26.
  - Light sources moving over objects: light-on-statue, light-on-mug, light-on-block.
  - Liquids mixing: juice-in-water, liquid-on-duck.
  - A match bursting a balloon: match-blows-balloon 0.15.

  In the optics and mixing scenes the agent rebuilds the setup, but the score depends on the exact rotation phase,
  light falloff or turbulent mixing, which it doesn't reproduce closely enough.
- **Below a baseline: 18 of 198 clips.** Most are steady flows (pouring and mixing), where looping the input
  already reproduces the motion well. One static view ties freeze to 1e-7. The one real failure is
  match-blows-balloon: in all three views the real balloon pops about 1 s into the future, but in our prediction
  it stays whole. The scene then ends nearly still, so freezing the frame scores higher. We did not change the
  harness for any of these clips.

Per-clip scores are in `per_clip.csv`.

## Compute

- **Per clip:** median 71 min wall time (max 3.8 h), CPU only, memory capped at 12.6 GiB.
- **Tokens per clip:** median about 520k input+output tokens, plus about 10M cached-context reads.
- **Parallelism:** 4–12 clips ran at once on two cloud VMs.

## Run notes

We scored the run in tranches as it went, against the freeze and loop baselines, to catch crashes early. No change
was made because of a score.

- **Restart:** after a first tranche (clips 1–24, which scored 82.74 on its 8 scenarios), we added a watchdog
  that kills any single shell command older than 30 min, after a hung command stalled a clip. We then restarted
  the run from clip 1, so that every clip in the submission uses the same harness. The earlier tranche is archived,
  not used.
- **Time limit:** the planner's 3 h time limit was lifted early on, also after a stall.

12 attempts ended without a prediction and were rerun from scratch:
- 3 hit model-provider errors;
- 1 ran out of a time limit added unintentionally;
- 3 ended when a file read outside the working folder was denied;
- 5 were accidentally interrupted.

The failed attempts are kept with the run's logs. Every clip in the submission comes from one completed attempt,
and none was rerun because of its score.

## Files

- `per_clip.csv`: each run's score and the freeze and loop scores for every clip.
- `summary.json`: each run's score, the mean and standard deviation, and the baselines.
- The predicted videos of all 4 runs (198 per run) and `descriptions.csv` are on Hugging Face: [ziming-qiu/laplace-physics-iq-verified](https://huggingface.co/datasets/ziming-qiu/laplace-physics-iq-verified).
