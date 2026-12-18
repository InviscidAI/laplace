"""The harness's computation as MCP tools, for agents run by the Antigravity CLI (agy); see predict.run_agy.

  python -m real2sim.mcp_server <role> <working folder> <clip folder>

Roles, one server per agent:
  planner   scan, segment, scan_mesh, texture, render, check   (the API planner's tools; agy's own sandboxed shell
            and file tools replace shell and look)
  writer    object_sheet, fit                                    (cad's writer, as a subagent)
  reviewer  review_images, keep                                  (cad's reviewer, as a subagent)
The writer and reviewer get the same prompts and images as agent.do_build gives them: object_sheet returns the
writer's instructions for the object, review_images the reviewer's question with its images.

Speaks MCP over stdio (JSON-RPC, one message per line). Everything the tool code prints goes to stderr. Every call
is logged to <working folder>/log.jsonl.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

PROTO = os.fdopen(os.dup(1), "w", buffering=1)  # the protocol channel; fd 1 then goes to stderr for tool output
os.dup2(2, 1)
sys.stdout = sys.stderr

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402

from . import agent, predict, review  # noqa: E402
from .agent import image, text  # noqa: E402

ROLE, WORK, CLIP = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
T0 = time.time()
_lock = threading.Lock()
BUILDS = ("first", "rebuild")


def log(rec: dict) -> None:
    with _lock, (WORK / "log.jsonl").open("a") as f:
        f.write(json.dumps({"t": round(time.time() - T0, 1), "who": ROLE, **rec}, default=str) + "\n")


def frames_arg(inp) -> list[int] | None:
    f = inp.get("frames")
    return [int(i) for i in f] if f else None


def target(name: str, frames: list[int] | None) -> agent.Target:
    if not (WORK / "segments" / f"{name}.ply").exists():
        raise FileNotFoundError(f"no scan cut for '{name}': it must be segmented under that name first")
    tgt = agent.Target(WORK, name)
    if frames is not None:  # as in agent.do_build
        tgt.views = [i for i in tgt.views_all() if i in frames][:agent.N_VIEWS] or list(frames)[:agent.N_VIEWS]
    return tgt


def build_dir(name: str, build: str) -> Path:
    if build not in BUILDS:
        raise ValueError(f"build must be one of {BUILDS}")
    return WORK / "builds" / name / build


def last_fit(name: str, build: str) -> Path | None:
    p = build_dir(name, build) / "last.json"
    return Path(json.loads(p.read_text())["mesh"]) if p.exists() else None


# ---------------------------------------------------------------- writer

def object_sheet(inp):
    name, frames = inp["name"], frames_arg(inp)
    tgt = target(name, frames)
    lo, hi = tgt.cut.vertices.min(0), tgt.cut.vertices.max(0)
    brief = agent.BUILDER.format(name=name, instructions=inp["instructions"], lo=lo, hi=hi,
                                 sheet_text=agent.SHEET_TEXT, cap=agent.BUILDER_RUNS)
    brief = brief.replace("When the fit is good, call `done` with a short summary.",
                          "When the fit is good, stop and reply with a short summary.")
    return [text(brief), text("The object (no model yet):"), image(tgt.sheet(None)),
            text("Write the program and fit it.")]


def fit(inp):
    name, build, frames = inp["name"], inp["build"], frames_arg(inp)
    out = build_dir(name, build)
    out.mkdir(parents=True, exist_ok=True)
    k = len(list(out.glob("fit[0-9][0-9].py"))) + 1
    if k > agent.BUILDER_RUNS:
        return [text(f"No fits left: this build has had its {agent.BUILDER_RUNS}. Stop and reply with your summary.")]
    tgt = target(name, frames)
    r = agent.run_fit(WORK, name, inp["code"], out / f"fit{k:02d}", frames)
    content = []
    if not r.get("ok"):
        msg = f"fit {k} failed:\n{r.get('error', '')}"
    else:
        m = trimesh.Trimesh(np.asarray(r.pop("vertices")), np.asarray(r.pop("faces")), process=False)
        m.export(out / f"fit{k:02d}.ply")
        np.save(out / f"fit{k:02d}_faces.npy", np.asarray(r.pop("face_ids", []), np.int32))
        (out / f"fit{k:02d}.json").write_text(json.dumps(r, indent=1))
        (out / "last.json").write_text(json.dumps({"mesh": str(out / f"fit{k:02d}.ply"), "fit": r}))
        sheet = tgt.sheet(m)
        cv2.imwrite(str(out / f"fit{k:02d}_sheet.jpg"), sheet)
        msg = agent.fit_text(k, r)
        content.append(image(sheet))
    if k >= agent.BUILDER_RUNS:
        msg += "\nThat was your last fit."
    return [text(msg)] + content


# ---------------------------------------------------------------- reviewer

def _images(name: str, build: str, frames):
    mesh = last_fit(name, build)
    if mesh is None:
        return None
    tgt = target(name, frames)
    imgs = agent.review_images(tgt, trimesh.load(mesh, force="mesh", process=False), agent.face_ids_for(mesh))
    for k, (_, im) in enumerate(imgs):  # what the reviewer saw, kept with the build
        cv2.imwrite(str(build_dir(name, build) / f"review_{k}.jpg"), im)
    return imgs


def review_images(inp):
    name, which, frames, desc = inp["name"], inp["build"], frames_arg(inp), inp["description"]
    if which in BUILDS:
        imgs = _images(name, which, frames)
        if imgs is None:
            return [text(f"The {which} build of '{name}' has no successful fit.")]
        out = []
        for cap, im in imgs:
            out += [text(cap), image(im)]
        return out + [text(review.REVIEW.format(name=name, description=desc)
                           + "\nAnswer keep or rebuild; for rebuild, list each problem with the view or panel "
                             "that shows it.")]
    if which == "both":
        a, b = _images(name, "first", frames), _images(name, "rebuild", frames)
        if a is None or b is None:
            return [text("Both builds need a successful fit to be compared.")]
        out = [text("MODEL A:")]
        for cap, im in a:
            out += [text("Model A. " + cap), image(im)]
        out.append(text("MODEL B:"))
        for cap, im in b:
            out += [text("Model B. " + cap), image(im)]
        return out + [text(review.PREFER.format(name=name, description=desc) + "\nAnswer A or B, and why.")]
    raise ValueError("build must be first, rebuild or both")


def keep(inp):
    name, build = inp["name"], inp["build"]
    mesh = last_fit(name, build)
    if mesh is None:
        return [text(f"The {build} build of '{name}' has no successful fit to keep.")]
    (WORK / "models").mkdir(exist_ok=True)
    shutil.copy(mesh, WORK / "models" / f"{name}.ply")
    f_ = json.loads((build_dir(name, build) / "last.json").read_text())["fit"]
    (WORK / "builds" / name / "kept.json").write_text(json.dumps({"build": build, "mesh": str(mesh),
                                                                  "note": inp.get("report", "")}, indent=1))
    sheet = build_dir(name, build) / (mesh.stem + "_sheet.jpg")
    return [text(f"Kept the {build} build: saved to models/{name}.ply (its sheet: {sheet.relative_to(WORK)}). Fit: "
                 f"outline overlap (IoU) mean {f_['mean_iou']:.2f} over {f_['frames']} frames; gap to the scan points "
                 f"median {1000 * f_['gap_median_m']:.1f} mm, 90th percentile {1000 * f_['gap_p90_m']:.1f} mm.")]


# ---------------------------------------------------------------- planner

def planner_call(name, inp):
    if name == "scan":
        return [text(agent.do_scan_fixed(WORK, inp["frames_dir"], inp.get("up"), inp.get("mesh_frame")))]
    if name == "segment":
        return agent.do_segment(WORK, inp["name"], int(inp["frame"]), inp["box"])
    if name == "scan_mesh":
        return agent.do_scan_mesh(WORK, inp["name"])
    if name == "texture":
        return predict.do_texture(WORK, inp["name"], inp["views"])
    if name == "render":
        return predict.do_render(WORK, inp["poses"], inp["out"], inp.get("background"))
    if name == "check":
        return predict.do_check(WORK, CLIP, inp["video"], int(inp["first_frame"]))
    raise ValueError(f"unknown tool {name}")


S = {"type": "string"}
FRAMES = {"type": "array", "items": {"type": "integer"},
          "description": "fit and show only these frames (default: every frame with a mask)"}
BUILD = {"type": "string", "enum": list(BUILDS)}
WRITER_TOOLS = [
    {"name": "object_sheet", "description": "Start here: your instructions for this object and its sheet (photos "
     "with its mask, no model yet).", "input_schema": {"type": "object", "properties": {
         "name": S, "instructions": {"type": "string", "description": "what the planner says about the object (and "
                                     "any problems a reviewer found), as given in your task"},
         "frames": FRAMES}, "required": ["name", "instructions"]}},
    {"name": "fit", "description": "Fit the program's parameters to the photos; returns the fitted values, the "
     "outline overlap and the gap to the scan points, and the sheet.", "input_schema": {"type": "object",
     "properties": {"name": S, "build": BUILD, "code": S, "frames": FRAMES}, "required": ["name", "build", "code"]}},
]
REVIEWER_TOOLS = [
    {"name": "review_images", "description": "What you judge a build from, with the question to answer: build "
     "'first' or 'rebuild' to check one build, 'both' to compare them (A = first, B = rebuild).",
     "input_schema": {"type": "object", "properties": {
         "name": S, "build": {"type": "string", "enum": ["first", "rebuild", "both"]},
         "description": {"type": "string", "description": "what the planner says about the object"},
         "frames": FRAMES}, "required": ["name", "build", "description"]}},
    {"name": "keep", "description": "Save a build's last successful fit as the object's model (models/<name>.ply).",
     "input_schema": {"type": "object", "properties": {"name": S, "build": BUILD, "report": S},
                      "required": ["name", "build"]}},
]
PLANNER_NAMES = ("scan", "segment", "scan_mesh", "texture", "render", "check")
TOOLS = {"planner": [t for t in predict.TOOLS if t["name"] in PLANNER_NAMES],
         "writer": WRITER_TOOLS, "reviewer": REVIEWER_TOOLS}[ROLE]
CALLS = {"object_sheet": object_sheet, "fit": fit, "review_images": review_images, "keep": keep}


def mcp_content(blocks: list[dict]) -> list[dict]:
    out = []
    for b in blocks:
        if b["type"] == "image":
            out.append({"type": "image", "data": b["source"]["data"], "mimeType": b["source"]["media_type"]})
        else:
            out.append({"type": "text", "text": b["text"]})
    return out


def send(msg: dict) -> None:
    with _lock:
        PROTO.write(json.dumps(msg) + "\n")
        PROTO.flush()


def call(mid, params) -> None:
    name, inp = params.get("name"), params.get("arguments") or {}
    log({"tool": name, "input": {k: (v[:200] + "...") if isinstance(v, str) and len(v) > 200 else v
                                 for k, v in inp.items()}})
    try:
        if name not in {t["name"] for t in TOOLS}:
            raise ValueError(f"unknown tool {name}")
        blocks = CALLS[name](inp) if name in CALLS else planner_call(name, inp)
        res = {"content": mcp_content(blocks)}
        log({"result": name, "text": " ".join(b["text"] for b in blocks if b["type"] == "text")[:500]})
    except Exception as e:  # noqa: BLE001  (a failed tool is reported to the agent, not hidden)
        traceback.print_exc()
        res = {"content": [{"type": "text", "text": f"{name} failed: {type(e).__name__}: {e}"}], "isError": True}
        log({"result": name, "error": f"{type(e).__name__}: {e}"})
    send({"jsonrpc": "2.0", "id": mid, "result": res})


def main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        m = json.loads(line)
        mid, meth = m.get("id"), m.get("method")
        if meth == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": (m.get("params") or {}).get("protocolVersion", "2025-06-18"),
                "capabilities": {"tools": {}}, "serverInfo": {"name": f"real2sim-{ROLE}", "version": "1"}}})
        elif meth == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [
                {"name": t["name"], "description": t["description"], "inputSchema": t["input_schema"]}
                for t in TOOLS]}})
        elif meth == "tools/call":
            threading.Thread(target=call, args=(mid, m.get("params") or {}), daemon=True).start()
        elif mid is not None:  # ping and anything else that expects an answer
            send({"jsonrpc": "2.0", "id": mid, "result": {}})


if __name__ == "__main__":
    main()
