"""Stage 4, default: a planner, one builder agent per object, and a reviewer.

1. Planner (strong model, once per scene): looks at a crop of every object and groups the ones that
   are the same real product (same model, same size). Each group is built once; the others get a copy
   of that model, placed in their own frame.
2. Builders (one agent per object, agent_build.rebuild in build123d/Blender, `rounds` rounds of
   build-and-compare): the cheap model, or the strong one for objects the caller named as points of
   interest (`poi`).
3. Reviewer (strong model, fresh thread per object, review.py): keep or rebuild. Also rebuilt, whatever the
   reviewer says: a model farther than ACCURACY_M from its own scan (median), the one measured check that
   cannot fail a correct model. A rebuild is done by the strong model, told what was found; then the
   reviewer picks the better of the two builds.

Every object is placed from the scan alone: its frame, including z = 0 (the surface it rests on), comes
from its own scan and its support's scan, never from another object's model. So all objects are built at
once, and no model's error moves another object. Contact between them is made by physics (physics.py
settles the scene under gravity and starts the simulation from the resting poses). Output: <run>/fit_cad/<name>.ply (world), .py, _views.jpg, _frame.npz, and report.json.
"""
from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh
from pydantic import BaseModel, Field

from . import agent_build, fit, llm, review, spec
from .geometry import Poses

CHEAP, STRONG = "claude-haiku-5-5", llm.MODEL
MODE = "cad"


class Group(BaseModel):
    names: list[str] = Field(description="two or more objects that are the same real product")
    why: str


class Plan(BaseModel):
    identical: list[Group] = Field(description="groups of objects that are the same real product (same model and "
                                               "size, e.g. identical tubes in a rack); empty if none")


PLAN_PROMPT = """These are crops of every object found in one scene, each outlined in yellow and labelled with its
name. Objects that are the same real product - same model, same size, so that one 3D model fits all of them
- will be modelled once and the model reused. Group them. Only group objects you are sure are identical
products; similar objects of the same kind (two different books, two different mugs) are not identical.

Objects:
{listing}"""


def plan(run: Path, items: list[dict], lab, frames) -> Plan:
    content = []
    for k, it in enumerate(items):
        areas = (lab == k).reshape(len(lab), -1).sum(1)
        if not areas.any():
            continue
        i = int(areas.argmax())
        img = cv2.imread(str(frames[i]))
        m = (lab[i] == k).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, (0, 255, 255), 1)
        x0, y0, x1, y1 = agent_build.ObjectContext._crop(lab, k, i)
        content += [{"type": "text", "text": it["name"]}, llm.image_block(img[y0:y1, x0:x1])[0]]
    listing = "\n".join(f"- {it['name']}: {it['description']}" for it in items)
    content.append({"type": "text", "text": PLAN_PROMPT.format(listing=listing)})
    return llm.parse(content, Plan, effort="medium", max_tokens=8000, model=STRONG) or Plan(identical=[])


def sheet_of(d: Path, name: str):
    return cv2.imread(str(d / f"{name}_views.jpg"))


def adopt(src: Path, out: Path, name: str) -> None:
    for suf in (".ply", ".py", "_views.jpg"):
        if (src / f"{name}{suf}").exists():
            shutil.copy(src / f"{name}{suf}", out / f"{name}{suf}")


def run(run_dir: Path, rounds: int = 5, poi: tuple[str, ...] = (), workers: int = 32,
        only: list[str] | None = None) -> dict:
    seg = run_dir / "segment"
    out = run_dir / f"fit_{MODE}"
    out.mkdir(exist_ok=True)
    att = {t: out / "attempts" / t for t in ("first", "rebuild")}
    for d in att.values():
        d.mkdir(parents=True, exist_ok=True)
    items = json.loads((seg / "objects.json").read_text())
    L = np.load(seg / "labels.npz")
    lab = np.load(seg / "masks.npz")["lab"]
    shared = (o3d.io.read_triangle_mesh(str(run_dir / "reference.ply")), Poses.load(run_dir / "poses.npz"), lab,
              L["label"], fit.desk_frame(L["plane_n"], float(L["plane_d"])))
    frames = sorted((run_dir / "frames_full").glob("*.jpg"))
    by_name = {it["name"]: (k, it) for k, it in enumerate(items)
               if (seg / f"obj_{it['name']}.ply").exists() and (only is None or it["name"] in only)}
    t0, u0 = time.time(), dict(llm.usage)

    pp = run_dir / "plan.json"
    if pp.exists():
        pl = Plan.model_validate_json(pp.read_text())
    else:
        pl = plan(run_dir, items, lab, frames)
        pp.write_text(pl.model_dump_json(indent=1))
    template = {}
    for g in pl.identical:
        names = [n for n in g.names if n in by_name]
        for n in names[1:]:
            template[n] = names[0]
    reports: dict[str, dict] = {}
    supports = set(agent_build.load_supports_json(run_dir).values()) - {agent_build.GROUND}  # for the feedback text

    def context(name):
        k, it = by_name[name]
        ctx = agent_build.ObjectContext(run_dir, k, it, shared, mode=MODE, building=True, support_from="scan")
        ctx.carried = agent_build.carried_scan(run_dir, name)
        ctx.names = [x["name"] for x in items]
        ctx.is_support = name in supports
        return ctx

    def first_build(name):
        ctx = context(name)
        src = template.get(name)
        if src and (out / f"{src}.ply").exists():  # a copy of the identical object's model, in this frame
            tm = trimesh.load(out / f"{src}.ply", process=False)
            tm.apply_transform(np.linalg.inv(np.load(out / f"{src}_frame.npz")["T"]))
            m, tiles, tt = ctx.evaluate(tm)
            w = tm.copy()
            w.apply_transform(ctx.T)
            w.export(att["first"] / f"{name}.ply")
            cv2.imwrite(str(att["first"] / f"{name}_views.jpg"), agent_build._stack(tiles + [tt]))
            rep = {"name": name, "copy_of": src, "metrics": m}
        else:
            rep = agent_build.rebuild(ctx, att["first"], rounds, MODE,
                                      llm_model=STRONG if name in poi else CHEAP)
        return name, rep

    def check(name):
        rep = reports[name]
        _, it = by_name[name]
        if not (att["first"] / f"{name}.ply").exists():
            return name, {"decision": "rebuild", "problems": [], "note": "no first build"}
        out_v = {"decision": "keep", "problems": [], "note": "no answer"}
        v = review.review(sheet_of(att["first"], name), name, it["description"])
        if v:
            out_v = v.model_dump()
        # binding, measured: the scanned surface must be within the plan's accuracy of the model. It
        # cannot fail a correct model (the scan is what the camera saw of this object), and an error here
        # would move everything built on top of it.
        med = (rep["first"].get("metrics") or {}).get("median_m")
        if med is not None and med > spec.ACCURACY_M:
            out_v["decision"] = "rebuild"
            out_v["problems"] = out_v["problems"] + [{
                "view": "measured", "what": f"the scanned surface is {1000 * med:.0f} mm from the model (median); "
                f"it must be within {1000 * spec.ACCURACY_M:.0f} mm. Compare the model's extents with the scan's."}]
            out_v["binding"] = "median distance"
        return name, out_v

    def second_build(name):
        ctx = context(name)
        v = review.Verdict.model_validate({k: reports[name]["review"][k] for k in ("decision", "problems")})
        rep = agent_build.rebuild(ctx, att["rebuild"], rounds, MODE, llm_model=STRONG,
                                  notes=review.problems_text(v))
        _, it = by_name[name]
        choice = "B"
        if (att["first"] / f"{name}.ply").exists() and (att["rebuild"] / f"{name}.ply").exists():
            p = review.prefer(sheet_of(att["first"], name), sheet_of(att["rebuild"], name), name, it["description"],
                              reports[name]["first"].get("metrics"), rep.get("metrics"))
            choice = p.better if p else "B"
            rep["preference_why"] = p.why if p else ""
        elif not (att["rebuild"] / f"{name}.ply").exists():
            choice = "A"
        return name, rep, choice

    names = list(by_name)
    # every object at once: none depends on another one's model
    # templates and singletons first, then copies of them
    for batch in ([n for n in names if n not in template], [n for n in names if n in template]):
        if not batch:
            continue
        with ThreadPoolExecutor(workers) as ex:
            for name, rep in ex.map(first_build, batch):
                reports[name] = {"first": rep}
        with ThreadPoolExecutor(workers) as ex:
            for name, v in ex.map(check, batch):
                reports[name]["review"] = v
        redo = [n for n in batch if reports[n]["review"]["decision"] == "rebuild"]
        for n in batch:
            if n not in redo:
                adopt(att["first"], out, n)
                reports[n]["final"] = "first"
        with ThreadPoolExecutor(workers) as ex:
            for name, rep, choice in ex.map(second_build, redo):
                reports[name]["rebuild"] = rep
                reports[name]["final"] = "first" if choice == "A" else "rebuild"
                adopt(att["first"] if choice == "A" else att["rebuild"], out, name)
    used = {k: llm.usage[k] - u0[k] for k in u0}
    summary = {"plan": pl.model_dump(), "objects": reports, "claude": used,
               "claude_by_model": {k: dict(v) for k, v in llm.by_model.items()},  # whole process
               "wall_s": time.time() - t0, "cheap": CHEAP, "strong": STRONG, "poi": list(poi)}
    (out / "report.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary
