"""A second pair of eyes on each built object, in a fresh thread: it sees only the object's name and
description and the feedback sheet of the model (per view: photo | model drawn into the photo |
silhouettes; then the scan and the model from three sides), never the builder's reasoning.

- `review`: rebuild or keep, with the defects it can name.
- `prefer`: of two builds of the same object, which is the better stand-in, given both sheets and each
  build's measured fit.
"""
from __future__ import annotations

from typing import Literal

import cv2
from pydantic import BaseModel, Field

from pathlib import Path

from . import gem, llm
from .scale_objects import resized_size

EFFORT = "high"  # at "low" the reviewer answered without thinking and kept builds with obvious defects (desk run 2)


class Problem(BaseModel):
    view: str = Field(description="which view or panel shows it")
    what: str = Field(description="the defect, concretely: what is missing, extra, too long, too short, by roughly how much")


class Verdict(BaseModel):
    decision: Literal["keep", "rebuild"]
    problems: list[Problem]


class Preference(BaseModel):
    better: Literal["A", "B"]
    why: str


GOAL = """The model stands in for the real object in a robot physics simulator. It should look like the real object:
its shape, proportions and features (not a rough proxy made of boxes where the object is not boxy), its size
to about 1 cm, and facing the way the real one faces. Colour, printed graphics and texture do not matter
(they are added separately)."""

REVIEW = """You are checking a 3D model built by someone else. It stands in for one real object: "{name}" -
{description}.

The images above, each with its caption: first six labelled isometric views comparing the raw scan of the object
with the model, then frames of the video, each as [photo | the same photo with the model's visible edges drawn
in]. The scan has only what the camera saw, so it can be missing parts of the object.

""" + GOAL + """

Decide whether it must be rebuilt. Rebuild for a defect you can name and point to in a view: a part
missing or extra, wrong length, width or height by more than about 1 cm, wrong shape, or facing the wrong
way. Model edges a few pixels off the real object's outline are not defects."""

PREFER = """Two 3D models, A and B, were built for the same real object: "{name}" - {description}.

The images above show each model the same way, each with its caption: six labelled isometric views comparing the
raw scan of the object with the model, then frames of the video, each as [photo | the same photo with the
model's visible edges and outline drawn in]. The scan has only what the camera saw, so it can be missing
parts of the object.

""" + GOAL + """

Which is the better stand-in for the real object?"""


REVIEWER = "gemini-4-neon"  # any Gemini model id, or "claude" for Opus. Argon caught every visible defect Claude
# missed on the desk's 8-build test (Dec 2026); Neon replaces it (Argon may be routed to Carbon from Dec 15).


def _gemini_parse(items: list, schema, model: str, who: str):
    """items: text strings and images (np.ndarray, sent at the size Claude gets them)."""
    blocks = [it if isinstance(it, str) else llm.image_block(it)[0] for it in items]
    return gem.parse(blocks, schema, model, who)


def review(images: list[tuple[str, "np.ndarray"]], name: str, description: str,
           reviewer: str | None = None) -> Verdict | None:
    """images: (caption, image) pairs, as agent.review_images makes them."""
    reviewer = reviewer or REVIEWER
    if reviewer != "claude":
        items = [x for cap, im in images for x in (cap, im)] + [REVIEW.format(name=name, description=description)]
        return _gemini_parse(items, Verdict, reviewer, f"review:{name}")
    content = []
    for cap, im in images:
        content += [{"type": "text", "text": cap}, llm.image_block(im)[0]]
    return llm.parse(content + [{"type": "text", "text": REVIEW.format(name=name, description=description)}],
                     Verdict, effort=EFFORT, max_tokens=8000, who=f"review:{name}")


def prefer(images_a: list, images_b: list, name: str, description: str,
           reviewer: str | None = None) -> Preference | None:
    """Of two builds of the same object, which is the better stand-in; images as agent.review_images makes them."""
    reviewer = reviewer or REVIEWER
    text = PREFER.format(name=name, description=description)
    if reviewer != "claude":
        items = (["MODEL A:"] + [x for cap, im in images_a for x in ("Model A. " + cap, im)]
                 + ["MODEL B:"] + [x for cap, im in images_b for x in ("Model B. " + cap, im)] + [text])
        return _gemini_parse(items, Preference, reviewer, f"prefer:{name}")
    content = [{"type": "text", "text": "MODEL A:"}]
    for cap, im in images_a:
        content += [{"type": "text", "text": "Model A. " + cap}, llm.image_block(im)[0]]
    content.append({"type": "text", "text": "MODEL B:"})
    for cap, im in images_b:
        content += [{"type": "text", "text": "Model B. " + cap}, llm.image_block(im)[0]]
    return llm.parse(content + [{"type": "text", "text": text}], Preference, effort=EFFORT, max_tokens=8000,
                     who=f"prefer:{name}")


def problems_text(v: Verdict) -> str:
    return ("A REVIEWER LOOKED AT AN EARLIER BUILD OF THIS OBJECT AND FOUND (check these against the photos):\n"
            + "\n".join(f"- [{p.view}] {p.what}" for p in v.problems) + "\n")


def load_sheet(path):
    return cv2.imread(str(path))
