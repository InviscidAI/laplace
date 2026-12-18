"""Shared Claude helpers: one client, images sent at the size Claude processes them, and a
running token/cost tally so every stage can report what it spent."""
from __future__ import annotations

import base64
import threading
from pathlib import Path

import anthropic
import cv2
import numpy as np

from .scale_objects import resized_size

MODEL = "claude-opus-5-5"
# USD per million tokens (input, output), list prices; Haiku 5.5's apply to prompts up to 100K tokens,
# which every prompt here is (the prompt-size cap in spec.py).
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50),
          # Gemini 4, from third-party price pages (Dec 2026), not Google's own: check before relying on them
          "gemini-4-neon": (3.0, 15.0), "gemini-4-hydrogen": (1.50, 7.50), "gemini-4-argon": (4.0, 20.0),
          "gemini-4-carbon": (4.0, 20.0)}
# USD per million cached input tokens; Neon's is published, the others assume 0.1x input like Claude's
CACHED = {"gemini-4-neon": 0.15, "gemini-4-hydrogen": 0.15, "gemini-4-argon": 0.40, "gemini-4-carbon": 0.40}

_client = None
_lock = threading.Lock()
usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0}
by_model: dict[str, dict] = {}  # the same tally, per model
call_log = None  # if set, called with one dict per API call: model, who, token counts, usd


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(max_retries=6)
    return _client


def image_block(img: np.ndarray | str | Path, quality: int = 92) -> tuple[dict, tuple[int, int], float]:
    """An image content block at exactly the size Claude processes. Returns the block, the sent
    size (w, h) and the factor from sent pixels back to the given image's pixels."""
    if not isinstance(img, np.ndarray):
        img = cv2.imread(str(img))
    h, w = img.shape[:2]
    rw, rh = resized_size(w, h)
    if (rw, rh) != (w, h):
        img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
    data = base64.standard_b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()).decode()
    return ({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
            (rw, rh), w / rw)


def record(resp, model: str = MODEL, who: str = "") -> None:
    pin, pout = PRICES[model]
    u = resp.usage
    cr, cw = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
    # cache reads are billed at 0.1x the input price; cache writes at 1.25x (5-minute) or 2x (1-hour)
    cw1h = getattr(getattr(u, "cache_creation", None), "ephemeral_1h_input_tokens", 0) or 0
    usd = ((u.input_tokens + 0.1 * cr + 1.25 * (cw - cw1h) + 2.0 * cw1h) * pin + u.output_tokens * pout) / 1e6
    if call_log:
        call_log({"model": model, "who": who, "usage": {"input": u.input_tokens, "cache_read": cr,
                  "cache_write": cw, "cache_write_1h": cw1h, "output": u.output_tokens}, "usd": round(usd, 4)})
    with _lock:
        usage["calls"] += 1
        tin = u.input_tokens + cr + cw
        usage["input_tokens"] += tin
        usage["output_tokens"] += u.output_tokens
        usage["usd"] += usd
        bm = by_model.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
        bm["calls"] += 1
        bm["input_tokens"] += tin
        bm["output_tokens"] += resp.usage.output_tokens
        bm["usd"] += usd


def cost(u: dict | None = None) -> float:
    """USD, priced per call at the model that answered it (list prices)."""
    return (u or usage)["usd"]


def parse(content: list, schema, effort: str = "high", max_tokens: int = 16000, system: str | None = None,
          model: str = MODEL, who: str = ""):
    """messages.parse with one user turn; records usage; returns the parsed object or None."""
    kw = {"system": system} if system else {}
    with client().messages.stream(
            model=model, max_tokens=max_tokens, output_config={"effort": effort},
            messages=[{"role": "user", "content": content}], output_format=schema, **kw) as s:
        resp = s.get_final_message()
    record(resp, model, who)
    return resp.parsed_output
