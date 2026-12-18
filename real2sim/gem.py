"""Gemini helpers: one client, Claude-style content blocks converted to Gemini parts, a tool-use loop with
the same contract as agent.loop, and usage recorded into llm's tally (so reports price every call)."""
from __future__ import annotations

import base64
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import llm

_client = None
_lock = threading.Lock()


def load_key():
    """GEMINI_API_KEY into os.environ from the project's .env, if it isn't set already."""
    if "GEMINI_API_KEY" not in os.environ:
        env = Path(__file__).resolve().parent.parent / ".env"
        for line in env.read_text().splitlines() if env.exists() else []:
            if line.startswith("GEMINI_API_KEY="):
                os.environ["GEMINI_API_KEY"] = line.split("=", 1)[1].strip()


def client():
    global _client
    from google import genai
    from google.genai import types
    with _lock:
        if _client is None:
            load_key()
            _client = genai.Client(http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=6)))
    return _client


def parts(blocks: list) -> list:
    """Claude-style blocks (text / base64 image) or plain strings -> Gemini parts."""
    from google.genai import types
    out = []
    for b in blocks:
        if isinstance(b, str):
            out.append(types.Part.from_text(text=b))
        elif b.get("type") == "text":
            out.append(types.Part.from_text(text=b["text"]))
        elif b.get("type") == "image":
            out.append(types.Part.from_bytes(data=base64.standard_b64decode(b["source"]["data"]),
                                             mime_type=b["source"].get("media_type", "image/jpeg")))
    return out


def record(r, model: str, who: str = "") -> None:
    """Usage of one response into llm's tally and call log, priced from llm.PRICES / llm.CACHED."""
    u = r.usage_metadata
    prompt, cached = u.prompt_token_count or 0, u.cached_content_token_count or 0
    out = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
    pin, pout = llm.PRICES[model]
    usd = ((prompt - cached) * pin + cached * llm.CACHED.get(model, 0.1 * pin) + out * pout) / 1e6
    if llm.call_log:
        llm.call_log({"model": model, "who": who, "usage": {"input": prompt - cached, "cache_read": cached,
                      "cache_write": 0, "cache_write_1h": 0, "output": out}, "usd": round(usd, 4)})
    with llm._lock:
        llm.usage["calls"] += 1
        llm.usage["input_tokens"] += prompt
        llm.usage["output_tokens"] += out
        llm.usage["usd"] += usd
        bm = llm.by_model.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
        bm["calls"] += 1
        bm["input_tokens"] += prompt
        bm["output_tokens"] += out
        bm["usd"] += usd


PARSE_MAX_OUTPUT = 16000  # a review is a few thousand tokens; runaway answers (up to 65k seen) stop here and fail


def parse(blocks: list, schema, model: str, who: str = ""):
    """One call answered in `schema` (a pydantic model); returns the parsed object or None."""
    from google.genai import types
    r = client().models.generate_content(
        model=model, contents=parts(blocks),
        config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema,
                                           max_output_tokens=PARSE_MAX_OUTPUT))
    record(r, model, who)
    return r.parsed


def loop(model: str, system: str, content: list, tools: list[dict], handle, effort: str = "high",
         log=None, who: str = "") -> list:
    """agent.loop for a Gemini model: the same tools (Claude format), handler and stop rule. A tool's text goes
    back as its function response; its images follow in the same turn, labelled with the tool's name."""
    from google.genai import types
    decl = [types.FunctionDeclaration(name=t["name"], description=t.get("description", ""),
                                      parameters_json_schema=t["input_schema"]) for t in tools]
    cfg = types.GenerateContentConfig(
        system_instruction=system or None, max_output_tokens=32000,
        tools=[types.Tool(function_declarations=decl)],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        thinking_config=types.ThinkingConfig(thinking_level="low" if effort == "low" else "high"))
    msgs = [types.Content(role="user", parts=parts(content))]
    while True:
        r = client().models.generate_content(model=model, contents=msgs, config=cfg)
        record(r, model, who)
        c = r.candidates[0].content if r.candidates and r.candidates[0].content else None
        if c is None:
            return msgs
        msgs.append(c)  # kept whole: thought signatures must go back with the calls
        calls = [p.function_call for p in c.parts or [] if p.function_call]
        if log:
            for p in c.parts or []:
                if p.text and not p.thought and p.text.strip():
                    log({"model": model, "text": p.text})
        if not calls:
            return msgs

        def one(fc):
            args = dict(fc.args or {})
            if log:
                log({"model": model, "tool": fc.name, "input": args})
            try:
                return handle(fc.name, args)
            except Exception as e:  # noqa: BLE001  (the error goes back to the model)
                return [{"type": "text", "text": f"tool error: {type(e).__name__}: {e}"}], False

        with ThreadPoolExecutor(len(calls)) as ex:
            out = list(ex.map(one, calls))
        resp, extra = [], []
        for fc, (blocks, _) in zip(calls, out):
            txt = "\n".join(b["text"] for b in blocks if b.get("type") == "text")
            imgs = [b for b in blocks if b.get("type") == "image"]
            resp.append(types.Part(function_response=types.FunctionResponse(
                id=fc.id, name=fc.name, response={"result": txt + (f"\n({len(imgs)} image(s) follow)" if imgs else "")})))
            if imgs:
                extra += [types.Part.from_text(text=f"Images from {fc.name}:")] + parts(imgs)
        msgs.append(types.Content(role="user", parts=resp + extra))
        if any(stop for _, stop in out):
            return msgs
