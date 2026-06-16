#!/usr/bin/env python3
"""
The robot's "brain" — runs on the PC (Windows) next to Ollama.

Flow:
  robot (Pi) --POST /infer {image_b64}--> THIS server
                                          --> Ollama (VLM) "look and decide"
                                          --> {"action": "...", "reason": "..."}
            <----------- JSON response --- we return the command

Two modes (selected automatically by the model name):
  • JSON mode (smart models, e.g. qwen2.5vl): the model itself picks the action,
    the answer is forced by a JSON schema.
  • VQA mode (weak models, e.g. moondream): the model answers ONE simple
    question "where is the object?", and our code decides "where to drive". A weak
    model cannot follow complex instructions, but answers a simple question well.

Run:
  pip install -r requirements.txt
  python server.py
Before that:
  ollama pull qwen2.5vl:3b   (or: ollama pull moondream)
"""

import json
import os
import time

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn


# --- settings (can be overridden via environment variables) ---
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5vl:3b")
# What to look for / chase. Change it to your object (preferably bright and contrasting).
TARGET = os.environ.get("TARGET_DESCRIPTION", "a red ball")
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))

# VQA mode is enabled for weak models (moondream etc.), or manually:
#   set BRAIN_MODE=vqa  /  set BRAIN_MODE=json
_mode_env = os.environ.get("BRAIN_MODE", "auto").lower()
if _mode_env == "auto":
    VQA_MODE = any(k in OLLAMA_MODEL.lower() for k in ("moondream", "llava", "bakllava"))
else:
    VQA_MODE = (_mode_env == "vqa")

ACTIONS = ["FORWARD", "LEFT", "RIGHT", "SEARCH", "STOP"]

# ---------- JSON mode (smart models) ----------
SYSTEM_PROMPT = f"""You are the visual pilot of a small ground robot with a front camera.
Your mission: find {TARGET} and drive the robot toward it until the robot is right in front of it.

You receive ONE camera frame. Decide the single best next action:
- FORWARD : {TARGET} is visible and roughly centered ahead -> drive straight toward it.
- LEFT    : {TARGET} is visible on the LEFT side -> turn left to center it.
- RIGHT   : {TARGET} is visible on the RIGHT side -> turn right to center it.
- SEARCH  : {TARGET} is NOT visible in the frame -> rotate in place to look for it.
- STOP    : the robot is right in front of / touching {TARGET} (it fills much of the frame).

Rules:
- Pick exactly ONE action from: FORWARD, LEFT, RIGHT, SEARCH, STOP.
- "left"/"right" are from the robot's point of view (the camera's view).
- Keep "reason" to a short phrase.
Answer ONLY as JSON: {{"action": "<ONE_OF_ABOVE>", "reason": "<short>"}}"""

USER_PROMPT = "Here is the current camera frame. What is the next action?"

FORMAT_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ACTIONS},
        "reason": {"type": "string"},
    },
    "required": ["action"],
}

# ---------- VQA mode (weak models) ----------
# A descriptive question — moondream answers it better than a strict format.
# The position ("left/center/right" or "not"/"no") is extracted from the answer in code.
VQA_PROMPT = (
    f"Where in the image is {TARGET}? "
    f"Describe its position (left, center, or right). "
    f"If {TARGET} is not in the image, say it is not there."
)

app = FastAPI(title="VLM robot brain")


class InferRequest(BaseModel):
    image_b64: str


def _ollama_chat(prompt, b64, fmt=None, num_predict=128):
    msg = {"role": "user", "content": prompt, "images": [b64]}
    messages = [msg]
    if fmt is not None:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, msg]
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": num_predict},
    }
    if fmt is not None:
        payload["format"] = fmt
    r = requests.post(OLLAMA_URL, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["message"]["content"]


def _decide_json(b64):
    content = _ollama_chat(USER_PROMPT, b64, fmt=FORMAT_SCHEMA)
    try:
        parsed = json.loads(content)
        action = str(parsed.get("action", "STOP")).upper().strip()
        reason = parsed.get("reason", "")
    except Exception:  # noqa: BLE001
        action, reason = "STOP", f"parse-fail: {content[:80]}"
    if action not in ACTIONS:
        action = "STOP"
    return action, reason


def _decide_vqa(b64):
    """A simple position question -> the action is chosen in code."""
    text = _ollama_chat(VQA_PROMPT, b64, fmt=None, num_predict=80)
    t = text.lower()
    # First check "not visible / no", then the side.
    if any(w in t for w in ("not there", "not in", "not visible", "no red",
                            "isn't", "is not", "cannot", "can't", "n't see")):
        action = "SEARCH"
    elif "left" in t:
        action = "LEFT"
    elif "right" in t:
        action = "RIGHT"
    elif any(w in t for w in ("center", "centre", "middle")):
        action = "FORWARD"
    else:
        action = "SEARCH"  # unclear answer -> keep searching
    return action, f"vqa:{text.strip()[:50]}"


@app.get("/health")
def health():
    return {"status": "ok", "model": OLLAMA_MODEL, "target": TARGET,
            "mode": "vqa" if VQA_MODE else "json"}


@app.post("/infer")
def infer(req: InferRequest):
    kb = len(req.image_b64) * 3 // 4 // 1024  # base64 -> approx. bytes
    print(f"[brain] <- received image ~{kb} KB")
    t0 = time.time()
    try:
        if VQA_MODE:
            action, reason = _decide_vqa(req.image_b64)
        else:
            action, reason = _decide_json(req.image_b64)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Ollama error: {exc}")

    ollama_ms = int((time.time() - t0) * 1000)
    print(f"[brain] -> {action:7s} | ollama {ollama_ms} ms | {reason}")
    return {"action": action, "reason": reason, "ollama_ms": ollama_ms}


def _self_check():
    mode = "VQA (simple question, logic in code)" if VQA_MODE else "JSON (model decides itself)"
    print(f"[brain] model={OLLAMA_MODEL}  target='{TARGET}'")
    print(f"[brain] mode: {mode}")
    print(f"[brain] Ollama: {OLLAMA_URL}")
    try:
        tags = requests.get(OLLAMA_URL.replace("/api/chat", "/api/tags"), timeout=5)
        names = [m["name"] for m in tags.json().get("models", [])]
        if any(OLLAMA_MODEL.split(":")[0] in n for n in names):
            print(f"[brain] OK: model found among {names}")
        else:
            print(f"[brain] WARNING: '{OLLAMA_MODEL}' not found. Available: {names}")
            print(f"[brain] Run: ollama pull {OLLAMA_MODEL}")
    except Exception as exc:  # noqa: BLE001
        print(f"[brain] WARNING: Ollama is not responding at {OLLAMA_URL} ({exc}).")


if __name__ == "__main__":
    _self_check()
    print(f"[brain] Listening on http://{HOST}:{PORT}  (endpoint POST /infer, GET /health)")
    uvicorn.run(app, host=HOST, port=PORT)
