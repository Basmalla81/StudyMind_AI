"""
Tiny LLM client (OpenAI-compatible chat API). Default provider: Groq.

Setup (once):
  1. Create a free key at https://console.groq.com  ->  API Keys
  2. Put it in the .env file in the project root:   GROQ_API_KEY=gsk_...
Optional settings (env or .env):
  GROQ_MODEL / LLM_MODEL   force a model name. If empty, the script asks Groq which models are
                           available and picks a good one automatically.
  LLM_BASE_URL             default: https://api.groq.com/openai/v1   (any OpenAI-compatible provider works)
  LLM_API_KEY              use instead of GROQ_API_KEY for another provider

Check that everything works:   python -m evaluation.llm
Use as the judge in the evaluation:   --judge evaluation.llm:ask_llm
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import requests


def _load_env() -> None:
    p = Path(".env")
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
# Best first. Model names change over time, so the first one that Groq reports as available is used.
PREFERRED = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
_SKIP = ("whisper", "tts", "guard", "embed", "orpheus", "distil-whisper", "compound", "safeguard")
_model_cache: dict[str, str] = {}


def _key() -> str:
    key = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("No API key found. Put GROQ_API_KEY=... in the .env file (see evaluation/llm.py).")
    return key


def list_models() -> list[str]:
    r = requests.get(f"{BASE_URL}/models", headers={"Authorization": f"Bearer {_key()}"}, timeout=60)
    r.raise_for_status()
    return sorted(m["id"] for m in r.json().get("data", []))


def get_model(refresh: bool = False) -> str:
    forced = os.getenv("LLM_MODEL") or os.getenv("GROQ_MODEL")
    if forced:
        return forced
    if "m" in _model_cache and not refresh:
        return _model_cache["m"]
    available = list_models()
    chat = [m for m in available if not any(s in m.lower() for s in _SKIP)]
    for p in PREFERRED:
        if p in available:
            _model_cache["m"] = p
            return p
    if not chat:
        raise RuntimeError(f"No chat model available for this key. Models returned: {available}")
    _model_cache["m"] = chat[0]
    return chat[0]


def ask_llm(prompt: str, system: str | None = None, temperature: float = 0.0, max_retries: int = 6) -> str:
    key = _key()
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    model, refreshed = get_model(), False
    for attempt in range(max_retries):
        r = requests.post(f"{BASE_URL}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "messages": messages, "temperature": temperature}, timeout=120)
        if r.status_code == 404 and not refreshed and not (os.getenv("LLM_MODEL") or os.getenv("GROQ_MODEL")):
            model, refreshed = get_model(refresh=True), True      # model was retired: pick another one
            continue
        if r.status_code in (429, 500, 502, 503):                  # free tier rate limit: wait and retry
            try:
                wait = float(r.headers.get("retry-after", 2 ** attempt))
            except ValueError:
                wait = 2 ** attempt
            print(f"  (LLM busy/rate limit - waiting {min(wait, 60):.0f}s)", flush=True)
            time.sleep(min(wait, 60))
            continue
        if not r.ok:                                               # show WHY it failed
            raise RuntimeError(f"LLM API error {r.status_code} (model '{model}'): {r.text[:400]}")
        return r.json()["choices"][0]["message"]["content"] or ""
    raise RuntimeError("LLM request failed after several retries (rate limit?). Try again later or use --sleep 3.")


if __name__ == "__main__":
    # Health check:  python -m evaluation.llm
    try:
        models = list_models()
        print("Models available for your key:")
        for m in models:
            print("  -", m)
        print("\nSelected model:", get_model())
        print("Test answer:", ask_llm("Reply with the single word: OK").strip()[:100])
        print("\nLLM connection works.")
    except Exception as e:
        print("FAILED:", e)
        sys.exit(1)
