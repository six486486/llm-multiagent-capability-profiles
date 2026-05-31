"""Diagnose OpenRouter 403 by hitting auth/credit endpoints + showing full chat error body."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import os
import requests
from dotenv import load_dotenv

load_dotenv()
key = os.environ.get("OPENROUTER_API_KEY", "")
print(f"Key loaded: {bool(key)}  length={len(key)}  prefix={key[:12]!r}")
print()


def show(label, resp):
    print(f"--- {label}")
    print(f"  status: {resp.status_code}")
    try:
        body = resp.json()
        print(f"  body  : {json.dumps(body, indent=2)[:800]}")
    except ValueError:
        print(f"  body  : {resp.text[:600]}")
    print()


auth = {"Authorization": f"Bearer {key}"}

show("GET /auth/key (verify key + see rate limits)",
     requests.get("https://openrouter.ai/api/v1/auth/key", headers=auth, timeout=15))

show("GET /credits (balance)",
     requests.get("https://openrouter.ai/api/v1/credits", headers=auth, timeout=15))

chat_body = {
    "model": "openai/gpt-5-mini",
    "messages": [{"role": "user", "content": "say hi"}],
    "max_tokens": 5,
}

show("POST /chat/completions (NO Referer header)",
     requests.post("https://openrouter.ai/api/v1/chat/completions",
                   headers={**auth, "Content-Type": "application/json"},
                   json=chat_body, timeout=30))

show("POST /chat/completions (WITH Referer + X-Title — same as openrouter.py)",
     requests.post("https://openrouter.ai/api/v1/chat/completions",
                   headers={**auth,
                            "Content-Type": "application/json",
                            "HTTP-Referer": "https://example.local/marl-llm",
                            "X-Title": "MARL-LLM-Benchmark"},
                   json=chat_body, timeout=30))
