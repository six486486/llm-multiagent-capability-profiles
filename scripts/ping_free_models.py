"""Ping each candidate :free model with a tiny call to verify it's responsive."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()
auth = {
    "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
    "Content-Type": "application/json",
}

candidates = [
    "deepseek/deepseek-v4-flash:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "openai/gpt-oss-120b:free",
    "minimax/minimax-m2.5:free",
    "z-ai/glm-4.5-air:free",
]

for m in candidates:
    t0 = time.time()
    r = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=auth,
        json={"model": m, "messages": [{"role": "user", "content": "Reply with exactly: ok"}],
              "max_tokens": 8},
        timeout=60,
    )
    elapsed = time.time() - t0
    if r.status_code == 200:
        content = r.json()["choices"][0]["message"]["content"][:40]
        print(f"  [OK {r.status_code}] {m:55s} {elapsed:5.1f}s -> {content!r}")
    elif r.status_code == 429:
        ra = r.headers.get("Retry-After", "?")
        print(f"  [RL {r.status_code}] {m:55s} {elapsed:5.1f}s -> Retry-After={ra}s")
    else:
        msg = r.text[:120].replace("\n", " ")
        print(f"  [ERR {r.status_code}] {m:55s} {elapsed:5.1f}s -> {msg}")
    time.sleep(3)  # be polite between probes
