"""Probe whether the (limit-exceeded) key can still call OpenRouter ':free' models,
and enumerate which free models are currently available."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import os
import requests
from dotenv import load_dotenv

load_dotenv()
key = os.environ["OPENROUTER_API_KEY"]
auth = {"Authorization": f"Bearer {key}"}

# 1) Catalog all :free models
print("=== Free-tier models currently on OpenRouter ===")
data = requests.get("https://openrouter.ai/api/v1/models", timeout=30).json()
free_models = [m["id"] for m in data["data"] if m["id"].endswith(":free")]
print(f"({len(free_models)} total)")
for mid in sorted(free_models):
    print(f"  - {mid}")
print()

# 2) Try one ':free' call with our key
target = "qwen/qwen3-next-80b-a3b-instruct:free"
if target not in free_models:
    target = sorted(free_models)[0] if free_models else None

if not target:
    print("No free models found.")
    raise SystemExit

print(f"=== POST /chat/completions with {target} ===")
r = requests.post(
    "https://openrouter.ai/api/v1/chat/completions",
    headers={**auth, "Content-Type": "application/json"},
    json={
        "model": target,
        "messages": [{"role": "user", "content": "Reply with exactly: ok"}],
        "max_tokens": 10,
    },
    timeout=60,
)
print(f"status: {r.status_code}")
try:
    body = r.json()
    print(json.dumps(body, indent=2)[:800])
except ValueError:
    print(r.text[:600])
