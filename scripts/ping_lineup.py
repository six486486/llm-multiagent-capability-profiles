"""Ping each LINEUP_2026 model once and report content + finish_reason.

Identifies which model (if any) returns null/empty content — the kind that
crashes downstream parsing.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import requests
from dotenv import load_dotenv
from src.llms.openrouter import LINEUP_2026

load_dotenv()
auth = {
    "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
    "Content-Type": "application/json",
}

for entry in LINEUP_2026:
    r = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=auth,
        json={
            "model": entry["id"],
            "messages": [{"role": "user", "content": 'Reply with this exact JSON: {"action":"ok","payload":null,"rationale":"hi"}'}],
            "max_tokens": 4096,  # reasoning models (gpt-5*) need headroom
        },
        timeout=60,
    )
    try:
        body = r.json()
        choice = body["choices"][0]
        content = choice["message"]["content"]
        finish = choice.get("finish_reason", "?")
        usage = body.get("usage", {})
        if content is None:
            marker = "NULL "
        elif not content.strip():
            marker = "EMPTY"
        else:
            marker = "OK   "
        ct = (str(content)[:60] + "...") if content and len(str(content)) > 60 else repr(content)
        print(f"  [{marker}] {entry['name']:22s} status={r.status_code} finish={finish:14s}"
              f" tokens={usage.get('completion_tokens','?'):>3}/{usage.get('total_tokens','?'):>4}"
              f" content={ct}")
    except Exception as e:
        print(f"  [ERR  ] {entry['name']:22s} status={r.status_code} parse_error={e} body={r.text[:120]}")
