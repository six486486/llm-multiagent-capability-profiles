"""Verify LINEUP_2026 model IDs against the live OpenRouter catalog.

Run from D:\\Work\\project_1\\ (conda env llm-agent):
    python scripts/verify_lineup.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests
from src.llms.openrouter import LINEUP_2026


KEYWORD_HINTS: dict[str, list[str]] = {
    "anthropic/claude-haiku-4.5":               ["haiku", "4.5", "4-5"],
    "openai/gpt-5-mini":                         ["gpt-5", "gpt5", "mini"],
    "google/gemini-2.5-flash":                   ["gemini", "2.5", "flash"],
    "deepseek/deepseek-chat-v3.1":               ["deepseek", "v3", "chat", "3.1"],
    "qwen/qwen3-next-80b-a3b-instruct":          ["qwen3", "qwen-3", "80b", "a3b", "instruct"],
}


def main() -> None:
    resp = requests.get("https://openrouter.ai/api/v1/models", timeout=30)
    resp.raise_for_status()
    data = resp.json()
    all_ids = sorted(m["id"] for m in data.get("data", []))
    by_vendor: dict[str, list[str]] = {}
    for i in all_ids:
        by_vendor.setdefault(i.split("/")[0], []).append(i)

    print(f"OpenRouter currently lists {len(all_ids)} models.\n")
    print("Verifying LINEUP_2026:")
    print("=" * 70)

    suggestions: list[tuple[str, str]] = []
    all_match = True
    for entry in LINEUP_2026:
        target = entry["id"]
        vendor = target.split("/")[0]
        keywords = KEYWORD_HINTS.get(target, [])
        if target in all_ids:
            print(f"  [OK]    {target}")
            continue
        all_match = False
        vendor_models = by_vendor.get(vendor, [])
        scored: list[tuple[int, str]] = []
        for vid in vendor_models:
            vid_low = vid.lower()
            score = sum(1 for k in keywords if k.lower() in vid_low)
            if score > 0:
                scored.append((score, vid))
        scored.sort(key=lambda t: (-t[0], t[1]))
        print(f"  [MISS]  {target}")
        if scored:
            print(f"          Top candidates under `{vendor}/`:")
            for score, vid in scored[:6]:
                print(f"            * {vid}  (kw_hits={score})")
            suggestions.append((target, scored[0][1]))
        else:
            print(f"          No `{vendor}/` models matched any keyword. First 10 listed:")
            for vid in vendor_models[:10]:
                print(f"            * {vid}")
    print("=" * 70)
    if all_match:
        print("\nAll 5 IDs valid as-is. LINEUP_2026 needs no change.")
    else:
        print("\nSuggested patches (highest-scoring per row):")
        for orig, suggested in suggestions:
            print(f"  {orig}")
            print(f"    -> {suggested}")
        print("\nReview manually and update src/llms/openrouter.py LINEUP_2026 as needed.")


if __name__ == "__main__":
    main()
