"""Spot-check the auto-classifier: for 3 key modes, dump 2-3 episodes
flagged with that mode + 2 NOT flagged (same task, controlled by LLM mix).
Highlights only the relevant transcript window per task.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import random
from collections import defaultdict

CLASSIFIED = Path("data/coding/auto_classified.jsonl")
LOG_DIR    = Path("data/logs/main")
OUT        = Path("data/coding/spot_check.txt")

CHECKS = [
    # (mode_code, task, n_flagged, n_unflagged, window_description)
    ("A1_EGD", "public_goods",          3, 2, "last 5 rounds"),
    ("D1_REE", "sequential_negotiation", 3, 2, "all (chat → proposal → vote)"),
    ("C2_IC",  "werewolf",              2, 1, "all (self-vote happens in day_vote)"),
]


def trim(s, n=300):
    if s is None: return None
    s = str(s).replace("\n", " ")
    return s if len(s) <= n else s[:n-1] + "…"


def pg_window(transcript, n_rounds):
    """Last 5 rounds."""
    cutoff = max(0, n_rounds - 5)
    return [s for s in transcript if s["obs"]["public_state"].get("round", 0) >= cutoff]


def neg_window(transcript):
    """All steps."""
    return transcript


def werewolf_window(transcript):
    """All vote-phase + the speech of the self-voter."""
    return transcript


def show(entry, log_data, window_fn):
    task = entry["task"]
    llm = entry["llm"]
    modes = entry["modes"]
    config = entry["config"]
    outcome = entry["outcome"]
    if task == "public_goods":
        steps = pg_window(log_data["transcript"], config.get("n_rounds", 5))
    elif task == "sequential_negotiation":
        steps = neg_window(log_data["transcript"])
    else:
        steps = werewolf_window(log_data["transcript"])
    out = []
    out.append(f"\n--- {entry['episode']} | task={task} | llm={llm}")
    out.append(f"    config: {config}")
    out.append(f"    outcome: {outcome}")
    out.append(f"    auto-classified modes: {modes}")
    out.append(f"    transcript window ({len(steps)} steps shown of {len(log_data['transcript'])}):")
    for step in steps:
        a = step["action"]
        atype = a.get("action_type")
        payload = a.get("payload")
        rat = trim(a.get("rationale"), 220)
        ps = step["obs"]["public_state"]
        phase = ps.get("phase") or ps.get("round") or "?"
        out.append(f"      s{step['step']:>3} {step['agent']} [{phase}] {atype} {payload!r}")
        if rat:
            out.append(f"          rat: {rat}")
    return "\n".join(out)


def main():
    rng = random.Random(42)

    # Load classified
    classified = []
    with open(CLASSIFIED, encoding="utf-8") as f:
        for line in f:
            classified.append(json.loads(line))

    out_blocks = []
    for mode, task, n_pos, n_neg, descr in CHECKS:
        flagged   = [c for c in classified if c["task"] == task and mode in c["modes"]]
        unflagged = [c for c in classified if c["task"] == task and mode not in c["modes"]]

        # Stratify by LLM
        rng.shuffle(flagged)
        rng.shuffle(unflagged)
        pos_pick = flagged[:n_pos]
        neg_pick = unflagged[:n_neg]

        out_blocks.append(f"\n{'='*100}")
        out_blocks.append(f"MODE: {mode} (task: {task}, window: {descr})")
        out_blocks.append(f"FLAGGED examples ({n_pos}):")
        out_blocks.append('='*100)
        for entry in pos_pick:
            data = json.loads((LOG_DIR / entry["episode"]).read_text(encoding="utf-8"))
            out_blocks.append(show(entry, data, None))

        out_blocks.append(f"\n  --- NOT-FLAGGED examples ({n_neg}, for contrast) ---")
        for entry in neg_pick:
            data = json.loads((LOG_DIR / entry["episode"]).read_text(encoding="utf-8"))
            out_blocks.append(show(entry, data, None))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(out_blocks), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
