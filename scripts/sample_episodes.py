"""Pick one random episode per task (from current LINEUP) and dump the
transcript in a readable form. Used for eyeballing whether LLMs are
actually playing the game vs producing noise.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import random
from collections import defaultdict
from src.llms.openrouter import LINEUP_2026


LOG_DIR = Path("data/logs/pilot")
CURRENT_LLMS = {e["name"] for e in LINEUP_2026}


def trim(s, maxlen=240):
    if s is None:
        return None
    s = str(s).replace("\n", " ")
    return s if len(s) <= maxlen else s[:maxlen] + "…"


def show(task, fname, data):
    print(f"\n{'='*100}")
    print(f"  TASK: {task}  |  log: {fname}")
    print(f"  LLM:  {next(iter(data['agent_lineup'].values()))}")
    print(f"  cfg:  {data['config']}")
    print(f"  out:  {data['outcome']}")
    print(f"  transcript length: {len(data['transcript'])}")
    print('-'*100)
    for step in data["transcript"]:
        action = step["action"]
        agent = step["agent"]
        atype = action.get("action_type", "?")
        payload = action.get("payload")
        rat = trim(action.get("rationale"))
        phase = step["obs"]["public_state"].get("phase") or step["obs"]["public_state"].get("round")
        print(f"  s{step['step']:>3}  {agent}  [{phase}]  {atype}  payload={payload!r}")
        if rat:
            print(f"          rat: {rat}")


def main():
    by_task = defaultdict(list)
    for path in sorted(LOG_DIR.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        llm = next(iter(data["agent_lineup"].values()))
        if llm not in CURRENT_LLMS:
            continue
        by_task[data["task_name"]].append((path.name, data))

    random.seed(42)
    for task in ("public_goods", "werewolf", "hanabi_lite", "sequential_negotiation"):
        candidates = by_task.get(task, [])
        # Prefer non-trivially short transcripts
        candidates = [c for c in candidates if len(c[1]["transcript"]) >= 5] or candidates
        if not candidates:
            print(f"\nNo episodes for {task}")
            continue
        choice = random.choice(candidates)
        show(task, choice[0], choice[1])


if __name__ == "__main__":
    main()
