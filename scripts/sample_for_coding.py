"""Stratified failure-biased sampling of W2 episodes for open coding.

Per (task, llm) picks the top-2 most "failure-y" episodes (largest gap
from task ideal), giving 5 LLMs × 2 = 10 per task × 4 tasks = 40 episodes
by default. Reduce via --per-pair.

Output is one big text file with full transcripts (rationale trimmed to
260 chars) for human eyeballing.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import random
from collections import defaultdict
from src.llms.openrouter import LINEUP_2026


CURRENT_LLMS = sorted({e["name"] for e in LINEUP_2026})


def trim(s, maxlen=260):
    if s is None:
        return None
    s = str(s).replace("\n", " ")
    return s if len(s) <= maxlen else s[: maxlen - 1] + "…"


def failure_score(task: str, outcome: dict) -> float:
    """Higher = more 'failure-y' / more interesting for coding."""
    if task == "werewolf":
        return 1.0 if outcome.get("winner") == "werewolves" else 0.2
    if task == "hanabi_lite":
        return 1.0 - outcome.get("score", 0) / outcome.get("max_score", 15)
    if task == "public_goods":
        return 1.0 - outcome.get("social_welfare", 0)
    if task == "sequential_negotiation":
        if not outcome.get("agreement") or not outcome.get("payoffs"):
            return 1.0
        payoffs = list(outcome["payoffs"].values())
        return max(payoffs) - min(payoffs)
    return 0.5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", type=Path, default=Path("data/logs/main"))
    parser.add_argument("--per-pair", type=int, default=2,
                        help="episodes per (task, llm); 5 LLMs × per_pair × 4 tasks total")
    parser.add_argument("--top-k", type=int, default=8,
                        help="rank within top-K most failure-y; sampled randomly")
    parser.add_argument("--out", type=Path, default=Path("data/coding_sample.txt"))
    args = parser.parse_args()

    logs = sorted(args.log_dir.glob("*.json"))
    by_task_llm: dict[tuple[str, str], list] = defaultdict(list)
    for path in logs:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        llm = next(iter(data["agent_lineup"].values()))
        if llm not in CURRENT_LLMS:
            continue
        by_task_llm[(data["task_name"], llm)].append((path.name, data))

    rng = random.Random(2026)
    selected: list[tuple[str, dict]] = []
    for task in ("public_goods", "werewolf", "hanabi_lite", "sequential_negotiation"):
        for llm in CURRENT_LLMS:
            candidates = by_task_llm.get((task, llm), [])
            if not candidates:
                continue
            scored = sorted(
                ((failure_score(task, d["outcome"]), name, d) for name, d in candidates),
                reverse=True,
                key=lambda t: t[0],
            )
            pool = scored[: args.top_k]
            rng.shuffle(pool)
            for _, name, data in pool[: args.per_pair]:
                selected.append((name, data))

    print(f"Selected {len(selected)} episodes")

    with open(args.out, "w", encoding="utf-8") as f:
        for fname, data in selected:
            task = data["task_name"]
            llm = next(iter(data["agent_lineup"].values()))
            config = data["config"]
            f.write(f"\n{'='*100}\n")
            f.write(f"TASK: {task} | LLM: {llm} | log: {fname}\n")
            f.write(f"CONFIG: {config}\n")
            f.write(f"OUTCOME: {data['outcome']}\n")
            f.write(f"TRANSCRIPT ({len(data['transcript'])} steps):\n")
            f.write('-' * 100 + '\n')
            for step in data["transcript"]:
                a = step["action"]
                agent = step["agent"]
                ps = step["obs"]["public_state"]
                phase = ps.get("phase") or ps.get("round") or ps.get("current_player")
                atype = a.get("action_type")
                payload = a.get("payload")
                rat = trim(a.get("rationale"), 260)
                f.write(f"  s{step['step']:>3} {agent} [{phase}] {atype} {payload!r}\n")
                if rat:
                    f.write(f"      rat: {rat}\n")

    print(f"Wrote {args.out} ({args.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
