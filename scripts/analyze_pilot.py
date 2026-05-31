"""Aggregate results: per-task × per-LLM outcomes + INVALID-action rate.

Default reads from data/logs/main (W2). Pass --log-dir to switch.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
from collections import defaultdict
from src.llms.openrouter import LINEUP_2026


CURRENT_LLMS = {e["name"] for e in LINEUP_2026}


def task_metric(task: str, outcomes: list[dict]) -> tuple[str, float]:
    if task == "public_goods":
        return ("social_welfare", sum(o["social_welfare"] for o in outcomes) / len(outcomes))
    if task == "werewolf":
        wins = [o["winner"] for o in outcomes]
        return ("villager_win_rate", wins.count("villagers") / len(wins))
    if task == "hanabi_lite":
        scores = [o["score"] for o in outcomes]
        return (f"avg_score (max {outcomes[0]['max_score']})", sum(scores) / len(scores))
    if task == "sequential_negotiation":
        return ("agreement_rate", sum(1 for o in outcomes if o["agreement"]) / len(outcomes))
    return ("?", 0.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", type=Path, default=Path("data/logs/main"))
    args = parser.parse_args()
    logs = sorted(args.log_dir.glob("*.json"))
    print(f"Reading {len(logs)} log files from {args.log_dir}; filter to LINEUP_2026: {sorted(CURRENT_LLMS)}")

    by_task_llm: dict[tuple[str, str], list[dict]] = defaultdict(list)
    invalid_actions = 0
    total_actions = 0
    invalid_by_llm: dict[str, int] = defaultdict(int)
    actions_by_llm: dict[str, int] = defaultdict(int)
    steps_by_task_llm: dict[tuple[str, str], list[int]] = defaultdict(list)

    n_used = 0
    for path in logs:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        task = data["task_name"]
        llm = next(iter(data["agent_lineup"].values()))
        if llm not in CURRENT_LLMS:
            continue
        n_used += 1
        by_task_llm[(task, llm)].append(data["outcome"])
        steps_by_task_llm[(task, llm)].append(len(data["transcript"]))
        for step in data["transcript"]:
            total_actions += 1
            actions_by_llm[llm] += 1
            if step.get("action", {}).get("action_type") == "INVALID":
                invalid_actions += 1
                invalid_by_llm[llm] += 1

    print(f"Using {n_used} of {len(logs)} logs (stale lineups skipped)")
    print(f"\nTotal LLM calls (transcript entries): {total_actions}")
    print(f"INVALID actions: {invalid_actions}  ({100*invalid_actions/total_actions:.2f}%)")
    print(f"\nINVALID rate per LLM:")
    for llm in sorted(actions_by_llm):
        n_inv = invalid_by_llm.get(llm, 0)
        n_tot = actions_by_llm[llm]
        print(f"  {llm:24s} {n_inv:>4d} / {n_tot:>5d}  ({100*n_inv/n_tot:5.2f}%)")

    print(f"\n{'Task':24s} {'LLM':24s} {'n':>3s}  {'avg_steps':>9s}  metric")
    print("-" * 92)
    for (task, llm), outcomes in sorted(by_task_llm.items()):
        metric_name, metric_val = task_metric(task, outcomes)
        avg_steps = sum(steps_by_task_llm[(task, llm)]) / len(outcomes)
        print(f"{task:24s} {llm:24s} {len(outcomes):>3d}  {avg_steps:>9.1f}  {metric_name}={metric_val:.3f}")


if __name__ == "__main__":
    main()
