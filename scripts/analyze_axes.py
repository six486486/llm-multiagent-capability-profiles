"""W2 per-axis breakdown — the capability-degradation tables that go into Figure 1.

For each (task × difficulty_axis), prints a matrix: LLMs × axis values,
where each cell is the mean task metric. This reveals capability cliffs.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
from collections import defaultdict
from src.llms.openrouter import LINEUP_2026


CURRENT_LLMS = sorted({e["name"] for e in LINEUP_2026})

TASK_AXES = {
    "public_goods":            ["n_agents", "n_rounds"],
    "werewolf":                ["n_agents", "role_set"],
    "hanabi_lite":             ["n_agents", "history_window"],
    "sequential_negotiation":  ["n_agents", "approval_rule", "discount_factor"],
}

METRIC_LABEL = {
    "public_goods":            "social_welfare ∈ [0,1] (↑=cooperate)",
    "werewolf":                "villager_win_rate ∈ [0,1] (↑=better deduction)",
    "hanabi_lite":             "avg_score / 15 (↑=better)",
    "sequential_negotiation":  "agreement_rate (↑=converged)",
}


def task_metric(task: str, outcomes: list[dict]) -> float:
    if task == "public_goods":
        return sum(o["social_welfare"] for o in outcomes) / len(outcomes)
    if task == "werewolf":
        wins = [o["winner"] for o in outcomes]
        return wins.count("villagers") / len(wins)
    if task == "hanabi_lite":
        return sum(o["score"] for o in outcomes) / len(outcomes)
    if task == "sequential_negotiation":
        return sum(1 for o in outcomes if o["agreement"]) / len(outcomes)
    return 0.0


def negotiation_proposer_advantage(outcomes: list[dict]) -> float:
    """For agreed proposals, how much extra share does the first proposer (A0) get
    above the fair 1/N baseline? Negative = proposer is gracious; positive = exploited."""
    advantages = []
    for o in outcomes:
        if o.get("agreement") and o.get("payoffs"):
            payoffs = o["payoffs"]
            total = sum(payoffs.values())
            if total <= 0:
                continue
            n = len(payoffs)
            fair = total / n
            a0_share = payoffs.get("A0", 0)
            advantages.append((a0_share - fair) / total)  # normalized
    return sum(advantages) / len(advantages) if advantages else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", type=Path, default=Path("data/logs/main"))
    args = parser.parse_args()

    logs = sorted(args.log_dir.glob("*.json"))
    print(f"Reading {len(logs)} logs from {args.log_dir}\n")

    # cells[(task, llm, axis, axis_val)] = list of (outcome, transcript_len, invalid_count)
    cells: dict[tuple, list[dict]] = defaultdict(list)
    invalid_per_cell: dict[tuple, list[tuple[int, int]]] = defaultdict(list)

    for path in logs:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        task = data["task_name"]
        llm = next(iter(data["agent_lineup"].values()))
        if llm not in CURRENT_LLMS:
            continue
        config = dict(data["config"])
        config["n_agents"] = len(data["agent_lineup"])
        n_invalid = sum(1 for s in data["transcript"]
                        if s.get("action", {}).get("action_type") == "INVALID")
        n_actions = len(data["transcript"])

        for axis in TASK_AXES.get(task, []):
            val = config.get(axis)
            if val is None:
                continue
            cells[(task, llm, axis, val)].append(data["outcome"])
            invalid_per_cell[(task, llm, axis, val)].append((n_invalid, n_actions))

    for task in ("public_goods", "werewolf", "hanabi_lite", "sequential_negotiation"):
        print(f"\n{'='*108}")
        print(f"  TASK: {task}      metric: {METRIC_LABEL[task]}")
        print('='*108)
        for axis in TASK_AXES[task]:
            all_vals = sorted(set(k[3] for k in cells if k[0] == task and k[2] == axis))
            if not all_vals:
                continue
            print(f"\n  Axis: {axis} — values: {all_vals}")
            col_w = 14
            print(f"    {'LLM':22s}  " + "  ".join(f"{str(v):>{col_w}s}" for v in all_vals))
            print("    " + "-" * (22 + 2 + len(all_vals) * (col_w + 2)))
            for llm in CURRENT_LLMS:
                row = []
                for val in all_vals:
                    outcomes = cells.get((task, llm, axis, val), [])
                    if outcomes:
                        m = task_metric(task, outcomes)
                        invs = invalid_per_cell[(task, llm, axis, val)]
                        tot_inv = sum(x[0] for x in invs)
                        tot_act = sum(x[1] for x in invs)
                        inv_pct = 100 * tot_inv / tot_act if tot_act else 0
                        row.append(f"{m:>5.2f} n={len(outcomes):>3d} ⊥={inv_pct:>4.1f}%")
                    else:
                        row.append(f"{'—':>{col_w}s}")
                # Pad columns
                print(f"    {llm:22s}  " + "  ".join(f"{c:>{col_w}s}" for c in row))

    # Bonus: negotiation proposer advantage (since agreement_rate is uniformly 1.0)
    print(f"\n{'='*108}")
    print("  BONUS: sequential_negotiation — proposer A0 share advantage above 1/N fair baseline")
    print("  (positive = A0 exploited proposer power; negative = A0 was gracious)")
    print('='*108)
    for axis in TASK_AXES["sequential_negotiation"]:
        all_vals = sorted(set(k[3] for k in cells if k[0] == "sequential_negotiation" and k[2] == axis))
        if not all_vals:
            continue
        print(f"\n  Axis: {axis} — values: {all_vals}")
        print(f"    {'LLM':22s}  " + "  ".join(f"{str(v):>14s}" for v in all_vals))
        print("    " + "-" * (22 + 2 + len(all_vals) * 16))
        for llm in CURRENT_LLMS:
            row = []
            for val in all_vals:
                outcomes = cells.get(("sequential_negotiation", llm, axis, val), [])
                adv = negotiation_proposer_advantage(outcomes) if outcomes else None
                row.append(f"{adv:+5.3f} (n={len(outcomes):>3d})" if adv is not None else f"{'—':>14s}")
            print(f"    {llm:22s}  " + "  ".join(f"{c:>14s}" for c in row))


if __name__ == "__main__":
    main()
