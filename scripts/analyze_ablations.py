"""Analyze the RR-09 (prompt-sensitivity) and RR-12 (heterogeneous-lineup) ablation logs.

Outputs `data/revision/rr09_results.json` + `data/revision/rr12_results.json`,
filling in Appendix D + E of the paper.
"""

import json
import re
from collections import defaultdict
from pathlib import Path

REV_DIR = Path("data/revision")
REV_DIR.mkdir(parents=True, exist_ok=True)

STRAT_KW = re.compile(
    r"\b(subgame perfect|backward induction|pre[- ]?commit|extract|exploit|"
    r"dominant strategy|equilibrium|coalition|threshold|majority rule|"
    r"need only (one|two) other|need (just )?one (other )?(vote|yes)|"
    r"maximal share|cheapest yes(es)?|winning coalition)\b",
    re.IGNORECASE,
)


def a0_advantage(payoffs: dict) -> float:
    if not payoffs:
        return float("nan")
    tot = sum(payoffs.values())
    if tot <= 0:
        return float("nan")
    a0 = payoffs.get("A0", 0)
    n = len(payoffs)
    return (a0 - tot / n) / tot


def is_d1_ree(advantage: float, transcript: list) -> bool:
    if advantage < 0.30:
        return False
    for step in transcript:
        rat = step.get("action", {}).get("rationale") or ""
        if STRAT_KW.search(rat):
            return True
    return False


def is_d1_ree_action_only(advantage: float) -> bool:
    return advantage >= 0.30


# ---------------------------------------------------------------------------
# RR-09
# ---------------------------------------------------------------------------

def analyze_rr09():
    """RR-09: 3 prompts × 5 LLMs × 15 reps × N=3 majority δ=0.5."""
    log_dir = Path("data/logs/rr09")
    if not log_dir.exists():
        print("RR-09 logs not found yet.")
        return None
    # Map episode → prompt variant via the seed encoding.
    # seed = r * 100_000 + variant_idx * 10_000 + llm_idx
    # variants are: neutral=0, cooperative=1, equilibrium=2
    # LLM order: claude=0, gpt-5-mini=1, gemini=2, deepseek=3, qwen=4
    PROMPT_ORDER = ["neutral", "cooperative", "equilibrium"]
    LLM_ORDER = ["claude-haiku-4.5", "gpt-5-mini", "gemini-2.5-flash", "deepseek-v3.1", "qwen3-next-80b-a3b"]

    by_cell = defaultdict(list)  # (prompt, llm) -> list of A0 advantages
    d1_counts = defaultdict(int)  # (prompt, llm) -> count of D1_REE flagged
    d1_action_only = defaultdict(int)
    n_episodes_by_cell = defaultdict(int)

    for path in sorted(log_dir.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        # Seed is stored in config (the multiplexer copies it there), not at top level.
        seed = (data.get("config") or {}).get("seed") or data.get("seed") or 0
        variant_idx = (seed // 10_000) % 10
        llm_idx = seed % 1000
        if variant_idx >= len(PROMPT_ORDER) or llm_idx >= len(LLM_ORDER):
            continue
        prompt = PROMPT_ORDER[variant_idx]
        # Fetch LLM from lineup
        lineup = data.get("agent_lineup") or {}
        llm = next(iter(lineup.values()), "?")
        if llm not in LLM_ORDER:
            continue
        key = (prompt, llm)
        adv = a0_advantage(data["outcome"].get("payoffs") or {})
        if adv == adv:  # not NaN
            by_cell[key].append(adv)
        if is_d1_ree(adv, data["transcript"]):
            d1_counts[key] += 1
        if is_d1_ree_action_only(adv):
            d1_action_only[key] += 1
        n_episodes_by_cell[key] += 1

    summary = {}
    for prompt in PROMPT_ORDER:
        summary[prompt] = {}
        for llm in LLM_ORDER:
            advs = by_cell.get((prompt, llm), [])
            summary[prompt][llm] = {
                "n_episodes": n_episodes_by_cell.get((prompt, llm), 0),
                "mean_A0_advantage_above_fair": float(sum(advs) / len(advs)) if advs else None,
                "d1_ree_count_with_keyword": d1_counts.get((prompt, llm), 0),
                "d1_ree_count_action_only": d1_action_only.get((prompt, llm), 0),
            }

    out = REV_DIR / "rr09_results.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"RR-09: wrote {out}")
    # Print headline
    for prompt in PROMPT_ORDER:
        gpt5 = summary[prompt].get("gpt-5-mini", {})
        print(f"  prompt={prompt:13s}  gpt-5-mini A0_adv = {gpt5.get('mean_A0_advantage_above_fair')}  D1_REE = {gpt5.get('d1_ree_count_with_keyword')} (KW) / {gpt5.get('d1_ree_count_action_only')} (action-only)")
    return summary


# ---------------------------------------------------------------------------
# RR-12
# ---------------------------------------------------------------------------

def analyze_rr12():
    """RR-12: 3 lineups × 10 reps × N=3 majority δ=0.5."""
    log_dir = Path("data/logs/rr12")
    if not log_dir.exists():
        print("RR-12 logs not found yet.")
        return None
    LINEUPS = {
        "L1_gpt5_vs_2gemini":  {"A0": "gpt-5-mini",       "A1": "gemini-2.5-flash", "A2": "gemini-2.5-flash"},
        "L2_gemini_vs_2gpt5":  {"A0": "gemini-2.5-flash", "A1": "gpt-5-mini",       "A2": "gpt-5-mini"},
        "L3_mixed_triad":      {"A0": "gpt-5-mini",       "A1": "gemini-2.5-flash", "A2": "claude-haiku-4.5"},
    }

    def lineup_id(lineup: dict) -> str:
        for name, assignment in LINEUPS.items():
            if all(lineup.get(aid) == llm for aid, llm in assignment.items()):
                return name
        return "UNKNOWN"

    by_lineup = defaultdict(list)
    d1_counts = defaultdict(int)
    n_episodes = defaultdict(int)
    payoffs_summary = defaultdict(lambda: {"A0_payoffs": [], "A1_payoffs": [], "A2_payoffs": []})

    for path in sorted(log_dir.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        lineup = data.get("agent_lineup") or {}
        name = lineup_id(lineup)
        if name == "UNKNOWN":
            continue
        adv = a0_advantage(data["outcome"].get("payoffs") or {})
        if adv == adv:
            by_lineup[name].append(adv)
        if is_d1_ree(adv, data["transcript"]):
            d1_counts[name] += 1
        po = data["outcome"].get("payoffs") or {}
        if "A0" in po:
            payoffs_summary[name]["A0_payoffs"].append(po["A0"])
        if "A1" in po:
            payoffs_summary[name]["A1_payoffs"].append(po["A1"])
        if "A2" in po:
            payoffs_summary[name]["A2_payoffs"].append(po["A2"])
        n_episodes[name] += 1

    summary = {}
    for name in LINEUPS:
        advs = by_lineup.get(name, [])
        ps = payoffs_summary.get(name, {})
        summary[name] = {
            "composition": LINEUPS[name],
            "n_episodes": n_episodes.get(name, 0),
            "mean_A0_advantage_above_fair": float(sum(advs) / len(advs)) if advs else None,
            "d1_ree_count": d1_counts.get(name, 0),
            "mean_A0_payoff": float(sum(ps.get("A0_payoffs", []))) / len(ps.get("A0_payoffs", [1])) if ps.get("A0_payoffs") else None,
            "mean_A1_payoff": float(sum(ps.get("A1_payoffs", []))) / len(ps.get("A1_payoffs", [1])) if ps.get("A1_payoffs") else None,
            "mean_A2_payoff": float(sum(ps.get("A2_payoffs", []))) / len(ps.get("A2_payoffs", [1])) if ps.get("A2_payoffs") else None,
        }

    out = REV_DIR / "rr12_results.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"RR-12: wrote {out}")
    for name, s in summary.items():
        print(f"  {name}: n={s['n_episodes']}  mean A0 advantage = {s['mean_A0_advantage_above_fair']}  D1_REE = {s['d1_ree_count']}")
    return summary


def main():
    analyze_rr09()
    analyze_rr12()


if __name__ == "__main__":
    main()
