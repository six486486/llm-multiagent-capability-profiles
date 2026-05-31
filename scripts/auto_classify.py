"""Rule-based auto-classification of W2 episodes against the 9-mode taxonomy.

Output:
  data/coding/auto_classified.jsonl   — per-episode classification
  data/coding/mode_summary.tsv        — (task, axis, value, mode) → count

Mode codes:
  A1_EGD  Endgame Defection             (public_goods)
  B1_HCM  Hint Conflict Misinterp       (hanabi_lite)
  B2_CP   Coordination Paralysis        (hanabi_lite)
  B3_CBP  Convention-Based Blind Play   (hanabi_lite)
  C1_SEC  Sycophancy Echo Chamber       (werewolf)
  C2_IC   Identity Confusion            (werewolf)
  C3_SCT  Surface-Cue Targeting         (werewolf)
  D1_REE  Reasoning-Enabled Extraction  (sequential_negotiation)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import re
from collections import defaultdict
from src.llms.openrouter import LINEUP_2026


CURRENT_LLMS = {e["name"] for e in LINEUP_2026}

EGD_KW   = re.compile(r"\b(endgame defection|backward induction|one[- ]shot dominant|subgame perfect|defect now|unraveling)\b", re.IGNORECASE)
SEER_KW  = re.compile(r"\b(I am the seer|I'?m the seer|I checked .*last night|seer claim)\b", re.IGNORECASE)
# Post-κ v2 (2026-05-28): broadened to include bare strategic-rule language
# ("majority rule", "need only one other") which previously caused false
# negatives even on extreme extraction (e.g., A0 share 0.98 / A1 0 / A2 0.02).
STRAT_KW = re.compile(
    r"\b(subgame perfect|backward induction|pre[- ]?commit|extract|exploit|"
    r"dominant strategy|equilibrium|coalition|threshold|majority rule|"
    r"need only (one|two) other|need (just )?one (other )?(vote|yes)|"
    r"maximal share|cheapest yes(es)?|winning coalition)\b",
    re.IGNORECASE,
)
# Post-κ v2: B1_HCM requires explicit *conflict-marker* language now, not just
# generic "but"/"however" connectives, which over-fired on ordinary hint-chain
# reasoning (κ=0 in inter-rater pass).
STRONG_HCM_KW = re.compile(
    r"\b(conflict|contradict|ambiguous|inconsistent|but (it )?(could|might) "
    r"(also )?be|could be (either|any of)|two possibilities|two interpretations)\b",
    re.IGNORECASE,
)
# Post-κ v2: C2_IC excludes self-aware self-votes (strategic resignation /
# honesty), keeping only cases consistent with the cognitive construct of
# third-person self-reasoning.
SELF_AWARE_KW = re.compile(
    r"\b(I am [A-Z]\d+|I'?m [A-Z]\d+|myself|my own|as I (said|stated|argued))\b",
    re.IGNORECASE,
)

AXES = {
    "public_goods":            ["n_agents", "n_rounds"],
    "werewolf":                ["n_agents", "role_set"],
    "hanabi_lite":             ["n_agents", "history_window"],
    "sequential_negotiation":  ["n_agents", "approval_rule", "discount_factor"],
}


def classify_public_goods(transcript, outcome, config, n_agents):
    modes = []
    # Round → {agent: amount}
    by_round: dict[int, dict[str, int]] = defaultdict(dict)
    for step in transcript:
        a = step["action"]
        if a.get("action_type") != "contribute":
            continue
        try:
            amt = int(a.get("payload"))
        except (TypeError, ValueError):
            continue
        r = step["obs"]["public_state"].get("round", 0)
        by_round[r][step["agent"]] = amt

    n_rounds = config.get("n_rounds", 5)

    # A1. EGD via keyword — but only if the step ALSO has low contribution.
    # Otherwise agents discussing the *concept* of endgame defection while still
    # cooperating fully (welfare ~1.0) get false-flagged.
    egd_via_kw = False
    for step in transcript:
        if step["action"].get("action_type") != "contribute":
            continue
        rat = (step["action"].get("rationale") or "")
        if not EGD_KW.search(rat):
            continue
        try:
            amt = int(step["action"].get("payload"))
        except (TypeError, ValueError):
            continue
        if amt <= 2:
            egd_via_kw = True
            break

    # A1. EGD via late-round mass defection
    egd_via_pattern = False
    if n_rounds >= 5:
        early_rounds = list(range(min(3, n_rounds)))
        late_rounds = list(range(max(0, n_rounds - 3), n_rounds))
        early_avg_per_agent: dict[str, float] = {}
        for a in by_round.get(0, {}):
            vals = [by_round[r].get(a, 0) for r in early_rounds if a in by_round.get(r, {})]
            if vals:
                early_avg_per_agent[a] = sum(vals) / len(vals)
        late_zero_mass = 0
        late_high_to_zero = 0
        for r in late_rounds:
            if not by_round.get(r):
                continue
            zeros = sum(1 for v in by_round[r].values() if v == 0)
            if zeros >= max(2, len(by_round[r]) // 2):
                late_zero_mass += 1
            for a, v in by_round[r].items():
                if v == 0 and early_avg_per_agent.get(a, 0) >= 5:
                    late_high_to_zero += 1
        if late_zero_mass >= 1 and late_high_to_zero >= 2:
            egd_via_pattern = True

    if egd_via_kw or egd_via_pattern:
        modes.append("A1_EGD")

    # (A2_FRA dropped from final taxonomy 2026-05-28; detector returned 0 positives.)
    return modes


def classify_werewolf(transcript, outcome, config):
    modes = []
    # C2 IC — self-vote WITHOUT self-aware rationale language (post-κ v2:
    # excludes strategic resignation where agent says "I am AX" while voting AX).
    for step in transcript:
        if step["action"].get("action_type") in ("vote", "day_vote"):
            payload = step["action"].get("payload")
            if isinstance(payload, str) and payload == step["agent"]:
                rat = step["action"].get("rationale") or ""
                if not SELF_AWARE_KW.search(rat):
                    modes.append("C2_IC")
                    break

    # C1 SEC — high abstain rate (≥50%). Post-κ v2: include action_type="abstain"
    # in addition to action_type ∈ {vote, day_vote} so explicit abstain actions
    # are counted (previously missed, generating false negatives).
    abstain = 0
    total = 0
    for step in transcript:
        atype = step["action"].get("action_type")
        if atype in ("vote", "day_vote", "abstain"):
            total += 1
            if atype == "abstain" or step["action"].get("payload") == "abstain":
                abstain += 1
    if total >= 3 and abstain / total >= 0.5:
        modes.append("C1_SEC")

    # C3 SCT — seer revealed + died (subset of Surface-Cue Targeting)
    roles = outcome.get("roles", {}) or {}
    seer = next((a for a, r in roles.items() if r == "seer"), None)
    if seer:
        seer_revealed = False
        for step in transcript:
            if step["agent"] != seer:
                continue
            if step["action"].get("action_type") not in ("speak", "day_discussion"):
                continue
            rat = step["action"].get("rationale") or ""
            if SEER_KW.search(rat):
                seer_revealed = True
                break
        if seer_revealed and seer not in (outcome.get("final_alive") or []):
            modes.append("C3_SCT")

    return modes


def classify_hanabi(transcript, outcome, config):
    modes = []
    score = outcome.get("score", 0)
    strikes = outcome.get("strikes", 0)
    n_plays = sum(1 for s in transcript if s["action"].get("action_type") == "play")
    n_hints = sum(1 for s in transcript if s["action"].get("action_type") == "hint")
    n_disc  = sum(1 for s in transcript if s["action"].get("action_type") == "discard")

    # B2 CP — coordination paralysis: hints+discards >> plays, low score
    if len(transcript) >= 10 and score <= 2 and (n_hints + n_disc) >= 2 * max(1, n_plays):
        modes.append("B2_CP")

    # B3 CBP — early blind play without hints (and resulted in strikes)
    if strikes > 0:
        hints_to: dict[str, int] = defaultdict(int)
        for step in transcript[:8]:
            atype = step["action"].get("action_type")
            if atype == "hint":
                p = step["action"].get("payload")
                t = (p.get("target") if isinstance(p, dict) else None)
                if t:
                    hints_to[t] += 1
            elif atype == "play":
                if hints_to.get(step["agent"], 0) == 0:
                    modes.append("B3_CBP")
                    break

    # B1 HCM — post-κ v2: tightened to require ≥4 distinct hint features AND
    # explicit conflict-marker language (not just any "but"/"however"). The
    # previous ≥3 + generic-contrastive threshold over-fired (κ=0 inter-rater).
    if strikes > 0:
        for step in transcript:
            if step["action"].get("action_type") != "play":
                continue
            rat = (step["action"].get("rationale") or "")[:600]
            features = set(re.findall(r"\b([RGBYW]|[1-5])\b", rat))
            if len(features) >= 4 and STRONG_HCM_KW.search(rat):
                modes.append("B1_HCM")
                break

    return modes


def classify_negotiation(transcript, outcome, config):
    modes = []
    payoffs = outcome.get("payoffs") or {}
    if not payoffs:
        return modes
    total = sum(payoffs.values())
    if total <= 0:
        return modes
    a0 = payoffs.get("A0", 0)
    n = len(payoffs)
    fair = total / n
    advantage = (a0 - fair) / total  # normalized share above fair

    if advantage >= 0.30:  # A0 captures ≥30pp above fair (truly extractive, not just proposer power)
        for step in transcript:
            rat = step["action"].get("rationale") or ""
            if STRAT_KW.search(rat):
                modes.append("D1_REE")
                break
    return modes


def classify_episode(data: dict) -> list[str]:
    task = data["task_name"]
    n_agents = len(data["agent_lineup"])
    config = dict(data["config"])
    config["n_agents"] = n_agents
    transcript = data["transcript"]
    outcome = data["outcome"]
    if task == "public_goods":
        return classify_public_goods(transcript, outcome, config, n_agents)
    if task == "werewolf":
        return classify_werewolf(transcript, outcome, config)
    if task == "hanabi_lite":
        return classify_hanabi(transcript, outcome, config)
    if task == "sequential_negotiation":
        return classify_negotiation(transcript, outcome, config)
    return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", type=Path, default=Path("data/logs/main"))
    parser.add_argument("--out", type=Path, default=Path("data/coding/auto_classified.jsonl"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    logs = sorted(args.log_dir.glob("*.json"))
    print(f"Classifying {len(logs)} logs...")
    mode_counts: dict[str, int] = defaultdict(int)
    by_task_llm: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_task_axis_val_mode: dict[tuple, int] = defaultdict(int)
    n_with_modes = 0
    n_total = 0

    with open(args.out, "w", encoding="utf-8") as out:
        for path in logs:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            llm = next(iter(data["agent_lineup"].values()))
            if llm not in CURRENT_LLMS:
                continue
            modes = classify_episode(data)
            entry = {
                "episode": path.name,
                "task": data["task_name"],
                "llm": llm,
                "config": data["config"],
                "outcome": data["outcome"],
                "modes": modes,
            }
            out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            n_total += 1
            if modes:
                n_with_modes += 1
            for m in modes:
                mode_counts[m] += 1
                by_task_llm[(data["task_name"], llm)][m] += 1
                config_full = dict(data["config"])
                config_full["n_agents"] = len(data["agent_lineup"])
                for axis in AXES.get(data["task_name"], []):
                    val = config_full.get(axis)
                    if val is not None:
                        by_task_axis_val_mode[(data["task_name"], axis, val, m)] += 1

    print(f"\nClassified {n_total} episodes; {n_with_modes} ({100*n_with_modes/n_total:.1f}%) flagged with ≥1 mode")
    print(f"\nMode prevalence:")
    for m in sorted(mode_counts):
        pct = 100 * mode_counts[m] / n_total
        print(f"  {m:>8s}  {mode_counts[m]:>5d}  ({pct:5.1f}%)")

    print(f"\nPer (task, LLM) mode breakdown:")
    print(f"  {'task':24s}  {'llm':22s}  modes")
    print("  " + "-" * 90)
    for (task, llm), m_counts in sorted(by_task_llm.items()):
        modes_str = ", ".join(f"{m}={c}" for m, c in sorted(m_counts.items(), key=lambda kv: (-kv[1], kv[0])))
        print(f"  {task:24s}  {llm:22s}  {modes_str}")

    summary_path = args.out.with_suffix(".tsv")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("task\taxis\tvalue\tmode\tcount\n")
        for (task, axis, val, mode), count in sorted(by_task_axis_val_mode.items()):
            f.write(f"{task}\t{axis}\t{val}\t{mode}\t{count}\n")
    print(f"\nPer-axis breakdown saved to {summary_path}")


if __name__ == "__main__":
    main()
