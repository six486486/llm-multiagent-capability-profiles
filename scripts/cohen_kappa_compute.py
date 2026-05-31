"""Compute Cohen's κ per mode between auto-classifier and human-labeled CSV.

Reads:
  data/coding/auto_classified.jsonl
  data/coding/kappa_labels.csv   (user-completed)

Outputs per-mode Cohen's κ + overall agreement statistics.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import csv
import json
from collections import defaultdict

CLASSIFIED = Path("data/coding/auto_classified.jsonl")
LABELS     = Path("data/coding/kappa_labels.csv")

MODES = ["A1_EGD", "B1_HCM", "B2_CP", "B3_CBP", "C1_SEC", "C2_IC", "C3_SCT", "D1_REE"]


def cohen_kappa(y1: list[int], y2: list[int]) -> tuple[float, dict]:
    """Cohen's κ for two binary raters; returns (κ, contingency)."""
    assert len(y1) == len(y2)
    n = len(y1)
    if n == 0:
        return float("nan"), {}
    a = sum(1 for x, y in zip(y1, y2) if x == 1 and y == 1)
    b = sum(1 for x, y in zip(y1, y2) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(y1, y2) if x == 0 and y == 1)
    d = sum(1 for x, y in zip(y1, y2) if x == 0 and y == 0)
    p_o = (a + d) / n
    p_y1_yes = (a + b) / n
    p_y2_yes = (a + c) / n
    p_e = p_y1_yes * p_y2_yes + (1 - p_y1_yes) * (1 - p_y2_yes)
    kappa = (p_o - p_e) / (1 - p_e) if (1 - p_e) > 0 else float("nan")
    return kappa, {"both_yes": a, "auto_only": b, "human_only": c, "both_no": d,
                   "n": n, "p_o": p_o, "p_e": p_e}


def interpret(k: float) -> str:
    if k != k:  # NaN
        return "undefined (perfect agreement on either yes or no)"
    if k < 0.0:  return "poor (worse than chance)"
    if k < 0.20: return "slight"
    if k < 0.40: return "fair"
    if k < 0.60: return "moderate"
    if k < 0.80: return "substantial"
    return "almost perfect"


def main():
    # Load auto labels
    auto = {}
    with open(CLASSIFIED, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            auto[r["episode"]] = set(r["modes"])

    # Load human labels
    human = {}
    with open(LABELS, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ep = row["episode_id"]
            human[ep] = {m: int(row[m]) if row[m].strip() else 0 for m in MODES}

    eps = list(human.keys())
    n_missing = sum(1 for ep in eps if not any(human[ep].values()) and ep not in auto)
    print(f"Episodes in label sheet: {len(eps)}")
    n_unfilled = sum(1 for ep in eps for m in MODES
                     if str(human[ep][m]) not in ("0", "1"))
    print(f"  Unfilled cells: {n_unfilled}")
    print()

    # Per-mode κ
    print(f"{'Mode':10s} {'κ':>7s}  {'p_o':>6s} {'p_e':>6s}  "
          f"{'a':>3s} {'b':>3s} {'c':>3s} {'d':>3s}  Interpretation")
    print("-" * 80)
    kappas = []
    for m in MODES:
        y_auto = [int(m in auto.get(ep, set())) for ep in eps]
        y_hum  = [human[ep][m] for ep in eps]
        k, c = cohen_kappa(y_auto, y_hum)
        if k == k:
            kappas.append(k)
        a, b, cc, d = c["both_yes"], c["auto_only"], c["human_only"], c["both_no"]
        print(f"{m:10s} {k:>7.3f}  {c['p_o']:>6.3f} {c['p_e']:>6.3f}  "
              f"{a:>3d} {b:>3d} {cc:>3d} {d:>3d}  {interpret(k)}")

    if kappas:
        print(f"\nMean κ across modes (with valid κ): {sum(kappas)/len(kappas):.3f}")
        print(f"Min κ:   {min(kappas):.3f}")
        print(f"Max κ:   {max(kappas):.3f}")

    print("\nLegend:")
    print("  a = both yes (true positive)")
    print("  b = auto yes, human no (false positive of auto)")
    print("  c = auto no, human yes (false negative of auto / missed by auto)")
    print("  d = both no (true negative)")
    print("\nReport-ready sentence to insert in paper §6.2:")
    if kappas:
        mean_k = sum(kappas) / len(kappas)
        print(f'  "Inter-rater reliability between the rule-based classifier and an')
        print(f'   independent human coder on a stratified sample of {len(eps)} episodes')
        print(f'   yields Cohen\'s κ = {mean_k:.2f} averaged across the 8 failure modes')
        print(f'   ({interpret(mean_k)} agreement)."')


if __name__ == "__main__":
    main()
