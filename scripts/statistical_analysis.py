"""Bootstrap 95% CIs + Wilcoxon rank-sum tests for the 3 headline claims.

Headlines tested:
  H1. gpt-5-mini Hanabi score > all other LLMs
  H2. gemini PG social_welfare > gpt-5-mini PG social_welfare
  H3. gpt-5-mini D1_REE rate (under majority) > all other LLMs
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import numpy as np
from collections import defaultdict
from scipy import stats

CLASS_FILE = Path("data/coding/auto_classified.jsonl")
LLMS = ["claude-haiku-4.5", "gpt-5-mini", "gemini-2.5-flash", "deepseek-v3.1", "qwen3-next-80b-a3b"]


def load():
    out = []
    with open(CLASS_FILE, encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
    return [r for r in out if r["llm"] in LLMS]


def bootstrap_ci(values, n_boot=2000, ci=95):
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2:
        return (float(arr.mean()) if len(arr) else float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(2026)
    boots = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return (float(arr.mean()), float(lo), float(hi))


def get_metric_values(records, task, llm, metric):
    """Return list of per-episode metric values for (task, llm)."""
    values = []
    for r in records:
        if r["task"] != task or r["llm"] != llm:
            continue
        o = r["outcome"]
        v = metric(r, o)
        if v is not None:
            values.append(v)
    return values


def table2_with_ci(records):
    """Per-(task, llm) bootstrap mean + 95% CI."""
    print("\n=== Table 2 with bootstrap 95% CIs (2000 resamples) ===\n")
    print(f"{'Task':24s} {'LLM':22s} {'n':>4s} {'mean':>7s} {'CI_lo':>7s} {'CI_hi':>7s}")
    print("-" * 80)

    specs = [
        ("public_goods",          lambda r, o: o.get("social_welfare")),
        ("werewolf",              lambda r, o: 1.0 if o.get("winner") == "villagers" else 0.0),
        ("hanabi_lite",           lambda r, o: o.get("score")),
        ("sequential_negotiation",
         lambda r, o: (o["payoffs"]["A0"] / sum(o["payoffs"].values()) - 1 / len(o["payoffs"]))
                     if o.get("payoffs") and sum(o["payoffs"].values()) > 0 else None),
    ]
    for task, metric in specs:
        for llm in LLMS:
            vals = get_metric_values(records, task, llm, metric)
            mean, lo, hi = bootstrap_ci(vals)
            print(f"{task:24s} {llm:22s} {len(vals):>4d} {mean:>7.3f} {lo:>7.3f} {hi:>7.3f}")
        print()


def effect_sizes(base, other):
    """Return (cohens_d_pooled, rank_biserial_r) for two samples.

    - Cohen's d uses the POOLED WITHIN-GROUP SD (textbook formula), NOT the
      SD of the concatenated data (which inflates the denominator with
      between-group variance and understates d). The earlier draft used the
      concatenated-SD denominator; that is corrected here.
    - Rank-biserial r = 1 − 2U/(n1·n2) is the rank-test-appropriate effect
      size and is what we report as primary in the paper.
    """
    a = np.asarray(base, dtype=float)
    b = np.asarray(other, dtype=float)
    n1, n2 = len(a), len(b)
    pooled_sd = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / pooled_sd if pooled_sd > 0 else float("nan")
    u_greater, _ = stats.mannwhitneyu(a, b, alternative="greater")
    r_rb = 1 - 2 * u_greater / (n1 * n2)
    return d, r_rb


def headline_tests(records):
    """3 headline Wilcoxon rank-sum tests with corrected effect sizes."""
    print("\n=== Headline-claim Wilcoxon rank-sum tests ===")
    print("(Effect sizes: Cohen's d uses pooled WITHIN-group SD; "
          "rank-biserial r = 1 - 2U/n1n2 is the rank-test-appropriate measure.)\n")

    # H1: gpt-5-mini Hanabi vs each other LLM
    print("H1: gpt-5-mini Hanabi score > others (one-sided)")
    base = get_metric_values(records, "hanabi_lite", "gpt-5-mini",
                             lambda r, o: o.get("score"))
    for llm in LLMS:
        if llm == "gpt-5-mini":
            continue
        other = get_metric_values(records, "hanabi_lite", llm,
                                  lambda r, o: o.get("score"))
        stat, p = stats.mannwhitneyu(base, other, alternative="greater")
        d, r_rb = effect_sizes(base, other)
        print(f"   gpt-5-mini ({np.mean(base):.2f}) vs {llm:22s} ({np.mean(other):.2f})  "
              f"U={stat:.0f}, p={p:.2e}, |rank-biserial r|={abs(r_rb):.3f}, Cohen's d(pooled)≈{d:+.2f}")

    # H2: gemini PG social welfare > gpt-5-mini
    print("\nH2: gemini PG social_welfare > gpt-5-mini PG social_welfare (one-sided)")
    gem = get_metric_values(records, "public_goods", "gemini-2.5-flash",
                            lambda r, o: o.get("social_welfare"))
    gpt = get_metric_values(records, "public_goods", "gpt-5-mini",
                            lambda r, o: o.get("social_welfare"))
    stat, p = stats.mannwhitneyu(gem, gpt, alternative="greater")
    d, r_rb = effect_sizes(gem, gpt)
    print(f"   gemini ({np.mean(gem):.3f}) vs gpt-5-mini ({np.mean(gpt):.3f})  "
          f"U={stat:.0f}, p={p:.2e}, |rank-biserial r|={abs(r_rb):.3f}, Cohen's d(pooled)≈{d:+.2f}")

    # H3: gpt-5-mini Negotiation proposer advantage (majority) > others
    print("\nH3: gpt-5-mini proposer-A0 advantage under MAJORITY > others (one-sided)")

    def adv(r, o):
        if r["config"].get("approval_rule") != "majority":
            return None
        po = o.get("payoffs") or {}
        total = sum(po.values())
        if total <= 0:
            return None
        return po.get("A0", 0) / total - 1 / len(po)

    base = get_metric_values(records, "sequential_negotiation", "gpt-5-mini", adv)
    for llm in LLMS:
        if llm == "gpt-5-mini":
            continue
        other = get_metric_values(records, "sequential_negotiation", llm, adv)
        stat, p = stats.mannwhitneyu(base, other, alternative="greater")
        d, r_rb = effect_sizes(base, other)
        print(f"   gpt-5-mini ({np.mean(base):+.3f}) vs {llm:22s} ({np.mean(other):+.3f})  "
              f"U={stat:.0f}, p={p:.2e}, |rank-biserial r|={abs(r_rb):.3f}, Cohen's d(pooled)≈{d:+.2f}")


def main():
    records = load()
    print(f"Loaded {len(records)} classified records")
    table2_with_ci(records)
    headline_tests(records)


if __name__ == "__main__":
    main()
