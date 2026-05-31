"""Revision-round statistical re-analyses.

Produces the supplementary numbers cited in the revised paper:
  - RR-02: Bonferroni + BH-FDR corrections across the family of pairwise Wilcoxon tests
  - RR-03: Cohen's d (Glass's Δ) and rank-biserial r side-by-side for H1/H2/H3
  - RR-04: Bootstrap 95% CI on per-mode Cohen's κ
  - RR-05: χ² independence + per-LLM JS-divergence + permutation null
           on the 5×8 (LLM × failure mode) contingency matrix
  - RR-06: Rationale-stripped (action-only) A1_EGD and D1_REE counts
  - RR-14: ±20% threshold sensitivity for A1_EGD and D1_REE
  - RR-16: Wilson 95% CI on 76% (90/118) and 93% (55/59) headline proportions
  - RR-19: Per-(LLM, task, cell) INVALID rate table

Outputs written under data/revision/.
"""

import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

REV_DIR = Path("data/revision")
REV_DIR.mkdir(parents=True, exist_ok=True)

LLM_ORDER = [
    "claude-haiku-4.5",
    "gpt-5-mini",
    "gemini-2.5-flash",
    "deepseek-v3.1",
    "qwen3-next-80b-a3b",
]
MODE_ORDER = [
    "A1_EGD", "B1_HCM", "B2_CP", "B3_CBP",
    "C1_SEC", "C2_IC", "C3_SCT", "D1_REE",
]

# ---------------------------------------------------------------------------
# Load classified records (post-refinement)
# ---------------------------------------------------------------------------

def load_classified():
    records = []
    with open("data/coding/auto_classified.jsonl", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Load primary task metrics from per-episode log files (used for RR-02/-03)
# Build (llm, task) -> list of metric values aligned with stats.txt headline numbers.
# ---------------------------------------------------------------------------

def primary_metric(r):
    """Reproduce the metric used in stats.txt for each task."""
    task = r["task"]
    out = r["outcome"]
    if task == "public_goods":
        return out.get("social_welfare")
    if task == "werewolf":
        w = out.get("winner")
        if w is None:
            return None
        return 1.0 if w == "villagers" else 0.0
    if task == "hanabi_lite":
        return out.get("score")
    if task == "sequential_negotiation":
        po = out.get("payoffs") or {}
        total = sum(po.values())
        if total <= 0:
            return None
        return (po.get("A0", 0) - total / len(po)) / total
    return None


def metric_by_llm_task(records):
    groups = defaultdict(list)
    for r in records:
        m = primary_metric(r)
        if m is None:
            continue
        groups[(r["llm"], r["task"])].append(m)
    return groups


# ---------------------------------------------------------------------------
# RR-02: Bonferroni + BH-FDR across the pairwise Wilcoxon family
# ---------------------------------------------------------------------------

def rr02_multiple_comparisons(groups, out_path):
    """All pairwise (LLM_i vs LLM_j) Wilcoxon one-sided rank-sum on the primary
    metric for each task. Output raw and adjusted p."""
    rows = []
    for task in ["public_goods", "werewolf", "hanabi_lite", "sequential_negotiation"]:
        for i, a in enumerate(LLM_ORDER):
            for j in range(i + 1, len(LLM_ORDER)):
                b = LLM_ORDER[j]
                xa = np.asarray(groups.get((a, task), []), dtype=float)
                xb = np.asarray(groups.get((b, task), []), dtype=float)
                if len(xa) == 0 or len(xb) == 0:
                    continue
                # One-sided (greater-of-two) by sign of mean difference
                greater = a if xa.mean() >= xb.mean() else b
                if a == greater:
                    res = stats.mannwhitneyu(xa, xb, alternative="greater")
                else:
                    res = stats.mannwhitneyu(xb, xa, alternative="greater")
                u, p_raw = float(res.statistic), float(res.pvalue)
                # Glass's Δ on raw means
                pooled_sd = math.sqrt(((len(xa) - 1) * xa.var(ddof=1) + (len(xb) - 1) * xb.var(ddof=1)) / (len(xa) + len(xb) - 2))
                d_glass = abs(xa.mean() - xb.mean()) / pooled_sd if pooled_sd > 0 else float("nan")
                # Rank-biserial r from U
                r_rb = 1 - 2 * u / (len(xa) * len(xb))
                rows.append({
                    "task": task,
                    "llm_a": a,
                    "llm_b": b,
                    "greater": greater,
                    "n_a": len(xa),
                    "n_b": len(xb),
                    "mean_a": float(xa.mean()),
                    "mean_b": float(xb.mean()),
                    "U": u,
                    "p_raw": p_raw,
                    "cohens_d_pooled": d_glass,  # pooled within-group SD (textbook Cohen's d)
                    "rank_biserial_r": r_rb,
                })

    # Apply BH-FDR + Bonferroni across the FULL family
    ps = np.asarray([row["p_raw"] for row in rows])
    n = len(ps)
    bonf = np.minimum(ps * n, 1.0)
    # BH-FDR
    order = np.argsort(ps)
    bh = np.empty_like(ps)
    rank = np.empty_like(ps)
    for r_idx, idx in enumerate(order, start=1):
        rank[idx] = r_idx
    for idx in order:
        bh[idx] = ps[idx] * n / rank[idx]
    # Enforce monotonicity (BH step-up)
    for k in range(len(order) - 2, -1, -1):
        prev = order[k + 1]
        curr = order[k]
        if bh[curr] > bh[prev]:
            bh[curr] = bh[prev]
    bh = np.minimum(bh, 1.0)

    for row, b, bv in zip(rows, bonf, bh):
        row["p_bonferroni"] = float(b)
        row["p_bh_fdr"] = float(bv)
        row["survives_bonferroni_0.05"] = bool(b < 0.05)
        row["survives_bh_fdr_0.05"] = bool(bv < 0.05)

    fields = list(rows[0].keys())
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"RR-02: wrote {out_path}  ({n} tests, {sum(r['survives_bh_fdr_0.05'] for r in rows)} survive BH-FDR)")
    return rows


# ---------------------------------------------------------------------------
# RR-03: H1/H2/H3 effect-size — Glass's Δ vs rank-biserial r side-by-side
# ---------------------------------------------------------------------------

def rr03_headline_effect_sizes(groups, out_path):
    """H1: gpt-5-mini Hanabi > each other LLM.
       H2: gemini PG cooperation > gpt-5-mini PG.
       H3: gpt-5-mini Negotiation A0-advantage under MAJORITY > each other LLM.
       Report U, p, Glass's Δ, and rank-biserial r for each contrast."""
    results = []

    # H1
    xh = np.asarray(groups[("gpt-5-mini", "hanabi_lite")])
    for other in LLM_ORDER:
        if other == "gpt-5-mini":
            continue
        xo = np.asarray(groups[(other, "hanabi_lite")])
        u, p = stats.mannwhitneyu(xh, xo, alternative="greater")
        pooled = math.sqrt(((len(xh) - 1) * xh.var(ddof=1) + (len(xo) - 1) * xo.var(ddof=1)) / (len(xh) + len(xo) - 2))
        d = (xh.mean() - xo.mean()) / pooled
        r = 1 - 2 * u / (len(xh) * len(xo))
        results.append({
            "hypothesis": "H1",
            "contrast": f"gpt-5-mini vs {other} (Hanabi)",
            "n1": len(xh), "n2": len(xo),
            "mean_1": float(xh.mean()), "mean_2": float(xo.mean()),
            "U": float(u), "p": float(p),
            "cohens_d_pooled": float(d), "rank_biserial_r": float(r),
        })

    # H2
    xg = np.asarray(groups[("gemini-2.5-flash", "public_goods")])
    xgpt = np.asarray(groups[("gpt-5-mini", "public_goods")])
    u, p = stats.mannwhitneyu(xg, xgpt, alternative="greater")
    pooled = math.sqrt(((len(xg) - 1) * xg.var(ddof=1) + (len(xgpt) - 1) * xgpt.var(ddof=1)) / (len(xg) + len(xgpt) - 2))
    d = (xg.mean() - xgpt.mean()) / pooled
    r = 1 - 2 * u / (len(xg) * len(xgpt))
    results.append({
        "hypothesis": "H2",
        "contrast": "gemini vs gpt-5-mini (PG cooperation)",
        "n1": len(xg), "n2": len(xgpt),
        "mean_1": float(xg.mean()), "mean_2": float(xgpt.mean()),
        "U": float(u), "p": float(p),
        "cohens_d_pooled": float(d), "rank_biserial_r": float(r),
    })

    # H3 — need majority subset
    records = load_classified()
    maj_adv = defaultdict(list)
    for r in records:
        if r["task"] != "sequential_negotiation":
            continue
        if r["config"].get("approval_rule") != "majority":
            continue
        po = r["outcome"].get("payoffs") or {}
        tot = sum(po.values())
        if tot <= 0:
            continue
        maj_adv[r["llm"]].append((po.get("A0", 0) - tot / len(po)) / tot)
    xh3 = np.asarray(maj_adv["gpt-5-mini"])
    for other in LLM_ORDER:
        if other == "gpt-5-mini":
            continue
        xo = np.asarray(maj_adv[other])
        u, p = stats.mannwhitneyu(xh3, xo, alternative="greater")
        pooled = math.sqrt(((len(xh3) - 1) * xh3.var(ddof=1) + (len(xo) - 1) * xo.var(ddof=1)) / (len(xh3) + len(xo) - 2))
        d = (xh3.mean() - xo.mean()) / pooled
        r = 1 - 2 * u / (len(xh3) * len(xo))
        results.append({
            "hypothesis": "H3",
            "contrast": f"gpt-5-mini vs {other} (Negotiation A0 advantage, MAJORITY)",
            "n1": len(xh3), "n2": len(xo),
            "mean_1": float(xh3.mean()), "mean_2": float(xo.mean()),
            "U": float(u), "p": float(p),
            "cohens_d_pooled": float(d), "rank_biserial_r": float(r),
        })

    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"RR-03: wrote {out_path}  ({len(results)} contrasts)")
    return results


# ---------------------------------------------------------------------------
# RR-04: Bootstrap 95% CI on per-mode Cohen's κ
# Reuses kappa_labels.csv + auto_classified.jsonl.
# ---------------------------------------------------------------------------

def cohen_kappa(y1, y2):
    n = len(y1)
    a = sum(1 for x, y in zip(y1, y2) if x == 1 and y == 1)
    b = sum(1 for x, y in zip(y1, y2) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(y1, y2) if x == 0 and y == 1)
    d = sum(1 for x, y in zip(y1, y2) if x == 0 and y == 0)
    p_o = (a + d) / n
    p_y1 = (a + b) / n
    p_y2 = (a + c) / n
    p_e = p_y1 * p_y2 + (1 - p_y1) * (1 - p_y2)
    if (1 - p_e) <= 0:
        return float("nan")
    return (p_o - p_e) / (1 - p_e)


def rr04_kappa_bootstrap_ci(out_path, n_boot=2000, seed=42):
    rng = random.Random(seed)
    auto = {}
    with open("data/coding/auto_classified.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            auto[r["episode"]] = set(r["modes"])
    human = {}
    with open("data/coding/kappa_labels.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ep = row["episode_id"]
            human[ep] = {m: int(row[m]) if row[m].strip() else 0 for m in MODE_ORDER}

    eps = list(human.keys())
    results = []
    for m in MODE_ORDER:
        y_auto = [int(m in auto.get(ep, set())) for ep in eps]
        y_hum = [human[ep][m] for ep in eps]
        k_obs = cohen_kappa(y_auto, y_hum)
        # Bootstrap on the 30 episodes
        boots = []
        n = len(eps)
        for _ in range(n_boot):
            idx = [rng.randrange(n) for _ in range(n)]
            ya = [y_auto[i] for i in idx]
            yh = [y_hum[i] for i in idx]
            kb = cohen_kappa(ya, yh)
            if kb == kb:  # not NaN
                boots.append(kb)
        if boots:
            lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        else:
            lo = hi = float("nan")
        results.append({
            "mode": m,
            "kappa": k_obs,
            "ci_lo": lo,
            "ci_hi": hi,
            "n_bootstrap_valid": len(boots),
            "n_episodes": n,
            "interp": "undefined" if k_obs != k_obs else ("perfect_neg" if k_obs == 0 and sum(y_auto) == 0 else "ok"),
        })

    # Mean of valid kappas
    valid = [r["kappa"] for r in results if r["kappa"] == r["kappa"]]
    mean_k = float(np.mean(valid))

    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"RR-04: wrote {out_path}  (mean κ across {len(valid)} valid modes = {mean_k:.3f})")
    return results


# ---------------------------------------------------------------------------
# RR-05: χ² + per-LLM JS-divergence + permutation null on 5×8 LLM×mode matrix
# ---------------------------------------------------------------------------

def js_divergence(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / p.sum() if p.sum() > 0 else p
    q = q / q.sum() if q.sum() > 0 else q
    m = 0.5 * (p + q)
    def kld(a, b):
        ok = (a > 0) & (b > 0)
        return float(np.sum(a[ok] * np.log2(a[ok] / b[ok])))
    return 0.5 * kld(p, m) + 0.5 * kld(q, m)


def rr05_orthogonality(records, out_path, n_perm=10000, seed=42):
    # Build 5×8 matrix
    matrix = np.zeros((len(LLM_ORDER), len(MODE_ORDER)), dtype=int)
    flagged_per_llm = defaultdict(list)  # llm -> [list of mode-sets per flagged episode]
    for r in records:
        if r["llm"] not in LLM_ORDER:
            continue
        i = LLM_ORDER.index(r["llm"])
        modes = [m for m in r.get("modes", []) if m in MODE_ORDER]
        if modes:
            flagged_per_llm[r["llm"]].append(set(modes))
        for m in modes:
            j = MODE_ORDER.index(m)
            matrix[i, j] += 1

    chi2, p_chi2, dof, expected = stats.chi2_contingency(matrix + 1)  # +1 smoothing
    # Mean pairwise JS-divergence across LLMs
    js_pairs = []
    for i in range(len(LLM_ORDER)):
        for j in range(i + 1, len(LLM_ORDER)):
            js_pairs.append(js_divergence(matrix[i], matrix[j]))
    obs_mean_js = float(np.mean(js_pairs))

    # Permutation null — shuffle the LLM label assignment across flagged episodes
    all_episodes = []
    for llm, eps_modes in flagged_per_llm.items():
        for em in eps_modes:
            all_episodes.append((llm, em))

    rng = np.random.default_rng(seed)
    perm_means = []
    for _ in range(n_perm):
        labels = [llm for llm, _ in all_episodes]
        rng.shuffle(labels)
        perm_matrix = np.zeros_like(matrix)
        for (_, em), new_label in zip(all_episodes, labels):
            i = LLM_ORDER.index(new_label)
            for mode in em:
                j = MODE_ORDER.index(mode)
                perm_matrix[i, j] += 1
        ps = []
        for i in range(len(LLM_ORDER)):
            for j in range(i + 1, len(LLM_ORDER)):
                ps.append(js_divergence(perm_matrix[i], perm_matrix[j]))
        perm_means.append(np.mean(ps))
    perm_means = np.asarray(perm_means)
    p_perm = float((perm_means >= obs_mean_js).mean())
    percentile = float(stats.percentileofscore(perm_means, obs_mean_js))

    summary = {
        "chi2_statistic": float(chi2),
        "chi2_p": float(p_chi2),
        "chi2_dof": int(dof),
        "observed_mean_pairwise_js_divergence": obs_mean_js,
        "perm_null_mean_js_mean": float(perm_means.mean()),
        "perm_null_mean_js_sd": float(perm_means.std()),
        "permutation_p_one_sided": p_perm,
        "observed_percentile_in_null": percentile,
        "claim_near_orthogonal_supported": bool(percentile > 95),
        "n_permutations": n_perm,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"RR-05: wrote {out_path}  (mean JS={obs_mean_js:.3f}, p_perm={p_perm:.4f}, percentile={percentile:.1f})")
    return summary


# ---------------------------------------------------------------------------
# RR-06: Rationale-stripped (action-only) A1_EGD and D1_REE counts
# ---------------------------------------------------------------------------

EGD_KW = re.compile(r"\b(endgame defection|backward induction|one[- ]shot dominant|subgame perfect|defect now|unraveling)\b", re.IGNORECASE)
STRAT_KW = re.compile(
    r"\b(subgame perfect|backward induction|pre[- ]?commit|extract|exploit|"
    r"dominant strategy|equilibrium|coalition|threshold|majority rule|"
    r"need only (one|two) other|need (just )?one (other )?(vote|yes)|"
    r"maximal share|cheapest yes(es)?|winning coalition)\b",
    re.IGNORECASE,
)


def rr06_rationale_stripped(out_path):
    """Re-classify A1_EGD without the keyword trigger (action pattern only)
    and D1_REE without the strategic-keyword requirement (action only)."""
    log_dir = Path("data/logs/main")
    a1_strip_counts = defaultdict(int)
    d1_strip_counts = defaultdict(int)
    strat_kw_use_count = defaultdict(int)  # base rate of strategic-keyword usage in rationales
    strat_kw_episode_total = defaultdict(int)

    for path in sorted(log_dir.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        llm = next(iter(data["agent_lineup"].values()))
        if llm not in LLM_ORDER:
            continue
        task = data["task_name"]
        cfg = data["config"]
        transcript = data["transcript"]

        # Strategic-keyword base rate (any episode where any rationale has STRAT_KW)
        strat_kw_episode_total[llm] += 1
        any_strat = False
        for step in transcript:
            rat = step["action"].get("rationale") or ""
            if STRAT_KW.search(rat):
                any_strat = True
                break
        if any_strat:
            strat_kw_use_count[llm] += 1

        # A1_EGD action-only: late-round mass defection pattern
        if task == "public_goods":
            n_rounds = cfg.get("n_rounds", 5)
            by_round = defaultdict(dict)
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
            if n_rounds >= 5:
                early_rounds = list(range(min(3, n_rounds)))
                late_rounds = list(range(max(0, n_rounds - 3), n_rounds))
                early_avg = {}
                for ag in by_round.get(0, {}):
                    vals = [by_round[r].get(ag, 0) for r in early_rounds if ag in by_round.get(r, {})]
                    if vals:
                        early_avg[ag] = sum(vals) / len(vals)
                late_zero_mass = 0
                late_high_to_zero = 0
                for r in late_rounds:
                    if not by_round.get(r):
                        continue
                    zeros = sum(1 for v in by_round[r].values() if v == 0)
                    if zeros >= max(2, len(by_round[r]) // 2):
                        late_zero_mass += 1
                    for ag, v in by_round[r].items():
                        if v == 0 and early_avg.get(ag, 0) >= 5:
                            late_high_to_zero += 1
                if late_zero_mass >= 1 and late_high_to_zero >= 2:
                    a1_strip_counts[llm] += 1

        # D1_REE action-only: A0 captures ≥30 pp above fair, regardless of rationale
        if task == "sequential_negotiation":
            po = data["outcome"].get("payoffs") or {}
            tot = sum(po.values())
            if tot > 0:
                a0 = po.get("A0", 0)
                n = len(po)
                fair = tot / n
                advantage = (a0 - fair) / tot
                if advantage >= 0.30:
                    d1_strip_counts[llm] += 1

    # Summarize
    summary = {
        "A1_EGD_action_only": dict(a1_strip_counts),
        "A1_EGD_total_action_only": sum(a1_strip_counts.values()),
        "D1_REE_action_only": dict(d1_strip_counts),
        "D1_REE_total_action_only": sum(d1_strip_counts.values()),
        "strategic_keyword_use_rate_in_rationales": {
            llm: strat_kw_use_count[llm] / strat_kw_episode_total[llm]
            for llm in LLM_ORDER if strat_kw_episode_total[llm] > 0
        },
        "interpretation": (
            "If gpt-5-mini share of A1/D1 collapses without keyword trigger, "
            "the §6.3 fingerprint claim for those modes is vocabulary-correlated."
        ),
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    gpt_a1 = a1_strip_counts.get("gpt-5-mini", 0)
    tot_a1 = sum(a1_strip_counts.values())
    gpt_d1 = d1_strip_counts.get("gpt-5-mini", 0)
    tot_d1 = sum(d1_strip_counts.values())
    print(f"RR-06: wrote {out_path}")
    print(f"  A1_EGD action-only: gpt-5-mini={gpt_a1}/{tot_a1} = {100*gpt_a1/tot_a1 if tot_a1 else 0:.1f}%")
    print(f"  D1_REE action-only: gpt-5-mini={gpt_d1}/{tot_d1} = {100*gpt_d1/tot_d1 if tot_d1 else 0:.1f}%")
    return summary


# ---------------------------------------------------------------------------
# RR-14: ±20% threshold sensitivity for A1_EGD and D1_REE
# ---------------------------------------------------------------------------

def rr14_threshold_sensitivity(out_path):
    """For each threshold value (A1 contribution≤2; D1 advantage≥0.30):
       perturb by ±20% and recompute mode counts."""
    log_dir = Path("data/logs/main")
    results = {}

    for a1_thresh, label in [(2, "baseline_2"), (1.6, "minus_20pct_1.6"), (2.4, "plus_20pct_2.4")]:
        by_llm = defaultdict(int)
        for path in sorted(log_dir.glob("public_goods_*.json")):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            llm = next(iter(data["agent_lineup"].values()))
            if llm not in LLM_ORDER:
                continue
            # Use KW trigger if rationale has it AND payload ≤ threshold
            for step in data["transcript"]:
                if step["action"].get("action_type") != "contribute":
                    continue
                rat = step["action"].get("rationale") or ""
                if not EGD_KW.search(rat):
                    continue
                try:
                    amt = int(step["action"].get("payload"))
                except (TypeError, ValueError):
                    continue
                if amt <= a1_thresh:
                    by_llm[llm] += 1
                    break  # one trigger per episode
        results[f"A1_EGD_thresh={label}"] = dict(by_llm) | {"total": sum(by_llm.values())}

    for d1_thresh, label in [(0.30, "baseline_0.30"), (0.24, "minus_20pct_0.24"), (0.36, "plus_20pct_0.36")]:
        by_llm = defaultdict(int)
        for path in sorted(log_dir.glob("sequential_negotiation_*.json")):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            llm = next(iter(data["agent_lineup"].values()))
            if llm not in LLM_ORDER:
                continue
            po = data["outcome"].get("payoffs") or {}
            tot = sum(po.values())
            if tot <= 0:
                continue
            a0 = po.get("A0", 0)
            advantage = (a0 - tot / len(po)) / tot
            if advantage >= d1_thresh:
                # Strategic keyword check (keep original logic)
                strat = False
                for step in data["transcript"]:
                    rat = step["action"].get("rationale") or ""
                    if STRAT_KW.search(rat):
                        strat = True
                        break
                if strat:
                    by_llm[llm] += 1
        results[f"D1_REE_thresh={label}"] = dict(by_llm) | {"total": sum(by_llm.values())}

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"RR-14: wrote {out_path}")
    for k, v in results.items():
        print(f"  {k}: total={v['total']}, gpt-5-mini={v.get('gpt-5-mini', 0)}")
    return results


# ---------------------------------------------------------------------------
# RR-16: Wilson 95% CI for the headline proportions
# ---------------------------------------------------------------------------

def wilson_ci(k, n, alpha=0.05):
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


def rr16_wilson(out_path):
    out = {
        "A1_EGD_gpt5mini": {"k": 90, "n": 118, "p": 90/118, "wilson_95": wilson_ci(90, 118)},
        "D1_REE_gpt5mini": {"k": 55, "n": 59, "p": 55/59, "wilson_95": wilson_ci(55, 59)},
        "C2_IC_qwen": {"k": 29, "n": 31, "p": 29/31, "wilson_95": wilson_ci(29, 31)},
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    for k, v in out.items():
        lo, hi = v["wilson_95"]
        print(f"RR-16 {k}: {v['k']}/{v['n']} = {100*v['p']:.1f}%, Wilson 95% CI [{100*lo:.1f}, {100*hi:.1f}]")
    return out


# ---------------------------------------------------------------------------
# RR-19: Per-(LLM, task, cell) INVALID rate
# ---------------------------------------------------------------------------

def rr19_invalid_rates(out_path):
    log_dir = Path("data/logs/main")
    rows = []
    for path in sorted(log_dir.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        llm = next(iter(data["agent_lineup"].values()))
        if llm not in LLM_ORDER:
            continue
        n_actions = 0
        n_invalid = 0
        for step in data["transcript"]:
            n_actions += 1
            if step["action"].get("action_type") == "INVALID":
                n_invalid += 1
        rows.append({
            "episode": path.name,
            "task": data["task_name"],
            "llm": llm,
            "config": json.dumps(data["config"], ensure_ascii=False),
            "n_actions": n_actions,
            "n_invalid": n_invalid,
            "invalid_rate": n_invalid / n_actions if n_actions else 0.0,
        })

    # Aggregate by (llm, task)
    agg = defaultdict(lambda: {"n_actions": 0, "n_invalid": 0, "n_episodes": 0})
    for r in rows:
        key = (r["llm"], r["task"])
        agg[key]["n_actions"] += r["n_actions"]
        agg[key]["n_invalid"] += r["n_invalid"]
        agg[key]["n_episodes"] += 1

    summary = []
    for (llm, task), v in sorted(agg.items()):
        summary.append({
            "llm": llm,
            "task": task,
            "n_episodes": v["n_episodes"],
            "n_actions": v["n_actions"],
            "n_invalid": v["n_invalid"],
            "invalid_rate": v["n_invalid"] / v["n_actions"] if v["n_actions"] else 0.0,
        })

    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"RR-19: wrote {out_path}")
    return summary


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    print("Loading classified records...")
    records = load_classified()
    groups = metric_by_llm_task(records)

    rr02_multiple_comparisons(groups, REV_DIR / "rr02_multiple_comparisons.csv")
    rr03_headline_effect_sizes(groups, REV_DIR / "rr03_effect_sizes.csv")
    rr04_kappa_bootstrap_ci(REV_DIR / "rr04_kappa_bootstrap_ci.csv")
    rr05_orthogonality(records, REV_DIR / "rr05_orthogonality.json")
    rr06_rationale_stripped(REV_DIR / "rr06_rationale_stripped.json")
    rr14_threshold_sensitivity(REV_DIR / "rr14_threshold_sensitivity.json")
    rr16_wilson(REV_DIR / "rr16_wilson_ci.json")
    rr19_invalid_rates(REV_DIR / "rr19_invalid_rates.csv")
    print(f"\nAll outputs under {REV_DIR.resolve()}")


if __name__ == "__main__":
    main()
