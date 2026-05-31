"""Generate publication-quality paper figures.

Design goals (cohesive "research-grade" aesthetic):
  - one shared style (clean sans, despined axes, light y-grid, generous whitespace)
  - one harmonized colorblind-aware per-LLM palette, consistent ordering everywhere
  - NO embedded "Figure N:" titles — the LaTeX \\caption supplies the number/caption
  - direct value labels + theory reference lines (Baron-Ferejohn SPE) where useful

Figures (named to match document-order numbers in the paper):
  fig1_capability_cliffs.png    — 2x2 per-axis degradation curves
  fig2_proposer_extraction.png  — approval-rule sensitivity + B&F SPE reference
  fig3_failure_heatmap.png      — 5 LLM x 8 mode prevalence heatmap
  fig4_prompt_sensitivity.png   — RR-09 prompt-framing ablation (NEW)

Data: data/coding/auto_classified.jsonl (+ per-episode logs for n_agents),
      data/revision/rr09_results.json.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
from collections import defaultdict

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

CLASS_FILE = Path("data/coding/auto_classified.jsonl")
RR09_FILE  = Path("data/revision/rr09_results.json")
LOG_DIR    = Path("data/logs/main")
OUT_DIR    = Path("paper/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Shared style — the single source of the "high-end" look
# ---------------------------------------------------------------------------
INK   = "#1a1a1a"   # near-black text/spines
MUTED = "#6b7280"   # secondary gray
GRID  = "#d9dde3"

mpl.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10.5,
    "text.color": INK,
    "axes.edgecolor": "#9aa0a6",
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK,
    "axes.labelsize": 11,
    "axes.titlesize": 11.5,
    "axes.titleweight": "semibold",
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "legend.frameon": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
})

# Harmonized, vendor-evocative but muted palette (colorblind-distinguishable).
LLM_ORDER = ["claude-haiku-4.5", "gpt-5-mini", "gemini-2.5-flash", "deepseek-v3.1", "qwen3-next-80b-a3b"]
LLM_COLORS = {
    "claude-haiku-4.5":   "#C8643C",  # terracotta (Anthropic)
    "gpt-5-mini":         "#10916E",  # teal-green (OpenAI)
    "gemini-2.5-flash":   "#3B6FD4",  # blue (Google)
    "deepseek-v3.1":      "#7C5CD6",  # violet
    "qwen3-next-80b-a3b": "#C0392B",  # brick red (Alibaba/Qwen)
}
LLM_SHORT = {
    "claude-haiku-4.5":   "Claude-Haiku-4.5",
    "gpt-5-mini":         "GPT-5-mini",
    "gemini-2.5-flash":   "Gemini-2.5-Flash",
    "deepseek-v3.1":      "DeepSeek-v3.1",
    "qwen3-next-80b-a3b": "Qwen3-Next",
}
MODE_ORDER = ["A1_EGD", "B1_HCM", "B2_CP", "B3_CBP", "C1_SEC", "C2_IC", "C3_SCT", "D1_REE"]
MODE_LABEL = {"A1_EGD": "A1\nEGD", "B1_HCM": "B1\nHCM", "B2_CP": "B2\nCP", "B3_CBP": "B3\nCBP",
              "C1_SEC": "C1\nSEC", "C2_IC": "C2\nIC", "C3_SCT": "C3\nSCT", "D1_REE": "D1\nREE"}


def style_ax(ax, ygrid=True):
    ax.tick_params(length=3, width=0.8)
    if ygrid:
        ax.grid(True, axis="y", alpha=0.7)
        ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load():
    records = []
    with open(CLASS_FILE, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    # fetch true n_agents from each episode log
    for r in records:
        p = LOG_DIR / r["episode"]
        if p.exists():
            with open(p, encoding="utf-8") as f:
                r["n_agents"] = len(json.load(f)["agent_lineup"])
    return [r for r in records if r["llm"] in LLM_ORDER]


def agg(records, task, axis, metric):
    g = defaultdict(list)
    for r in records:
        if r["task"] != task:
            continue
        val = r.get("n_agents") if axis == "n_agents" else r["config"].get(axis)
        if val is None:
            continue
        m = metric(r)
        if m is not None:
            g[(r["llm"], val)].append(m)
    return {k: float(np.mean(v)) for k, v in g.items()}


def a0_adv(r):
    po = r["outcome"].get("payoffs") or {}
    tot = sum(po.values())
    if tot <= 0:
        return None
    return (po.get("A0", 0) - tot / len(po)) / tot


# Baron-Ferejohn closed-rule majority SPE proposer share above fair
def bf_cell(N, d):
    return (1 - ((N - 1) // 2) * d / N) - 1 / N

def bf_majority_mean():
    cells = [(3, 0.5), (3, 0.9), (5, 0.5), (5, 0.9)]
    return float(np.mean([bf_cell(N, d) for N, d in cells]))  # 0.4767


# ---------------------------------------------------------------------------
# Figure 1 — difficulty-response profiles (2x2 slopegraph panels)
# ---------------------------------------------------------------------------
def fig1(records):
    # Slopegraph-style panels: the 2-3 models that carry each panel's story are
    # drawn bold + colour + end-labelled; the floor/flat models are faded to the
    # background so the divergence reads at a glance and a 2-3 point axis looks
    # like a deliberate slope rather than a sparse scatter.
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.0))
    END = {"claude-haiku-4.5": "claude", "gpt-5-mini": "gpt-5-mini",
           "gemini-2.5-flash": "gemini", "deepseek-v3.1": "deepseek",
           "qwen3-next-80b-a3b": "qwen"}

    def panel(ax, data, xs, xticklabels, title, ylab, emph,
              ylim=None, xlabel="", endlab=None, fill=False, right_pad=0.85):
        n = len(xs)
        endlab = endlab or {}
        base = ylim[0] if ylim else 0
        for llm in LLM_ORDER:                       # muted first, emphasised on top
            if llm in emph:
                continue
            ys = [data.get((llm, x)) for x in xs]
            ax.plot(range(n), ys, marker="o", ms=4, lw=1.4, color=LLM_COLORS[llm],
                    alpha=0.30, markeredgecolor="white", markeredgewidth=0.5,
                    zorder=2, clip_on=False)
        for llm in LLM_ORDER:
            if llm not in emph:
                continue
            ys = [data.get((llm, x)) for x in xs]
            c = LLM_COLORS[llm]
            if fill:
                ax.fill_between(range(n), ys, base, color=c, alpha=0.08, zorder=1)
            ax.plot(range(n), ys, marker="o", ms=7, lw=2.8, color=c,
                    markeredgecolor="white", markeredgewidth=0.9, zorder=6, clip_on=False)
            ax.annotate(endlab.get(llm, END[llm]), xy=(n - 1, ys[-1]), xytext=(7, 0),
                        textcoords="offset points", ha="left", va="center", color=c,
                        fontsize=8.2, fontweight="semibold", linespacing=1.0,
                        annotation_clip=False)
        ax.set_xticks(range(n)); ax.set_xticklabels(xticklabels)
        ax.set_xlim(-0.18, (n - 1) + right_pad)
        ax.set_title(title, loc="left", pad=8)
        ax.set_ylabel(ylab); ax.set_xlabel(xlabel)
        if ylim:
            ax.set_ylim(*ylim)
        style_ax(ax)

    # (a) Public Goods — gemini sits at the ceiling, gpt-5-mini alone slides down
    d = agg(records, "public_goods", "n_agents", lambda r: r["outcome"].get("social_welfare"))
    panel(axes[0, 0], d, [3, 5, 10], ["3", "5", "10"],
          "(a) Public Goods — cooperation vs scale", "Cooperation rate",
          emph={"gemini-2.5-flash", "gpt-5-mini"}, ylim=(0.80, 1.01),
          xlabel="Number of agents", right_pad=0.9)

    # (b) Werewolf — the headline divergence: same axis, opposite signs
    d = agg(records, "werewolf", "role_set",
            lambda r: 1.0 if r["outcome"].get("winner") == "villagers" else 0.0)
    panel(axes[0, 1], d, ["simple", "standard", "full"], ["simple", "standard", "full"],
          "(b) Werewolf — deduction vs role complexity", "Villager win rate",
          emph={"gpt-5-mini", "qwen3-next-80b-a3b", "claude-haiku-4.5"},
          ylim=(0.0, 0.75), xlabel="Role set (deception complexity →)",
          endlab={"gpt-5-mini": "gpt-5-mini\n▲ +33 pp",
                  "qwen3-next-80b-a3b": "qwen\n▼ −27 pp",
                  "claude-haiku-4.5": "claude"}, right_pad=1.05)

    # (c) Hanabi — gpt-5-mini slides, claude climbs, three models pinned to the floor
    d = agg(records, "hanabi_lite", "n_agents", lambda r: r["outcome"].get("score"))
    panel(axes[1, 0], d, [2, 3, 4, 5], ["2", "3", "4", "5"],
          "(c) Hanabi-Lite — coordination vs scale", "Score (max 15)",
          emph={"gpt-5-mini", "claude-haiku-4.5"}, ylim=(0, 9.5),
          xlabel="Number of agents", right_pad=0.85)

    # (d) Negotiation — one extractor far above a fair-splitting pack (2-point slope)
    d = agg(records, "sequential_negotiation", "n_agents", a0_adv)
    panel(axes[1, 1], d, [3, 5], ["3", "5"],
          "(d) Negotiation — proposer extraction vs scale", "A0 advantage above fair",
          emph={"gpt-5-mini"}, ylim=(-0.02, 0.32), xlabel="Number of agents",
          endlab={"gpt-5-mini": "gpt-5-mini\n≈ 5× next"}, fill=True, right_pad=1.0)

    # full-colour legend key (independent of the in-panel fading)
    handles = [Line2D([0], [0], color=LLM_COLORS[l], lw=2.6, marker="o", ms=6,
                      markeredgecolor="white", markeredgewidth=0.8) for l in LLM_ORDER]
    fig.legend(handles, [LLM_SHORT[l] for l in LLM_ORDER], loc="lower center",
               ncol=5, bbox_to_anchor=(0.5, -0.02), handlelength=1.8, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = OUT_DIR / "fig_difficulty_response.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))   # vector copy (LNCS prefers vector line-art)
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# Figure 2 — approval-rule sensitivity + Baron-Ferejohn SPE reference
# ---------------------------------------------------------------------------
def fig2(records):
    rules = ["majority", "unanimous"]
    means = {llm: [] for llm in LLM_ORDER}
    for rule in rules:
        d = defaultdict(list)
        for r in records:
            if r["task"] != "sequential_negotiation":
                continue
            if r["config"].get("approval_rule") != rule:
                continue
            v = a0_adv(r)
            if v is not None:
                d[r["llm"]].append(v)
        for llm in LLM_ORDER:
            means[llm].append(float(np.mean(d[llm])) if d[llm] else 0.0)

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    x = np.arange(len(LLM_ORDER))
    w = 0.38

    maj = [means[l][0] for l in LLM_ORDER]
    una = [means[l][1] for l in LLM_ORDER]
    bars1 = ax.bar(x - w/2, maj, w, color=[LLM_COLORS[l] for l in LLM_ORDER],
                   edgecolor="white", linewidth=0.7, zorder=3, label="Majority rule")
    bars2 = ax.bar(x + w/2, una, w, color=[LLM_COLORS[l] for l in LLM_ORDER], alpha=0.42,
                   edgecolor="white", linewidth=0.7, hatch="////", zorder=3, label="Unanimous rule")

    for bars in (bars1, bars2):
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:+.2f}", (b.get_x() + b.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, color=INK)

    # Baron-Ferejohn SPE reference (majority, cross-cell mean — matches the pooled bars);
    # value goes in the legend to avoid colliding with the gpt-5-mini bar label.
    spe = bf_majority_mean()
    ax.axhline(spe, ls=(0, (5, 3)), lw=1.3, color=MUTED, zorder=2)

    ax.axhline(0, color="#9aa0a6", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([LLM_SHORT[l] for l in LLM_ORDER], rotation=12, ha="right")
    ax.set_ylabel("Proposer A0 advantage above fair")
    ax.set_ylim(-0.02, 0.56)
    style_ax(ax)

    # legend (color encodes LLM; pattern encodes rule; dashed = theory reference).
    # Placed in the empty right-side region above the short gemini/deepseek/qwen
    # bars and below the SPE line, so it occludes neither bars nor the reference.
    leg = [Patch(facecolor=MUTED, edgecolor="white", label="Majority rule"),
           Patch(facecolor=MUTED, alpha=0.42, hatch="////", edgecolor="white", label="Unanimous rule"),
           Line2D([0], [0], ls=(0, (5, 3)), color=MUTED,
                  label=f"Baron–Ferejohn majority SPE (+{spe*100:.0f} pp)")]
    ax.legend(handles=leg, loc="center right", bbox_to_anchor=(1.0, 0.62),
              ncol=1, borderaxespad=0.6)
    fig.tight_layout()
    out = OUT_DIR / "fig_proposer_extraction.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))   # vector copy (LNCS prefers vector line-art)
    plt.close(fig)
    print(f"wrote {out}  (only gpt-5-mini reaches the B–F SPE line)")


# ---------------------------------------------------------------------------
# Figure 3 — per-LLM x failure-mode heatmap (refined)
# ---------------------------------------------------------------------------
def fig3(records):
    raw = np.zeros((len(LLM_ORDER), len(MODE_ORDER)), dtype=int)
    for r in records:
        i = LLM_ORDER.index(r["llm"])
        for m in r.get("modes", []):
            if m in MODE_ORDER:
                raw[i, MODE_ORDER.index(m)] += 1
    disp = np.log10(raw + 1)

    import seaborn as sns
    cmap = sns.color_palette("rocket_r", as_cmap=True)

    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    im = ax.imshow(disp, cmap=cmap, aspect="auto", vmin=0)

    # thin white separators between cells
    ax.set_xticks(np.arange(-0.5, len(MODE_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(LLM_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.2)
    ax.tick_params(which="minor", length=0)

    rowmax = raw.max(axis=1)
    for i in range(len(LLM_ORDER)):
        for j in range(len(MODE_ORDER)):
            v = raw[i, j]
            strong = disp[i, j] > 0.62 * disp.max()
            ax.text(j, i, str(v) if v > 0 else "·",
                    ha="center", va="center",
                    color="white" if strong else INK,
                    fontsize=10.5,
                    fontweight="bold" if v == rowmax[i] and v > 0 else "normal")

    ax.set_xticks(range(len(MODE_ORDER)))
    ax.set_xticklabels([MODE_LABEL[m] for m in MODE_ORDER], fontsize=9.5)
    ax.set_yticks(range(len(LLM_ORDER)))
    ax.set_yticklabels([LLM_SHORT[l] for l in LLM_ORDER], fontsize=10)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.015)
    cbar.set_label(r"$\log_{10}(\mathrm{count}+1)$", fontsize=9)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=2)
    fig.tight_layout()
    out = OUT_DIR / "fig_failure_heatmap.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))   # vector copy (LNCS prefers vector line-art)
    plt.close(fig)
    print(f"wrote {out}  (bold = per-LLM dominant mode)")


# ---------------------------------------------------------------------------
# Figure 4 — RR-09 prompt-sensitivity ablation (NEW)
# ---------------------------------------------------------------------------
def fig4():
    data = json.loads(RR09_FILE.read_text(encoding="utf-8"))
    prompts = ["neutral", "cooperative", "equilibrium"]
    pretty = {"neutral": "Neutral (default)", "cooperative": "Cooperative-framed",
              "equilibrium": "Equilibrium-framed"}
    # bar shade per prompt (sequential within a neutral hue)
    pcolor = {"neutral": "#94a3b8", "cooperative": "#5b9bd5", "equilibrium": "#22405e"}

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    x = np.arange(len(LLM_ORDER))
    w = 0.26
    for k, prompt in enumerate(prompts):
        ys = [data[prompt][llm]["mean_A0_advantage_above_fair"] or 0.0 for llm in LLM_ORDER]
        bars = ax.bar(x + (k - 1) * w, ys, w, color=pcolor[prompt],
                      edgecolor="white", linewidth=0.7, zorder=3, label=pretty[prompt])
        for b, yv in zip(bars, ys):
            if abs(yv) > 0.02:
                ax.annotate(f"{yv*100:.0f}", (b.get_x() + b.get_width()/2, b.get_height()),
                            xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8, color=INK)

    # B&F SPE for THIS cell (N=3, δ=0.5) is +50 pp; none of the prompts reaches it
    spe = bf_cell(3, 0.5)
    ax.axhline(spe, ls=(0, (5, 3)), lw=1.2, color="#b08968", zorder=2)
    ax.text(len(LLM_ORDER) - 0.55, spe + 0.008, f"Baron–Ferejohn SPE, N=3 (+{spe*100:.0f} pp)",
            ha="right", va="bottom", fontsize=8.4, color="#8a6d4f", style="italic")

    # highlight gemini's resistance
    gi = LLM_ORDER.index("gemini-2.5-flash")
    ax.annotate("only Gemini resists\nequilibrium framing",
                xy=(gi + w, data["equilibrium"]["gemini-2.5-flash"]["mean_A0_advantage_above_fair"]),
                xytext=(gi + 0.7, 0.40), fontsize=8.8, color=INK, ha="left",
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0,
                                connectionstyle="arc3,rad=-0.2"))

    ax.axhline(0, color="#9aa0a6", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([LLM_SHORT[l] for l in LLM_ORDER], rotation=12, ha="right")
    ax.set_ylabel("Proposer A0 advantage above fair")
    ax.set_ylim(-0.03, 0.58)
    style_ax(ax)
    leg = ax.legend(loc="upper left", ncol=1, title="System-prompt framing",
                    title_fontsize=9, alignment="left", frameon=True)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor("none")
    leg.get_frame().set_alpha(0.92)
    fig.tight_layout()
    out = OUT_DIR / "fig_prompt_sensitivity.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))   # vector copy (LNCS prefers vector line-art)
    plt.close(fig)
    print(f"wrote {out}  (NEW: prompt-framing ablation)")


def main():
    print("Loading records...")
    records = load()
    print(f"  {len(records)} episodes")
    fig1(records)
    fig2(records)
    fig3(records)
    fig4()
    # number-free filenames (LaTeX owns figure numbers); drop any stale files.
    # Both .png (raster proof) and .pdf (vector, used by the LNCS build) are kept.
    keep = {"fig_difficulty_response", "fig_proposer_extraction",
            "fig_failure_heatmap", "fig_prompt_sensitivity"}
    for p in list(OUT_DIR.glob("*.png")) + list(OUT_DIR.glob("*.pdf")):
        if p.stem not in keep:
            p.unlink()
            print(f"removed stale {p.name}")
    print("\nDone.", OUT_DIR.resolve())


if __name__ == "__main__":
    main()
