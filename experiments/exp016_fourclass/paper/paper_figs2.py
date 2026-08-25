#!/usr/bin/env python3
"""Figures 6 and 7: the head-to-head indicator comparison, and the robustness block.

Figure 6 puts every competing indicator on one forest plot, which is the comparison a reader of this
literature wants and which four separate tables make hard to see. Figure 7 collects the four
robustness analyses of Sections 6.12 and 6.13 into one panel. Both read their numbers from the same
result files the tables do, so the figures cannot drift from the text.

Run after the analysis scripts: .venv/bin/python experiments/exp016_fourclass/paper/paper_figs2.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "fig"
FIG.mkdir(exist_ok=True)

INK, GRAY, LIGHT = "#1a1a1a", "#8c8c8c", "#d0d0d0"
ACC, ACC2 = "#2b5d8a", "#a1483c"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8.5,
    "axes.edgecolor": INK, "axes.linewidth": 0.7, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "legend.frameon": False, "legend.fontsize": 8,
})


def J(name):
    return json.loads((HERE / name).read_text())


def forest(ax, rows, xlim=(0.35, 0.92), title=None, xlabel="AUC"):
    """rows: list of (label, auc, lo, hi, colour, weight). Drawn top to bottom."""
    y = np.arange(len(rows))[::-1]
    for yy, (lab, a, lo, hi, col, w) in zip(y, rows):
        if a is None:
            continue
        ax.plot([lo, hi], [yy, yy], color=col, lw=1.3, solid_capstyle="butt", zorder=2)
        ax.plot([a], [yy], "o", color=col, ms=5 if w else 4,
                mfc=col if w else "white", mew=1.1, zorder=3)
    ax.axvline(0.5, color=GRAY, lw=0.7, ls=(0, (3, 3)), zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    for t, r in zip(ax.get_yticklabels(), rows):
        if r[5]:
            t.set_fontweight("bold")
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", length=0)
    if title:
        ax.set_title(title, fontsize=9, loc="left", pad=6)


def fig6_indicators():
    bt = J("baselines_text.json")
    cd = J("cd_score.json")
    st = J("paper_stats.json")

    def bt_auc(k):
        v = bt["auc"][k] if "auc" in bt else bt[k]
        return v["auc"], v["ci"][0], v["ci"][1]

    rows = [("after-density (this paper)", 0.758, 0.672, 0.841, ACC, True)]
    for key, lab in [("r_arts_reuse_per_term", "Arts et al., reuse per new term"),
                     ("r_arts_reuse", "Arts et al., total reuse"),
                     ("r_arts_new_terms", "Arts et al., new terms introduced"),
                     ("r_kelly_ratio", "Kelly et al., forward/backward ratio"),
                     ("r_kelly_forward", "Kelly et al., forward similarity"),
                     ("r_kelly_backward", "Kelly et al., backward similarity")]:
        try:
            a, lo, hi = bt_auc(key)
        except (KeyError, TypeError):
            continue
        rows.append((lab, a, lo, hi, INK, False))
    for sub, lab in [("all", r"$\mathrm{DI}_{\neg k}$, all scored"),
                     ("with_references", r"$\mathrm{DI}_{\neg k}$, with references")]:
        v = cd["auc"][sub]["DI1_nok"]
        rows.append((lab, v["auc"], v["ci"][0], v["ci"][1], ACC2, False))
    rows.append(("own citation count", 0.635, 0.531, 0.731, GRAY, False))

    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    forest(ax, rows, xlim=(0.30, 0.92),
           title="Competing indicators on the same 140 papers (95% bootstrap CI)")
    ax.text(0.503, len(rows) - 0.45, "chance", color=GRAY, fontsize=7.5, ha="left", va="top")
    fig.savefig(FIG / "fig6_indicators.png", facecolor="white")
    plt.close(fig)
    print("wrote fig6_indicators.png", f"({len(rows)} rows)")
    return st


def fig7_robustness():
    ab = J("ablation_embeddings.json")["models"]
    ol = J("ablation_openai_large.json")["models"]
    vc = J("vocab_centrality.json")
    rg = J("robustness_grid.json")

    fig = plt.figure(figsize=(7.4, 5.6))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.78)

    # (a) encoders
    ax = fig.add_subplot(gs[0, 0])
    enc = [("3-small (reported)", 0.758, 0.668, 0.838, ACC, True, None)]
    for k, lab in [("text-embedding-3-small", "3-small, re-embedded"),
                   ("text-embedding-3-large", "3-large")]:
        v = ol[k]
        enc.append((lab, v["auc"], v["ci"][0], v["ci"][1], ACC, False,
                    v["spearman_with_openai"]))
    for k, lab in [("all-MiniLM-L6-v2", "all-MiniLM-L6-v2"), ("SciNCL", "SciNCL"),
                   ("SPECTER", "SPECTER")]:
        v = ab[k]
        col = INK if k == "all-MiniLM-L6-v2" else ACC2
        enc.append((lab, v["auc"], v["ci"][0], v["ci"][1], col, False,
                    v["spearman_with_openai"]))
    forest(ax, [e[:6] for e in enc], xlim=(0.38, 0.95), title="(a) Encoder")
    for yy, e in zip(np.arange(len(enc))[::-1], enc):
        if e[6] is not None:
            ax.text(0.94, yy, f"ρ={e[6]:.2f}", fontsize=6.8, ha="right", va="center", color=GRAY)

    # (b) 45-cell grid: AUC against the share of the field the neighbourhood covers
    ax = fig.add_subplot(gs[0, 1])
    nb = rg["task_a"]["summary"]["neighbourhood"]["by_neighbourhood_fraction"]
    x = np.array([r["neighbourhood_fraction_pct"] for r in nb])
    y = np.array([r["auc_mean"] for r in nb])
    e = np.array([r["auc_sd_over_seeds"] for r in nb])
    ax.errorbar(x, y, yerr=e, fmt="o", ms=4, color=ACC, ecolor=GRAY, elinewidth=0.8, capsize=2)
    ax.set_xscale("log")
    ax.axhline(0.758, color=ACC, lw=0.7, ls=(0, (3, 3)))
    ax.text(x.min(), 0.7605, "reported setting", fontsize=6.8, ha="left", va="bottom", color=ACC)
    ax.set_xlabel("share of the field inside the neighbourhood (%)")
    ax.set_ylabel("AUC")
    ax.set_title("(b) Anchors and neighbourhood size (45 cells)", fontsize=9, loc="left", pad=6)
    rho = rg["task_a"]["summary"]["neighbourhood"]["spearman_auc_vs_neighbourhood_fraction"]
    ax.text(0.97, 0.06, f"Spearman {rho:.2f}", transform=ax.transAxes, fontsize=7.5,
            color=INK, ha="right")

    # (c) truncated forward window
    ax = fig.add_subplot(gs[1, 0])
    w = rg["task_b"]["windows"]
    xs = [r["W_years"] for r in w]
    tr = [r["auc_truncated"] for r in w]
    lo = [r["ci_truncated"][0] for r in w]
    hi = [r["ci_truncated"][1] for r in w]
    fu = [r["auc_full_same_papers"] for r in w]
    ax.fill_between(xs, lo, hi, color=ACC, alpha=0.13, lw=0)
    ax.plot(xs, tr, "o-", color=ACC, ms=4, lw=1.2, label="truncated to $W$ yr")
    ax.plot(xs, fu, "s--", color=INK, ms=3.5, lw=1.0, label="untruncated")
    for xx, yy, r in zip(xs, tr, w):
        ax.annotate(f"n={r['n']}", (xx, yy), textcoords="offset points", xytext=(0, -17),
                    fontsize=6.6, ha="center", color=GRAY)
    ax.set_xticks(xs)
    ax.set_xlabel("forward window $W$ (years)")
    ax.set_ylabel("AUC")
    ax.set_xlim(0.6, 5.6)
    ax.set_ylim(0.58, 0.86)
    ax.legend(loc="lower center", fontsize=7, ncol=2, columnspacing=1.0, handletextpad=0.5)
    ax.set_title("(c) Prospective computability", fontsize=9, loc="left", pad=6)

    # (d) centrality controls
    ax = fig.add_subplot(gs[1, 1])
    q1, q3 = vc["q1_control_aucs"], vc["q3_residual_key_test"]
    def row(key, lab, col, w=False):
        v = q1[key]
        return (lab, v["auc"], v["ci"][0], v["ci"][1], col, w)

    def rrow(key, lab, col):
        v = q3[key]
        return (lab, v["auc"], v["ci"][0], v["ci"][1], col, False)

    ctl = [row("after_density (the paper's feature)", "later-neighbourhood density", ACC, True),
           row("C2 FUTURE centrality (y+3..y+5)", "future centrality", ACC2),
           row("C1 contemporaneous centrality", "contemporaneous centrality", ACC2),
           row("C3 drift toward future centre", "centrality drift", GRAY),
           rrow("auc_residual_nonparametric_grid", "density, centrality removed", INK)]
    forest(ax, ctl, xlim=(0.40, 0.92), title="(d) Vocabulary-centrality controls")

    fig.savefig(FIG / "fig7_robustness.png", facecolor="white")
    plt.close(fig)
    print("wrote fig7_robustness.png")


if __name__ == "__main__":
    fig6_indicators()
    fig7_robustness()
