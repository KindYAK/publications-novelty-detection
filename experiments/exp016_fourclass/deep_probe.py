#!/usr/bin/env python3
"""Revision probe of the backward analysis (v2). Three questions the first pass missed:

(1) SIMPLER-BEATS-COMPLEX: is the single feature after_density actually BETTER than the 9-feature LOYO
    model (0.759 vs 0.648)? Bootstrap CIs for both + paired difference. If yes, the honest headline model
    is ONE percentile, and the multivariate stack is overfitting at n=142.
(2) FAME CONTAMINATION of the agent labels: agents were blind to OUR features but NOT to fame — they have
    memorized famous papers. Evidence: (a) citations predict agent labels (AUC ~0.85) far better than any
    geometry; (b) their stated reasons say 'influential/widely adopted'; (c) post-knowledge-cutoff papers
    (2025+) are the only truly text-only judgments. Quantify all three + expert-vs-agent agreement on gold,
    especially on UNDERRATED (low-fame prescient picks — if agents reject those, judges need hindsight).
(3) Score distributions for the report (earth vs popular on after_density, thresholds marked).

Outputs probe.json + fig/ci_models.png + fig/fame_probe.png + fig/dist_gold.png."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from explore import load_corpus, load_gold  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "fig"; FIG.mkdir(exist_ok=True)
FCOLS = ["r_after_density", "r_frac_after", "r_prior_nov", "r_n_before",
         "r_nbr_mean", "r_nbr_p90", "r_nbr_max", "r_after_cit", "lead_pct"]
PURE4 = ["r_after_density", "r_frac_after", "r_prior_nov", "r_n_before"]
FAME_WORDS = ["influen", "foundation", "widely", "adopted", "milestone", "seminal", "landmark",
              "famous", "impact", "built upon", "built-upon", "sota", "state-of-the-art", "canonical"]


def boot_auc(y, s, n=4000, seed=0):
    y = np.asarray(y); s = np.asarray(s)
    auc = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return auc, lo, hi


def loyo_oof(X, y, groups, cols):
    Xv = X[cols].values
    pred = np.full(len(y), np.nan)
    for t in np.unique(groups):
        tr, te = groups != t, groups == t
        if len(np.unique(y[tr])) < 2 or te.sum() < 3:
            continue
        m = LogisticRegression(C=1.0, max_iter=2000).fit(Xv[tr], y[tr])
        pred[te] = m.predict_proba(Xv[te])[:, 1]
    return pred


def main():
    df = load_corpus().drop_duplicates("aidn").set_index("aidn")
    lead = pd.read_parquet(HERE / "lead_arxiv.parquet").drop_duplicates("arxiv_id").set_index("arxiv_id")
    df["lead_pct"] = lead["lead_pct"].reindex(df.index)
    earth, popd, under = load_gold()
    inc = set(df.index)
    me = [a for a in earth if a in inc]; mp = [a for a in popd if a in inc]; mu = [a for a in under if a in inc]
    g = df.loc[me + mp].copy(); g["y"] = [1] * len(me) + [0] * len(mp)
    X = g[FCOLS].astype(float); X = X.fillna(X.median())
    y = g["y"].values; groups = g["topic"].values

    # ---------- (1) single feature vs multivariate, with CIs ----------
    a1, lo1, hi1 = boot_auc(y, X["r_after_density"])
    oof9 = loyo_oof(X, y, groups, FCOLS)
    a9, lo9, hi9 = boot_auc(y, oof9)
    oof4 = loyo_oof(X, y, groups, PURE4)
    a4, lo4, hi4 = boot_auc(y, oof4)
    # paired bootstrap: P(single > full9)
    rng = np.random.default_rng(1)
    wins = diffs = 0; dvals = []
    for _ in range(4000):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d = roc_auc_score(y[i], X["r_after_density"].values[i]) - roc_auc_score(y[i], oof9[i])
        dvals.append(d); wins += d > 0; diffs += 1
    p_single_better = wins / diffs
    models = [("after_density\n(1 признак, без обучения)", a1, lo1, hi1, "#1d7a44"),
              ("PURE-4 citation-free\n(LOYO логрег)", a4, lo4, hi4, "#e0a020"),
              ("все 9 признаков\n(LOYO логрег)", a9, lo9, hi9, "#c0392b")]
    fig, ax = plt.subplots(figsize=(8.2, 4.4), constrained_layout=True)
    xs = range(len(models))
    ax.bar(xs, [m[1] for m in models], color=[m[4] for m in models],
           yerr=[[m[1] - m[2] for m in models], [m[3] - m[1] for m in models]], capsize=5)
    for k, m in enumerate(models):
        ax.text(k, m[3] + 0.015, f"{m[1]:.2f}\n[{m[2]:.2f}–{m[3]:.2f}]", ha="center", fontsize=9)
    ax.axhline(0.5, color="#333", ls="--", lw=1)
    ax.set_xticks(list(xs)); ax.set_xticklabels([m[0] for m in models], fontsize=9)
    ax.set_ylim(0.3, 1.0); ax.set_ylabel("AUC (gold: earth vs popular), 95% CI", fontsize=9.5)
    ax.set_title(f"Один признак ЛУЧШЕ всей модели: P(single>full9)={p_single_better:.0%} "
                 f"(bootstrap, n={len(y)})", fontsize=10.5)
    plt.savefig(FIG / "ci_models.png", dpi=120, bbox_inches="tight"); plt.close()

    # ---------- (3) distributions ----------
    fig, ax = plt.subplots(figsize=(8.2, 3.8), constrained_layout=True)
    bins = np.linspace(0, 1, 25)
    ax.hist(g.loc[g.y == 1, "r_after_density"].dropna(), bins=bins, alpha=0.6, color="#c0392b",
            label=f"EARTH-QUAKER (n={len(me)})", density=True)
    ax.hist(g.loc[g.y == 0, "r_after_density"].dropna(), bins=bins, alpha=0.6, color="#2c6fb0",
            label=f"POPULAR-DERIV (n={len(mp)})", density=True)
    ax.axvline(0.77, color="#333", ls="--", lw=1, label="порог 0.77")
    ax.set_xlabel("after_density (within-year перцентиль)", fontsize=9.5)
    ax.set_ylabel("плотность", fontsize=9.5)
    ax.set_title("Распределения by-eye: перекрытие реальное, разделение частичное — вот что значит AUC 0.76",
                 fontsize=10)
    ax.legend(fontsize=8.5)
    plt.savefig(FIG / "dist_gold.png", dpi=120, bbox_inches="tight"); plt.close()

    # ---------- (2) fame contamination of agent labels ----------
    lab = json.loads((HERE / "agent_labels.json").read_text())["papers"]
    cand = {c["id"]: c["_stratum"] for c in json.loads((HERE / "candidates.json").read_text())}
    L = {r["id"]: r for r in lab if r["id"] in inc}
    s = df.loc[list(L)].copy()
    s["y"] = [1 if L[a]["label"] == "originator" else 0 for a in s.index]
    s["strat"] = [cand[a] for a in s.index]
    s["o"] = s["r_after_density"].fillna(s["r_after_density"].median())

    # (a) what predicts the agent label, corpus subset (non-gold)
    ng = s[s.strat != "existing_gold"]
    pred_auc = {}
    for c, nm in [("cit", "citations (fame)"), ("r_after_density", "after_density"), ("r_frac_after", "frac_after")]:
        v = ng[c].fillna(ng[c].median())
        pred_auc[nm] = boot_auc(ng["y"].values, v.values)

    # (b) reason-text audit: how often do ORIGINATOR verdicts cite fame (memorized hindsight)?
    orig_rows = [r for r in lab if r["label"] == "originator"]
    def famey(r):
        txt = " ".join(x.lower() for x in r.get("reasons", []) if x.startswith("+"))
        return any(w in txt for w in FAME_WORDS)
    fame_share = np.mean([famey(r) for r in orig_rows]) if orig_rows else 0.0

    # (c) year buckets: 2025+ is (mostly) past the labelers' knowledge cutoff -> text-only judgment
    ng2 = ng.copy(); ng2["yr"] = ng2["yr"].astype(int)
    buckets = [("≤2023 (знакомая эра)", ng2[ng2.yr <= 2023]), ("2024", ng2[ng2.yr == 2024]),
               ("≥2025 (post-cutoff)", ng2[ng2.yr >= 2025])]
    brows = []
    for nm, b in buckets:
        row = {"bucket": nm, "n": int(len(b)), "orig_rate": round(float(b.y.mean()), 3) if len(b) else None}
        for c, key in [("cit", "auc_cit"), ("r_after_density", "auc_geom")]:
            if len(b) and b.y.nunique() > 1:
                row[key] = round(float(roc_auc_score(b.y, b[c].fillna(b[c].median()))), 3)
            else:
                row[key] = None
        brows.append(row)

    # (d) expert vs agent on the gold slice, by expert bucket (fame gradient: earth famous, underrated not)
    gold_slice = s[s.strat == "existing_gold"]
    exp_cls = {}
    for a in me: exp_cls[a] = "earth"
    for a in mp: exp_cls[a] = "popular"
    for a in mu: exp_cls[a] = "underrated"
    agree = {}
    for a in gold_slice.index:
        e = exp_cls.get(a)
        if e is None:
            continue
        agent_orig = L[a]["label"] == "originator"
        agree.setdefault(e, []).append(agent_orig)
    agree_out = {e: {"n": len(v), "agent_originator_rate": round(float(np.mean(v)), 2)} for e, v in agree.items()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), constrained_layout=True)
    names = list(pred_auc)
    vals = [pred_auc[n][0] for n in names]
    los = [pred_auc[n][0] - pred_auc[n][1] for n in names]
    his = [pred_auc[n][2] - pred_auc[n][0] for n in names]
    ax1.bar(names, vals, yerr=[los, his], capsize=5, color=["#8e44ad", "#1d7a44", "#2c7a4b"])
    for k, n in enumerate(names):
        ax1.text(k, pred_auc[n][2] + 0.015, f"{pred_auc[n][0]:.2f}", ha="center", fontsize=9)
    ax1.axhline(0.5, color="#333", ls="--", lw=1)
    ax1.set_ylim(0.3, 1.0); ax1.set_ylabel("AUC → agent-«оригинатор» (открытый корпус)", fontsize=9)
    ax1.set_title("Что предсказывает вердикт агентов?\nСлава (цитирования) — сильнее всего", fontsize=10)
    xs = range(len(brows))
    w = 0.35
    ax2.bar([x - w / 2 for x in xs], [r["auc_cit"] or 0 for r in brows], w, color="#8e44ad", label="cit → label")
    ax2.bar([x + w / 2 for x in xs], [r["auc_geom"] or 0 for r in brows], w, color="#1d7a44", label="after_density → label")
    for x, r in zip(xs, brows):
        ax2.text(x, 0.02, f"n={r['n']}\norig {r['orig_rate']:.0%}" if r["orig_rate"] is not None else f"n={r['n']}",
                 ha="center", fontsize=8, color="#fff")
    ax2.axhline(0.5, color="#333", ls="--", lw=1)
    ax2.set_xticks(list(xs)); ax2.set_xticklabels([r["bucket"] for r in brows], fontsize=8.5)
    ax2.set_ylim(0, 1.0); ax2.set_title("По эпохам: до/после knowledge cutoff агентов", fontsize=10)
    ax2.legend(fontsize=8.5)
    plt.savefig(FIG / "fame_probe.png", dpi=120, bbox_inches="tight"); plt.close()

    out = {
        "models_ci": {
            "single_after_density": [round(v, 3) for v in (a1, lo1, hi1)],
            "pure4_loyo": [round(v, 3) for v in (a4, lo4, hi4)],
            "full9_loyo": [round(v, 3) for v in (a9, lo9, hi9)],
            "p_single_beats_full9": round(p_single_better, 3),
        },
        "agent_label_predictors_open_corpus": {n: [round(v, 3) for v in pred_auc[n]] for n in pred_auc},
        "fame_word_share_in_originator_reasons": round(float(fame_share), 3),
        "year_buckets_open_corpus": brows,
        "expert_vs_agent_gold": agree_out,
    }
    (HERE / "probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("saved probe.json + fig/ci_models.png + fig/fame_probe.png + fig/dist_gold.png")


if __name__ == "__main__":
    main()
