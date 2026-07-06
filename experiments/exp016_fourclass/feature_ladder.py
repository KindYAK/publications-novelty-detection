#!/usr/bin/env python3
"""Greedy forward selection: which features ACTUALLY add anything on top of the best single one?

Answers «выдели топ 2-5 фич, которые что-то докидывают». Candidates = 9 original geometric features +
3 new era-normalized clique-timing ones (r_fm=first_mover pct, r_wl=wake_lag pct, ew=excess_wake).
Two regimes: expert gold (earth vs popular) and agent-labeled hi-impact corpus-only. All model AUCs are
LOYO out-of-fold (logistic); single features are raw AUC (monotone, no fit). Bootstrap CIs on each step.
Saves ladder.json + fig/feature_ladder.png."""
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
OLD = ["r_after_density", "r_frac_after", "r_prior_nov", "r_n_before",
       "r_nbr_mean", "r_nbr_p90", "r_nbr_max", "r_after_cit", "lead_pct"]
NEW = ["r_fm", "r_wl", "ew"]
DISP = {"r_after_density": "after_density", "r_frac_after": "frac_after", "r_prior_nov": "prior_nov",
        "r_n_before": "n_before", "r_nbr_mean": "nbr_mean", "r_nbr_p90": "nbr_p90", "r_nbr_max": "nbr_max",
        "r_after_cit": "after_cit", "lead_pct": "lead_years",
        "r_fm": "first_mover*", "r_wl": "wake_lag*", "ew": "excess_wake*"}


def boot(y, s, n=3000, seed=0):
    y = np.asarray(y); s = np.asarray(s)
    auc = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        v.append(roc_auc_score(y[i], s[i]))
    return auc, *np.percentile(v, [2.5, 97.5])


def loyo(X, y, groups, cols):
    Xv = X[cols].values
    p = np.full(len(y), np.nan)
    for t in np.unique(groups):
        tr, te = groups != t, groups == t
        if len(np.unique(y[tr])) < 2 or te.sum() < 3:
            continue
        m = LogisticRegression(C=1.0, max_iter=2000).fit(Xv[tr], y[tr])
        p[te] = m.predict_proba(Xv[te])[:, 1]
    ok = ~np.isnan(p)
    return p, ok


def greedy(X, y, groups, cands, start, steps=4):
    chosen = [start]
    p, ok = loyo(X, y, groups, chosen) if len(chosen) > 1 else (X[start].values, np.ones(len(y), bool))
    ladder = [{"added": start, "feats": list(chosen), "auc": round(float(roc_auc_score(y, X[start])), 3)}]
    for _ in range(steps):
        best, bauc = None, -1
        for c in cands:
            if c in chosen:
                continue
            p, ok = loyo(X, y, groups, chosen + [c])
            a = roc_auc_score(y[ok], p[ok])
            if a > bauc:
                best, bauc = c, a
        chosen.append(best)
        ladder.append({"added": best, "feats": list(chosen), "auc": round(float(bauc), 3)})
    return ladder


def main():
    df = load_corpus().drop_duplicates("aidn").set_index("aidn")
    lead = pd.read_parquet(HERE / "lead_arxiv.parquet").drop_duplicates("arxiv_id").set_index("arxiv_id")
    df["lead_pct"] = lead["lead_pct"].reindex(df.index)
    cl = pd.read_parquet(HERE / "clique_norm.parquet")
    for c in NEW:
        df[c] = cl[c].reindex(df.index)

    earth, popd, under = load_gold()
    lab = {r["id"]: r for r in json.loads((HERE / "agent_labels.json").read_text())["papers"]}
    cand = {c["id"]: c["_stratum"] for c in json.loads((HERE / "candidates.json").read_text())}
    inc = set(df.index)
    ALL = OLD + NEW

    def prep(ids, ys):
        sub = df.loc[ids].copy()
        X = sub[ALL].astype(float); X = X.fillna(X.median())
        return X, np.asarray(ys), sub["topic"].values

    me = [a for a in earth if a in inc]; mp = [a for a in popd if a in inc]
    Xg, yg, gg = prep(me + mp, [1] * len(me) + [0] * len(mp))
    hi_ids = [a for a in lab if cand.get(a) != "existing_gold" and a in inc
              and pd.notna(df.loc[a, "cit"]) and df.loc[a, "cit"] >= 0.90]
    Xh, yh, gh = prep(hi_ids, [1 if lab[a]["label"] == "originator" else 0 for a in hi_ids])

    results = {}
    for name, (X, y, g) in [("gold_earth_vs_popular", (Xg, yg, gg)),
                            ("agent_hi_impact_corpus", (Xh, yh, gh))]:
        singles = {c: round(float(roc_auc_score(y, X[c])), 3) for c in ALL}
        start = max(singles, key=singles.get)
        lad = greedy(X, y, g, ALL, start)
        # CI on start and on the best ladder step
        a0 = boot(y, X[start].values)
        best_step = max(lad, key=lambda r: r["auc"])
        p, ok = loyo(X, y, g, best_step["feats"]) if len(best_step["feats"]) > 1 else (X[start].values, np.ones(len(y), bool))
        ab = boot(y[ok], p[ok])
        results[name] = {"n": int(len(y)), "pos": int(y.sum()), "singles": singles,
                         "ladder": lad, "start_ci": [round(v, 3) for v in a0],
                         "best_ci": [round(v, 3) for v in ab],
                         "best_feats": best_step["feats"]}
        print(f"\n=== {name} (n={len(y)}, pos={int(y.sum())}) ===")
        print("  top-5 single:", sorted(singles.items(), key=lambda kv: -kv[1])[:5])
        for r in lad:
            print(f"  +{DISP[r['added']]:16s} -> AUC {r['auc']:.3f}   ({len(r['feats'])} feats)")

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), constrained_layout=True)
    titles = {"gold_earth_vs_popular": "GOLD: earth vs popular (экспертные метки)",
              "agent_hi_impact_corpus": "Корпус hi-impact (agent-метки, слава контролир.)"}
    for ax, name in zip(axes, results):
        lad = results[name]["ladder"]
        xs = range(len(lad))
        ax.plot(xs, [r["auc"] for r in lad], marker="o", lw=1.8,
                color="#2c3e6b")
        for k, r in enumerate(lad):
            ax.annotate(("+" if k else "") + DISP[r["added"]], (k, r["auc"]), fontsize=8,
                        xytext=(0, 8 if k % 2 == 0 else -14), textcoords="offset points", ha="center",
                        color="#1d7a44" if r["added"] in NEW else "#333")
        ax.axhline(lad[0]["auc"], color="#c0392b", ls=":", lw=1, label=f"старт ({DISP[lad[0]['added']]})")
        ax.axhline(0.5, color="#999", ls="--", lw=0.8)
        ax.set_ylim(0.35, 0.95)
        ax.set_xlabel("шаг жадного добавления", fontsize=9)
        ax.set_ylabel("LOYO OOF AUC", fontsize=9)
        ax.set_title(titles[name] + f"  n={results[name]['n']}", fontsize=9.5)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.suptitle("Жадная лестница признаков: что реально докидывает? (* = новые клика-фичи, зелёные)", fontsize=11)
    plt.savefig(FIG / "feature_ladder.png", dpi=120, bbox_inches="tight"); plt.close()

    (HERE / "ladder.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print("\nsaved ladder.json + fig/feature_ladder.png")


if __name__ == "__main__":
    main()
