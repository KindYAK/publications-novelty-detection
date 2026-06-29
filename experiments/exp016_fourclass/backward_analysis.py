#!/usr/bin/env python3
"""Deep interpretability of the BACKWARD originator method: SHAP + ablation + stability.

Target (default): EARTH-QUAKER (1) vs POPULAR-DERIVATIVE (0) — the headline discrimination (both are
high-impact, so citations can't separate them; only the geometry can). With --target originator it uses the
multi-agent originator labels (agent_labels.json) instead, across all impact levels.

Outputs (into fig/): shap_beeswarm, shap_bar, shap_dep_*, ablation, stability_field, plus analysis.json.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import lightgbm as lgb  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from explore import load_corpus, load_gold  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "fig"; FIG.mkdir(exist_ok=True)
LEAD = HERE / "lead_arxiv.parquet"

# feature -> (display label, citation_free?)
FEATS = [
    ("r_after_density", "after_density · плотность волны ПОСЛЕ", True),
    ("r_frac_after",    "frac_after · доля соседей ПОСЛЕ", True),
    ("r_prior_nov",     "prior_nov · новизна vs ДО", True),
    ("r_n_before",      "n_before · сколько было ДО", True),
    ("r_nbr_mean",      "nbr_mean · цитируемость соседей", False),
    ("r_nbr_p90",       "nbr_p90 · топ-сосед цитируемость", False),
    ("r_nbr_max",       "nbr_max · макс цит соседа", False),
    ("r_after_cit",     "after_cit · цит. пришедших ПОСЛЕ", False),
    ("lead_pct",        "lead_years · опережение траектории", True),
]
FCOLS = [f[0] for f in FEATS]


def build():
    df = load_corpus().drop_duplicates("aidn").set_index("aidn")
    lead = pd.read_parquet(LEAD).drop_duplicates("arxiv_id").set_index("arxiv_id")
    df["lead_pct"] = lead["lead_pct"].reindex(df.index)
    return df


def get_xy(df, target):
    earth, popd, under = load_gold()
    if target == "originator":
        lab = json.loads((HERE / "agent_labels.json").read_text())
        m = {r["id"]: (1 if r["label"] == "originator" else 0) for r in lab["papers"]}
        sub = df[df.index.isin(m)].copy()
        sub["y"] = [m[a] for a in sub.index]
    else:  # earth_vs_popular
        inc = set(df.index)
        me = [a for a in earth if a in inc]; mp = [a for a in popd if a in inc]
        sub = df.loc[me + mp].copy()
        sub["y"] = [1] * len(me) + [0] * len(mp)
    X = sub[FCOLS].astype(float)
    X = X.fillna(X.median())
    return X, sub["y"].values, sub["topic"].values, sub


def loyo_auc(X, y, groups, cols):
    Xv = X[cols].values
    pred = np.full(len(y), np.nan)
    for t in np.unique(groups):
        tr, te = groups != t, groups == t
        if len(np.unique(y[tr])) < 2 or te.sum() < 3:
            continue
        m = LogisticRegression(C=1.0, max_iter=2000).fit(Xv[tr], y[tr])
        pred[te] = m.predict_proba(Xv[te])[:, 1]
    ok = ~np.isnan(pred)
    return (roc_auc_score(y[ok], pred[ok]) if len(np.unique(y[ok])) > 1 else float("nan")), int(ok.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="earth_vs_popular", choices=["earth_vs_popular", "originator"])
    args = ap.parse_args()
    tag = args.target
    df = build()
    X, y, groups, sub = get_xy(df, tag)
    print(f"target={tag}: n={len(y)}  positives={int(y.sum())}  features={len(FCOLS)}")

    # ---- honest LOYO AUC (full + ablations) ----
    full_auc, n_eval = loyo_auc(X, y, groups, FCOLS)
    pure = [c for c, (_, _, cf) in zip(FCOLS, FEATS) if cf]
    pure_auc, _ = loyo_auc(X, y, groups, pure)
    single = {}
    for c in FCOLS:
        try:
            single[c] = roc_auc_score(y, X[c])
        except ValueError:
            single[c] = float("nan")
    loo = {}  # leave-one-out: AUC dropping each feature
    for c in FCOLS:
        loo[c] = loyo_auc(X, y, groups, [x for x in FCOLS if x != c])[0]
    print(f"  LOYO AUC: full={full_auc:.3f}  PURE(citation-free)={pure_auc:.3f}  (n_eval={n_eval})")

    # ---- SHAP on a lightgbm fit on all (explains the fitted model) ----
    model = lgb.LGBMClassifier(n_estimators=300, num_leaves=8, learning_rate=0.04,
                               min_child_samples=8, subsample=0.8, colsample_bytree=0.8,
                               reg_lambda=1.0, random_state=0, verbose=-1).fit(X, y)
    expl = shap.TreeExplainer(model)
    sv = expl.shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv     # class-1 contributions
    disp = [f[1] for f in FEATS]
    Xd = X.copy(); Xd.columns = disp

    plt.figure()
    shap.summary_plot(sv, Xd, show=False, max_display=len(FCOLS), color_bar_label="значение признака")
    plt.title(f"SHAP — что толкает к ОРИГИНАТОРУ ({tag})", fontsize=11)
    plt.tight_layout(); plt.savefig(FIG / f"shap_beeswarm_{tag}.png", dpi=120, bbox_inches="tight"); plt.close()

    plt.figure()
    shap.summary_plot(sv, Xd, plot_type="bar", show=False, max_display=len(FCOLS))
    plt.title(f"SHAP важность (среднее |вклад|) — {tag}", fontsize=11)
    plt.tight_layout(); plt.savefig(FIG / f"shap_bar_{tag}.png", dpi=120, bbox_inches="tight"); plt.close()

    mean_abs = np.abs(sv).mean(0)
    order = np.argsort(-mean_abs)
    for c in [FCOLS[order[0]], "r_after_density"]:
        if c not in FCOLS:
            continue
        ci = FCOLS.index(c)
        plt.figure()
        shap.dependence_plot(ci, sv, Xd, show=False, interaction_index=None)
        plt.title(f"SHAP-зависимость: {FEATS[ci][1]}", fontsize=10)
        plt.tight_layout(); plt.savefig(FIG / f"shap_dep_{c}_{tag}.png", dpi=120, bbox_inches="tight"); plt.close()

    # ---- ablation figure ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2), constrained_layout=True)
    items = sorted(loo.items(), key=lambda kv: kv[1])
    labs = [dict(zip(FCOLS, [f[1] for f in FEATS]))[c] for c, _ in items]
    drops = [full_auc - v for _, v in items]
    cols = ["#c0392b" if dict(zip(FCOLS, [f[2] for f in FEATS]))[c] else "#2c6fb0" for c, _ in items]
    ax.barh(labs, drops, color=cols)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("падение LOYO AUC при удалении признака (больше = важнее)", fontsize=9)
    ax.set_title(f"Абляция: вклад каждого признака (красный=citation-free) — full AUC {full_auc:.3f}", fontsize=10)
    plt.savefig(FIG / f"ablation_{tag}.png", dpi=120, bbox_inches="tight"); plt.close()

    # ---- stability by field ----
    rows = []
    for fld in ["cs.CL", "cs.CV", "cs.LG", "cs.AI"]:
        mask = sub["topic"].values == fld
        if mask.sum() >= 8 and len(np.unique(y[mask])) > 1:
            rows.append((fld, roc_auc_score(y[mask], X["r_after_density"].values[mask]), int(mask.sum())))
    fig, ax = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
    if rows:
        ax.bar([r[0] for r in rows], [r[1] for r in rows], color="#2c7a4b")
        for r in rows:
            ax.text(r[0], r[1] + 0.01, f"{r[1]:.2f}\nn={r[2]}", ha="center", fontsize=8)
    ax.axhline(0.5, color="#c0392b", ls="--", lw=1, label="случайность")
    ax.set_ylim(0, 1); ax.set_ylabel("AUC after_density (orig vs deriv)", fontsize=9)
    ax.set_title(f"Стабильность по областям — {tag}", fontsize=10); ax.legend(fontsize=8)
    plt.savefig(FIG / f"stability_field_{tag}.png", dpi=120, bbox_inches="tight"); plt.close()

    out = {"target": tag, "n": int(len(y)), "positives": int(y.sum()), "n_eval": int(n_eval),
           "auc_full": round(full_auc, 3), "auc_pure": round(pure_auc, 3),
           "single_auc": {c: round(v, 3) for c, v in single.items()},
           "leave_one_out_auc": {c: round(v, 3) for c, v in loo.items()},
           "shap_mean_abs": {FCOLS[i]: round(float(mean_abs[i]), 4) for i in range(len(FCOLS))},
           "stability_field": [{"field": f, "auc": round(a, 3), "n": n} for f, a, n in rows]}
    (HERE / f"analysis_{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"  saved analysis_{tag}.json + figures in fig/")
    print(f"  top SHAP: {[FCOLS[i] for i in order[:3]]}")


if __name__ == "__main__":
    main()
