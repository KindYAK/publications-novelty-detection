#!/usr/bin/env python3
"""exp016 step 2 — iterate features/models to MAXIMIZE the citation-free separation of
EARTH-QUAKER vs POPULAR-DERIVATIVE (and vs ordinary high-cited). All inputs citation-free or
neighbor-citedness only; reported AUC is leave-one-TOPIC-out (train 3 fields, test the 4th)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from explore import PURE, STRUCT, load_corpus, load_gold

PURE_GOOD = ["after_density", "frac_after"]                 # the two pure features that favor eq
PURE_GOOD3 = ["after_density", "frac_after", "prior_nov"]
DISCR = ["after_density", "frac_after", "after_cit"]        # + neighbor citedness (not pure)


def loto(d, feats, y, model="lr"):
    """leave-one-topic-out out-of-fold predictions on rank-normed feats r_<f>."""
    rf = [f"r_{c}" for c in feats]
    pred = pd.Series(np.nan, index=d.index)
    for t in d["topic"].unique():
        tr, te = d[d["topic"] != t], d[d["topic"] == t]
        if tr[y].nunique() < 2 or len(te) < 5:
            continue
        med = tr[rf].median()
        Xtr, Xte = tr[rf].fillna(med), te[rf].fillna(med)
        if model == "lr":
            m = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, tr[y])
        else:
            m = HistGradientBoostingClassifier(max_depth=3, max_iter=200,
                                               learning_rate=0.05, min_samples_leaf=8,
                                               random_state=0).fit(Xtr, tr[y])
        pred.loc[te.index] = m.predict_proba(Xte)[:, 1]
    return pred


def auc_of(d, pred, y):
    ok = pred.notna()
    return roc_auc_score(d.loc[ok, y], pred[ok]), ok.sum()


def per_topic(d, pred, y):
    out = []
    for t in sorted(d["topic"].unique()):
        s = d[d["topic"] == t]
        ok = pred.loc[s.index].notna() & s[y].notna()
        sub = s[ok]
        if sub[y].nunique() < 2:
            out.append((t, float("nan"), len(sub)))
            continue
        out.append((t, roc_auc_score(sub[y], pred.loc[sub.index]), len(sub)))
    return out


def main():
    df = load_corpus()
    earth, popd, under = load_gold()
    in_corp = set(df["aidn"])
    me = {a for a in earth if a in in_corp}
    mp = {a for a in popd if a in in_corp}
    df["cls"] = "ordinary"
    df.loc[df["aidn"].isin(mp), "cls"] = "popular_derivative"
    df.loc[df["aidn"].isin(me), "cls"] = "earth_quaker"

    g = df[df["cls"].isin(["earth_quaker", "popular_derivative"])].copy()
    g["y"] = (g["cls"] == "earth_quaker").astype(int)
    hi = g[g["cit"] >= 0.90].copy()

    print(f"=== A) EARTH-QUAKER vs POPULAR-DERIVATIVE, top-10%-cited "
          f"(n={len(hi)}: {hi['y'].sum()} eq / {(hi['y'] == 0).sum()} pd) ===")
    print("    citation baseline AUC = %.3f\n" % roc_auc_score(hi["y"], hi["cit"]))
    zoo = [
        ("after_density alone [PURE, no model]", ["after_density"], "lr"),
        ("PURE_GOOD (after_density+frac_after) [PURE]", PURE_GOOD, "lr"),
        ("PURE_GOOD3 (+prior_nov) [PURE]", PURE_GOOD3, "lr"),
        ("PURE all-4 [PURE]", PURE, "lr"),
        ("DISCR (+after_cit, nbr-cit) [lr]", DISCR, "lr"),
        ("STRUCT all-8 [lr]", STRUCT, "lr"),
        ("STRUCT all-8 [GBM]", STRUCT, "gbm"),
        ("DISCR [GBM]", DISCR, "gbm"),
        ("PURE_GOOD [GBM]", PURE_GOOD, "gbm"),
    ]
    best = None
    for name, feats, mdl in zoo:
        pred = loto(hi, feats, "y", mdl)
        auc, n = auc_of(hi, pred, "y")
        flag = ""
        if best is None or auc > best[1]:
            best = (name, auc, feats, mdl)
            flag = " *"
        print(f"    {name:44s} AUC={auc:.3f}{flag}")
    print(f"\n  BEST: {best[0]}  (AUC={best[1]:.3f})")
    pred = loto(hi, best[2], "y", best[3])
    print("  per-topic AUC (held-out):")
    for t, a, n in per_topic(hi, pred, "y"):
        print(f"    {t:7s} AUC={a:.3f}  (n={n})")

    # B) generalize: earth-quaker vs ORDINARY among top-5% cited (no popular-deriv gold needed)
    print("\n=== B) EARTH-QUAKER vs ORDINARY high-cited (top-5%-cited, gold eq=1 vs rest=0) ===")
    top = df[df["cit"] >= 0.95].copy()
    top["y"] = top["aidn"].isin(me).astype(int)
    print(f"    among {len(top)} top-5%-cited, {top['y'].sum()} are expert earth-quakers")
    for name, feats, mdl in [("after_density alone", ["after_density"], "lr"),
                             ("PURE_GOOD", PURE_GOOD, "lr"),
                             ("STRUCT [GBM]", STRUCT, "gbm")]:
        pred = loto(top, feats, "y", mdl)
        auc, n = auc_of(top, pred, "y")
        print(f"    {name:24s} AUC={auc:.3f}")
    # single-feature reference incl citations
    for c in ["cit"] + STRUCT:
        col = f"r_{c}" if c != "cit" else "cit"
        v = top[col].fillna(top[col].median())
        print(f"      single {c:16s} AUC={roc_auc_score(top['y'], v):.3f}")


if __name__ == "__main__":
    main()
