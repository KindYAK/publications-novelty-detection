#!/usr/bin/env python3
"""exp016 step 3 — the UNIFIED 4-class method, final.

ONE method, two citation-free-style axes computed for every arXiv paper from abstract embeddings
+ dates (+ the paper's own citations only for the impact axis):

  ORIGINATOR axis  (citation-free FEATURE): r_after_density = within-year/topic percentile of
                   after_density = mean top-20 cosine similarity to abstract-neighbors published
                   AFTER it. High = the paper left a dense semantic "wake" (a new sub-field grew
                   right where it sat). ZERO citation counts used. Backed by frac_after/prior_nov.
  IMPACT axis      within-year/topic percentile of the paper's OWN citation count.

Split each axis at a threshold -> 4 classes:
  EARTH-QUAKER       hi impact & hi originator   (opened ground AND the field followed)
  POPULAR-DERIVATIVE hi impact & lo originator   (heavily used, but no new ground: tool/benchmark/variant)
  FORGOTTEN-PIONEER  lo impact & hi originator   (opened ground, field didn't follow)  [candidates only]
  ORDINARY           lo impact & lo originator

Validated against per-topic GOLDEN BUCKETS (blind expert nominations). Headline: among
high-impact papers, the citation-free originator axis separates EARTH-QUAKER from
POPULAR-DERIVATIVE where the paper's own citations are near-useless.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from explore import STRUCT, load_corpus, load_gold

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data/processed/v3/dataset_v3.parquet"
ORIG = "r_after_density"          # the citation-free originator axis
HI = 0.90                         # impact threshold (top-10% within year/topic)


def youden_thr(y, score):
    fpr, tpr, thr = roc_curve(y, score)
    return thr[np.argmax(tpr - fpr)]


def main():
    df = load_corpus()
    earth, popd, under = load_gold()
    titles = (pd.read_parquet(DATA, columns=["arxiv_id", "title", "year"])
              .assign(arxiv_id=lambda x: x["arxiv_id"].astype(str)))
    tmap = dict(zip(titles["arxiv_id"], titles["title"]))

    in_corp = set(df["aidn"])
    me = {a for a in earth if a in in_corp}
    mp = {a for a in popd if a in in_corp}
    mu = {a for a in under if a in in_corp}
    df["cls_gold"] = ""
    df.loc[df["aidn"].isin(mu), "cls_gold"] = "underrated"
    df.loc[df["aidn"].isin(mp), "cls_gold"] = "popular_derivative"
    df.loc[df["aidn"].isin(me), "cls_gold"] = "earth_quaker"

    # ---------- axes ----------
    df["impact"] = df["cit"]
    df["orig"] = df[ORIG]
    df["hi_impact"] = df["impact"] >= HI

    res = {"n_corpus": int(len(df)), "matched": {"earth_quaker": len(me),
            "popular_derivative": len(mp), "underrated": len(mu)}}

    # ---------- HEADLINE: eq vs pd among high-impact ----------
    g = df[df["cls_gold"].isin(["earth_quaker", "popular_derivative"])].copy()
    g["y"] = (g["cls_gold"] == "earth_quaker").astype(int)
    hi = g[g["hi_impact"]].copy()
    auc_orig = roc_auc_score(hi["y"], hi["orig"].fillna(hi["orig"].median()))
    auc_cit = roc_auc_score(hi["y"], hi["impact"])
    # 2-feature citation-free-ish blend, leave-one-topic-out, per-fold AUC averaged (honest)
    feats = ["r_after_density", "r_frac_after", "r_after_cit"]
    perfold = []
    for t in hi["topic"].unique():
        tr, te = hi[hi["topic"] != t], hi[hi["topic"] == t]
        if tr["y"].nunique() < 2 or te["y"].nunique() < 2:
            continue
        med = tr[feats].median()
        m = LogisticRegression(C=1.0, max_iter=3000).fit(tr[feats].fillna(med), tr["y"])
        p = m.predict_proba(te[feats].fillna(med))[:, 1]
        perfold.append((roc_auc_score(te["y"], p), len(te)))
    blend_auc = np.average([a for a, _ in perfold], weights=[n for _, n in perfold])
    print(f"=== HEADLINE: EARTH-QUAKER vs POPULAR-DERIVATIVE, top-10% impact "
          f"(n={len(hi)}: {hi['y'].sum()} eq / {(hi['y'] == 0).sum()} pd) ===")
    print(f"  own-citation percentile   AUC = {auc_cit:.3f}   <- the obvious baseline")
    print(f"  ORIGINATOR (after_density)AUC = {auc_orig:.3f}   <- citation-free, SINGLE feature")
    print(f"  citation-free blend (LOTO)AUC = {blend_auc:.3f}  (3-feat, per-fold avg)")
    res["headline_eq_vs_pd_hi_impact"] = {"n": len(hi), "n_eq": int(hi["y"].sum()),
        "n_pd": int((hi["y"] == 0).sum()), "auc_citations": round(auc_cit, 3),
        "auc_originator": round(auc_orig, 3), "auc_blend_loto": round(float(blend_auc), 3)}
    print("  per-topic (originator single-feature AUC):")
    res["headline_per_topic"] = {}
    for t in sorted(hi["topic"].unique()):
        s = hi[hi["topic"] == t]
        if s["y"].nunique() < 2:
            continue
        a = roc_auc_score(s["y"], s["orig"].fillna(s["orig"].median()))
        ac = roc_auc_score(s["y"], s["impact"])
        print(f"    {t:7s} originator AUC={a:.3f}  vs citations AUC={ac:.3f}  "
              f"(n={len(s)}: {s['y'].sum()}eq/{(s['y'] == 0).sum()}pd)")
        res["headline_per_topic"][t] = {"auc_orig": round(a, 3), "auc_cit": round(ac, 3),
                                        "n": len(s), "n_eq": int(s["y"].sum())}

    # ---------- originator threshold + 4-class confusion on gold ----------
    thr = youden_thr(hi["y"], hi["orig"].fillna(hi["orig"].median()))
    df["hi_orig"] = df["orig"] >= thr
    res["orig_threshold_pct"] = round(float(thr), 3)
    print(f"\n  originator-axis split at within-year pct >= {thr:.2f} (Youden J on eq-vs-pd)")

    def cell(r):
        return ("EARTH-QUAKER" if r["hi_impact"] and r["hi_orig"] else
                "POPULAR-DERIV" if r["hi_impact"] and not r["hi_orig"] else
                "FORGOTTEN-PION" if (not r["hi_impact"]) and r["hi_orig"] else "ORDINARY")
    df["cell"] = df.apply(cell, axis=1)

    print("\n=== 4-class confusion: where each GOLD bucket lands (row=gold, col=method cell) ===")
    cells = ["EARTH-QUAKER", "POPULAR-DERIV", "FORGOTTEN-PION", "ORDINARY"]
    res["confusion"] = {}
    for gold in ["earth_quaker", "popular_derivative", "underrated"]:
        sub = df[df["cls_gold"] == gold]
        row = {c: int((sub["cell"] == c).sum()) for c in cells}
        res["confusion"][gold] = row
        tot = max(len(sub), 1)
        print(f"  {gold:20s} n={len(sub):3d} | " +
              " ".join(f"{c.split('-')[0][:5]}:{row[c]:2d}({row[c] / tot:.0%})" for c in cells))
    # key precision: of gold-eq that ARE high-impact, how many land in EARTH-QUAKER cell?
    eq_hi = df[(df["cls_gold"] == "earth_quaker") & df["hi_impact"]]
    pd_hi = df[(df["cls_gold"] == "popular_derivative") & df["hi_impact"]]
    eq_recall = (eq_hi["cell"] == "EARTH-QUAKER").mean()
    pd_recall = (pd_hi["cell"] == "POPULAR-DERIV").mean()
    print(f"\n  among HIGH-IMPACT gold: {eq_recall:.0%} of earth-quakers -> EARTH-QUAKER cell; "
          f"{pd_recall:.0%} of popular-derivatives -> POPULAR-DERIV cell")
    res["hi_impact_cell_recall"] = {"earth_quaker": round(float(eq_recall), 3),
                                    "popular_derivative": round(float(pd_recall), 3)}

    # ---------- originator as a corpus-wide "find breakthroughs" axis ----------
    exp_orig = df.loc[df["cls_gold"] == "earth_quaker", "orig"]
    print(f"\n  expert earth-quakers' originator percentile: median={exp_orig.median():.0%}, "
          f"top-10%-recall={(exp_orig >= 0.90).mean():.0%}, top-25%={(exp_orig >= 0.75).mean():.0%}")
    res["expert_orig_recall"] = {"median_pct": round(float(exp_orig.median()), 3),
        "recall_top10": round(float((exp_orig >= 0.90).mean()), 3),
        "recall_top25": round(float((exp_orig >= 0.75).mean()), 3)}

    # ---------- DIG golden buckets per topic per class ----------
    rng = np.random.RandomState(0)
    buckets = {}
    for topic in ["cs.CL", "cs.CV", "cs.LG", "cs.AI"]:
        sub = df[df["topic"] == topic].copy()
        sub["title"] = sub["aidn"].map(tmap).fillna("")
        b = {}
        # EARTH-QUAKER & POPULAR-DERIV: the matched expert gold in this topic, top by impact
        for name, ids in [("earth_quaker", me), ("popular_derivative", mp)]:
            s = sub[sub["aidn"].isin(ids)].sort_values("impact", ascending=False)
            b[name] = [[a, int(y), tmap.get(a, "")[:70], round(float(o), 2)]
                       for a, y, o in zip(s["aidn"], s["yr"], s["orig"]) if tmap.get(a)][:8]
        # FORGOTTEN-PIONEER candidates: hi originator, LOW impact (<=30th pct), dug from corpus.
        # Require >=4y to accrue citations (drop 2022+ age-artifacts) and exclude surveys/proceedings.
        sub["tl"] = sub["title"].str.lower()
        not_survey = ~sub["tl"].str.contains("survey|overview|review|proceedings|workshop|tutorial", na=False)
        fp = sub[(sub["orig"] >= 0.97) & (sub["impact"] <= 0.30) & (sub["n_before"] >= 5)
                 & (sub["yr"] <= 2021) & not_survey]
        fp = fp.sort_values(["orig", "after_cit"], ascending=False)
        b["forgotten_pioneer_candidates"] = [
            [a, int(y), tmap.get(a, "")[:70], round(float(o), 2), round(float(c), 2)]
            for a, y, o, c in zip(fp["aidn"], fp["yr"], fp["orig"], fp["impact"])
            if tmap.get(a)][:6]
        # ORDINARY: random lo/lo with a title
        od = sub[(sub["impact"] <= 0.50) & (sub["orig"] <= 0.50) & (sub["aidn"].map(tmap).notna())]
        od = od.sample(min(4, len(od)), random_state=0)
        b["ordinary"] = [[a, int(y), tmap.get(a, "")[:70]] for a, y in zip(od["aidn"], od["yr"]) if tmap.get(a)]
        buckets[topic] = b

    (HERE / "results.json").write_text(json.dumps(res, indent=2))
    (HERE / "golden_examples.json").write_text(json.dumps(buckets, indent=2))
    print(f"\nsaved results.json + golden_examples.json")
    print("\n--- sample dug FORGOTTEN-PIONEER candidates (hi originator, low citations) ---")
    for topic in ["cs.CL", "cs.CV", "cs.LG", "cs.AI"]:
        for a, y, t, o, c in buckets[topic]["forgotten_pioneer_candidates"][:3]:
            print(f"  [{topic}] {y} orig={o} citpct={c}  {t}")


if __name__ == "__main__":
    main()
