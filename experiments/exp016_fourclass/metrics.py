#!/usr/bin/env python3
"""exp016 step 4 — Precision/Recall/F1 per class and per axis for the 4-class method, plus emit
candidates for blind RE-LABELING (доразметка): high-impact papers NOT in any gold bucket that the
method most/least confidently scores as originators."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from explore import load_corpus, load_gold

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data/processed/v3/dataset_v3.parquet"
ORIG = "r_after_density"
HI = 0.90       # impact threshold (top-10%)
THR = 0.77      # originator threshold (Youden J from finalize.py)


def prf(y_true, y_pred, label):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary",
                                                 pos_label=1, zero_division=0)
    tp = int(((y_true == 1) & (y_pred == 1)).sum()); fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum()); tn = int(((y_true == 0) & (y_pred == 0)).sum())
    print(f"  {label:24s} P={p:.2f} R={r:.2f} F1={f:.2f}  (TP={tp} FP={fp} FN={fn} TN={tn})")
    return dict(precision=round(p, 3), recall=round(r, 3), f1=round(f, 3),
                tp=tp, fp=fp, fn=fn, tn=tn)


def main():
    df = load_corpus()
    earth, popd, under = load_gold()
    tmap = dict(zip(pd.read_parquet(DATA, columns=["arxiv_id"]).assign(
        a=lambda x: x["arxiv_id"].astype(str))["a"],
        pd.read_parquet(DATA, columns=["title"])["title"]))
    in_corp = set(df["aidn"])
    me = {a for a in earth if a in in_corp}; mp = {a for a in popd if a in in_corp}
    mu = {a for a in under if a in in_corp}
    df["cls_gold"] = ""
    for s, n in [(mu, "underrated"), (mp, "popular_derivative"), (me, "earth_quaker")]:
        df.loc[df["aidn"].isin(s), "cls_gold"] = n
    df["impact"] = df["cit"]; df["orig"] = df[ORIG]
    df["hi_impact"] = df["impact"] >= HI
    df["hi_orig"] = df["orig"] >= THR

    res = {}
    # ---------- per-axis description ----------
    print("=== PER-AXIS: median percentile of each gold class on each axis ===")
    print(f"  {'class':20s} {'impact pct':>11s} {'originator pct':>15s}")
    res["axis_medians"] = {}
    for c in ["earth_quaker", "popular_derivative", "underrated"]:
        s = df[df["cls_gold"] == c]
        print(f"  {c:20s} {s['impact'].median():>11.0%} {s['orig'].median():>15.0%}  (n={len(s)})")
        res["axis_medians"][c] = {"impact": round(float(s["impact"].median()), 3),
                                  "orig": round(float(s["orig"].median()), 3), "n": len(s)}

    # ---------- binary eq-vs-pd among high-impact: P/R/F1 ----------
    hi = df[df["cls_gold"].isin(["earth_quaker", "popular_derivative"]) & df["hi_impact"]].copy()
    yt = (hi["cls_gold"] == "earth_quaker").astype(int).values
    print(f"\n=== EARTH-QUAKER vs POPULAR-DERIVATIVE among top-10%-cited (n={len(hi)}: "
          f"{yt.sum()} eq / {(yt == 0).sum()} pd); classifier = originator pct >= {THR} ===")
    print(f"  ROC-AUC(originator) = {roc_auc_score(yt, hi['orig'].fillna(hi['orig'].median())):.3f}")
    res["binary_hi_impact"] = {"n": len(hi), "n_eq": int(yt.sum()), "n_pd": int((yt == 0).sum()),
                               "auc": round(float(roc_auc_score(yt, hi["orig"].fillna(hi["orig"].median()))), 3)}
    yp = (hi["orig"] >= THR).astype(int).values
    res["binary_hi_impact"]["earth_class"] = prf(yt, yp, "EARTH-QUAKER (pos)")
    res["binary_hi_impact"]["popular_class"] = prf(1 - yt, 1 - yp, "POPULAR-DERIV (pos)")
    p, r, f, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    print(f"  {'MACRO avg':24s} P={p:.2f} R={r:.2f} F1={f:.2f}   accuracy={(yt == yp).mean():.2f}")
    res["binary_hi_impact"]["macro_f1"] = round(f, 3); res["binary_hi_impact"]["accuracy"] = round(float((yt == yp).mean()), 3)

    print("\n  per-topic (EARTH-QUAKER as positive class):")
    res["per_topic"] = {}
    for t in sorted(hi["topic"].unique()):
        s = hi[hi["topic"] == t]
        yt2 = (s["cls_gold"] == "earth_quaker").astype(int).values
        yp2 = (s["orig"] >= THR).astype(int).values
        if yt2.sum() == 0 or (yt2 == 0).sum() == 0:
            continue
        pp, rr, ff, _ = precision_recall_fscore_support(yt2, yp2, average="binary", zero_division=0)
        try:
            auc = roc_auc_score(yt2, s["orig"].fillna(s["orig"].median()))
        except ValueError:
            auc = float("nan")
        print(f"    {t:7s} P={pp:.2f} R={rr:.2f} F1={ff:.2f} AUC={auc:.3f} (n={len(s)}, {yt2.sum()}eq/{(yt2 == 0).sum()}pd)")
        res["per_topic"][t] = dict(precision=round(pp, 3), recall=round(rr, 3), f1=round(ff, 3), auc=round(float(auc), 3), n=len(s))

    # ---------- 4-cell confusion (all gold) ----------
    def cell(r):
        return ("EARTH" if r["hi_impact"] and r["hi_orig"] else "POPULAR" if r["hi_impact"]
                else "FORGOTTEN" if r["hi_orig"] else "ORDINARY")
    df["cell"] = df.apply(cell, axis=1)
    print("\n=== 4-cell assignment of gold (caveat: no gold exists for FORGOTTEN/ORDINARY) ===")
    for g in ["earth_quaker", "popular_derivative", "underrated"]:
        s = df[df["cls_gold"] == g]; tot = max(len(s), 1)
        cnt = s["cell"].value_counts().to_dict()
        print(f"  {g:20s} " + " ".join(f"{k}:{cnt.get(k, 0)}({cnt.get(k, 0) / tot:.0%})"
              for k in ["EARTH", "POPULAR", "FORGOTTEN", "ORDINARY"]))

    # ---------- emit RE-LABEL candidates (доразметка) ----------
    ung = df[df["hi_impact"] & (df["cls_gold"] == "")].copy()
    ung["title"] = ung["aidn"].map(tmap)
    ung = ung[ung["title"].notna() & (ung["title"].str.len() > 8)]
    relabel = {}
    for t in ["cs.CL", "cs.CV", "cs.LG", "cs.AI"]:
        s = ung[ung["topic"] == t]
        hi_o = s.sort_values("orig", ascending=False).head(15)   # method says EARTH-QUAKER
        lo_o = s.sort_values("orig", ascending=True).head(15)    # method says POPULAR-DERIVATIVE
        relabel[t] = {
            "method_says_earthquaker": [[a, int(y), tmap[a][:80]] for a, y in zip(hi_o["aidn"], hi_o["yr"])],
            "method_says_popular": [[a, int(y), tmap[a][:80]] for a, y in zip(lo_o["aidn"], lo_o["yr"])]}
    (HERE / "candidates_relabel.json").write_text(json.dumps(relabel, indent=2))
    (HERE / "metrics.json").write_text(json.dumps(res, indent=2))
    print(f"\nsaved metrics.json + candidates_relabel.json "
          f"({sum(len(v['method_says_earthquaker']) + len(v['method_says_popular']) for v in relabel.values())} relabel candidates)")


if __name__ == "__main__":
    main()
