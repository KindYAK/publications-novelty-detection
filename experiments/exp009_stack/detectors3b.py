#!/usr/bin/env python3
"""exp009 — F1 push: ensembles + train-tuned flag rates (no test-year tuning)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detectors3 import build3, STAGES, RANKABLE, YEARS  # noqa: E402
from stack import rank_norm  # noqa: E402


def run(df, feats, target, mode, stage):
    sub = df[df["year"].isin(YEARS)].copy()
    sub = rank_norm(sub, [f for f in feats if f in RANKABLE])
    preds = pd.Series(np.nan, index=sub.index)
    qbest = {}
    for hold in YEARS:
        tr, te = sub[sub["year"] != hold], sub[sub["year"] == hold]
        Xtr = tr[feats].values.astype(float)
        Xte = te[feats].values.astype(float)
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isnan(med), 0, med)
        Xtr = np.where(np.isnan(Xtr), med, Xtr)
        Xte = np.where(np.isnan(Xte), med, Xte)
        ms = []
        if "h" in mode:
            ms.append(HistGradientBoostingClassifier(max_depth=4, max_iter=500,
                      learning_rate=0.04, random_state=0).fit(Xtr, tr[target].values))
        if "H" in mode:
            ms.append(HistGradientBoostingClassifier(max_depth=2, max_iter=400,
                      learning_rate=0.06, random_state=1).fit(Xtr, tr[target].values))
        if "l" in mode:
            ms.append(LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced")
                      .fit(Xtr, tr[target].values))
        ptr = np.mean([m.predict_proba(Xtr)[:, 1] for m in ms], axis=0)
        pte = np.mean([m.predict_proba(Xte)[:, 1] for m in ms], axis=0)
        rtr = pd.Series(ptr).rank(pct=True).values
        cand = np.linspace(0.02, 0.6, 59)
        f1s = [f1_score(tr[target].values, rtr >= 1 - q) for q in cand]
        qbest[hold] = cand[int(np.argmax(f1s))]
        preds.loc[te.index] = pte
    sub = sub.assign(p=preds)
    flags = []
    for y in YEARS:
        g = sub[sub["year"] == y]
        flags.append(g["p"].rank(pct=True) >= 1 - qbest[y])
    flag = pd.concat(flags).reindex(sub.index)
    yt, yf = sub[target].values, flag.values
    print(f"  {target:10s} {stage:3s} {mode:4s} F1={f1_score(yt, yf):.3f} "
          f"P={precision_score(yt, yf):.1%} R={recall_score(yt, yf):.1%} flag={yf.mean():.1%}")
    return f1_score(yt, yf)


def main():
    df = build3()
    best = {}
    for tgt in ["gold", "trash_abs", "trash", "gold_abs"]:
        for stage in ["t2", "t3"]:
            feats = [f for f in STAGES[stage] if f in df.columns]
            for mode in ["h", "hl", "hHl"]:
                f1 = run(df, feats, tgt, mode, stage)
                if f1 > best.get(tgt, 0):
                    best[tgt] = f1
        print()
    print("BEST F1:", {k: round(v, 3) for k, v in best.items()})


if __name__ == "__main__":
    main()
