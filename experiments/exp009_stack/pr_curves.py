#!/usr/bin/env python3
"""exp009 — precision-recall geometry: can we hold P>=90% AND F1>=0.75?

Two honest reads per detector:
  (A) OOF PR CURVE (capability): LOYO out-of-fold scores, trace precision vs recall.
      Report max recall s.t. precision>=0.90 and the F1 there; also the F1-max point.
      This is honest as a *curve* but a single chosen point uses hindsight on the threshold.
  (B) DEPLOYABLE operating point: choose the threshold to hit precision>=0.90 on the
      TRAINING years, apply to the held-out year. Realized test P/R/F1 is the honest
      single number (threshold never saw the test year).

Adds early-citation RANK features (cpctN = cum-citations percentile within year at stage N),
the natural strong forecaster, plus an ensemble (logistic + 2 HGB).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve

EXP9 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP9))
from detectors3 import build3, STAGES, RANKABLE, YEARS  # noqa: E402
from stack import rank_norm  # noqa: E402


def add_rank_feats(df):
    for u in (1, 2, 3):
        df[f"cpct{u}"] = df.groupby("year")[f"cum{u}"].rank(pct=True)
    return df


def oof_scores(df, feats, target):
    sub = df[df["year"].isin(YEARS)].copy()
    sub = rank_norm(sub, [f for f in feats if f in RANKABLE])
    p = pd.Series(np.nan, index=sub.index)
    for hold in YEARS:
        tr, te = sub[sub["year"] != hold], sub[sub["year"] == hold]
        Xtr = tr[feats].values.astype(float)
        Xte = te[feats].values.astype(float)
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isnan(med), 0, med)
        Xtr = np.where(np.isnan(Xtr), med, Xtr)
        Xte = np.where(np.isnan(Xte), med, Xte)
        models = [
            LogisticRegression(C=0.5, max_iter=4000, class_weight="balanced"),
            HistGradientBoostingClassifier(max_depth=4, max_iter=500, learning_rate=0.04, random_state=0),
            HistGradientBoostingClassifier(max_depth=2, max_iter=400, learning_rate=0.06, random_state=1),
        ]
        probs = []
        for m in models:
            m.fit(Xtr, tr[target].values)
            probs.append(m.predict_proba(Xte)[:, 1])
        p.loc[te.index] = np.mean(probs, axis=0)
    return sub.assign(p=p)


def curve_report(sub, target, label):
    y = sub[target].values
    s = sub["p"].values
    prec, rec, thr = precision_recall_curve(y, s)
    # (A) max recall at precision >= 0.90
    ok = prec >= 0.90
    best_r, best_f1, best_p = 0, 0, 0
    for pp, rr in zip(prec[ok], rec[ok]):
        f1 = 2 * pp * rr / (pp + rr + 1e-12)
        if rr > best_r:
            best_r, best_f1, best_p = rr, f1, pp
    # F1-max overall
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    i = int(np.argmax(f1s))
    print(f"  {label}")
    print(f"    [A capability] P>=90%: max recall={best_r:.1%} (P={best_p:.1%}, F1={best_f1:.3f})  "
          f"| F1-max={f1s[i]:.3f} (P={prec[i]:.1%}, R={rec[i]:.1%})")
    return best_r, best_f1


def deployable(sub, target, label, precision_floor=0.90):
    """Threshold to reach precision>=floor on TRAIN years, apply to held-out year."""
    realized = []
    for hold in YEARS:
        tr = sub[sub["year"] != hold]
        te = sub[sub["year"] == hold]
        prec, rec, thr = precision_recall_curve(tr[target].values, tr["p"].values)
        # smallest threshold with train precision >= floor (maximizes recall at that precision)
        cand = [(t, p) for p, t in zip(prec[:-1], thr) if p >= precision_floor]
        if not cand:
            t_star = thr[-1]
        else:
            t_star = min(t for t, p in cand)
        flag = te["p"].values >= t_star
        tp = (flag & (te[target].values == 1)).sum()
        realized.append((tp, flag.sum(), te[target].sum()))
    TP = sum(a for a, _, _ in realized)
    FL = sum(b for _, b, _ in realized)
    POS = sum(c for _, _, c in realized)
    P = TP / FL if FL else 0
    R = TP / POS if POS else 0
    F1 = 2 * P * R / (P + R + 1e-12)
    print(f"    [B deployable, train-pinned P>=90%] realized P={P:.1%} R={R:.1%} F1={F1:.3f} "
          f"(flagged {FL})")


def main():
    df = add_rank_feats(build3())
    # richest stages incl. citation rank features
    stages = {
        "t2": STAGES["t2"] + ["cpct1", "cpct2"],
        "t3": STAGES["t3"] + ["cpct1", "cpct2", "cpct3"],
    }
    print("Goal check: P=90% requires R>=64.3% for F1>=0.75.\n")
    for target in ["gold", "trash_abs", "gold_abs", "trash"]:
        print(f"=== {target.upper()} (prevalence {df[df.year.isin(YEARS)][target].mean():.0%}) ===")
        for sname, feats in stages.items():
            feats = [f for f in feats if f in df.columns]
            sub = oof_scores(df, feats, target)
            curve_report(sub, target, f"stage {sname}")
            deployable(sub, target, sname)
        print()


if __name__ == "__main__":
    main()
