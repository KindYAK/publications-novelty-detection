#!/usr/bin/env python3
"""exp009 — F1 maximization for gold/trash detectors.

Same honest protocol (LOYO 2019-2021, OOF), but instead of precision-at-small-flag we
optimize F1: per-year threshold chosen ON THE TRAINING YEARS (no test-year tuning),
richer early-citation features (growth, log scale, zero flags), several models.

Stages: t1 (+1y), t2 (+2y), t3 (+3y; still predicts the ~5-7y outcome ahead of time).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score

EXP9 = Path(__file__).resolve().parent
E = EXP9.parent
sys.path.insert(0, str(EXP9))
from stack import build_table, rank_norm  # noqa: E402
from detectors import venue_flags  # noqa: E402
from detectors2 import CAUSAL, OAMETA  # noqa: E402

YEARS = [2019, 2020, 2021]


def build3():
    df = build_table()
    rows = [json.loads(f.read_text()) for f in (EXP9 / "claims").glob("*.json")]
    df = df.merge(pd.DataFrame(rows), on="paper_id", how="left")
    vf = df["paper_id"].map(venue_flags)
    df["is_workshop"] = [float(v[0]) for v in vf]
    df["is_sharedtask"] = [float(v[1]) for v in vf]
    df["title_len"] = df["title"].str.len()
    df = df.merge(pd.read_parquet(E / "exp010_trajectories/openalex_meta.parquet"), on="paper_id", how="left")
    df["is_oa"] = df["is_oa"].astype(float)
    oa = pd.read_parquet(E / "exp010_trajectories/openalex_counts.parquet")
    cm = {r["paper_id"]: {int(k): v for k, v in json.loads(r["counts"]).items()}
          for _, r in oa.iterrows()}
    df["has_oa"] = df["paper_id"].isin(cm).astype(float)
    for off in range(4):
        df[f"c{off}"] = [cm[p].get(int(y) + off, 0.0) if p in cm else np.nan
                         for p, y in zip(df["paper_id"], df["year"])]
    for upto in (1, 2, 3):
        cols = [f"c{i}" for i in range(upto + 1)]
        df[f"cum{upto}"] = df[cols].sum(axis=1)
        df[f"lcum{upto}"] = np.log1p(df[f"cum{upto}"])
        df[f"zero{upto}"] = ((df["has_oa"] > 0) & (df[f"cum{upto}"] == 0)).astype(float)
    df["growth2"] = df["c2"] - df["c1"]
    df["growth3"] = df["c3"] - df["c2"]
    df["cp"] = df.groupby("year")["citation_count"].rank(pct=True)
    df["gold"] = (df["cp"] >= 0.9).astype(int)
    df["trash"] = (df["cp"] <= 0.2).astype(int)
    df["gold_abs"] = (df["citation_count"] >= 100).astype(int)
    df["trash_abs"] = (df["citation_count"] <= 5).astype(int)
    return df


BASEF = CAUSAL + OAMETA + ["is_workshop", "is_sharedtask", "has_oa"]
STAGES = {
    "t1": BASEF + ["c0", "c1", "lcum1", "zero1"],
    "t2": BASEF + ["c0", "c1", "c2", "lcum2", "zero2", "growth2"],
    "t3": BASEF + ["c0", "c1", "c2", "c3", "lcum3", "zero3", "growth2", "growth3"],
}
RANKABLE = set(CAUSAL + OAMETA + [f"c{i}" for i in range(4)]
               + [f"lcum{u}" for u in (1, 2, 3)] + ["growth2", "growth3"])


def loyo_f1(df, feats, target, kind):
    sub = df[df["year"].isin(YEARS)].copy()
    sub = rank_norm(sub, [f for f in feats if f in RANKABLE])
    preds = pd.Series(np.nan, index=sub.index)
    thr_by_year = {}
    for hold in YEARS:
        tr, te = sub[sub["year"] != hold], sub[sub["year"] == hold]
        Xtr = tr[feats].values.astype(float)
        Xte = te[feats].values.astype(float)
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isnan(med), 0, med)
        Xtr = np.where(np.isnan(Xtr), med, Xtr)
        Xte = np.where(np.isnan(Xte), med, Xte)
        if kind == "lr":
            m = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced")
        else:
            m = HistGradientBoostingClassifier(max_depth=3, max_iter=300, learning_rate=0.05,
                                               random_state=0)
        m.fit(Xtr, tr[target].values)
        ptr = m.predict_proba(Xtr)[:, 1]
        # F1-optimal threshold chosen on TRAINING years only
        cand = np.quantile(ptr, np.linspace(0.3, 0.99, 60))
        f1s = [f1_score(tr[target].values, ptr >= c) for c in cand]
        thr_by_year[hold] = cand[int(np.argmax(f1s))]
        preds.loc[te.index] = m.predict_proba(Xte)[:, 1]
    sub = sub.assign(p=preds)
    flag = pd.Series(False, index=sub.index)
    for y in YEARS:
        m_ = sub["year"] == y
        flag.loc[m_] = sub.loc[m_, "p"] >= thr_by_year[y]
    y_true, y_flag = sub[target].values, flag.values
    return (f1_score(y_true, y_flag), precision_score(y_true, y_flag),
            recall_score(y_true, y_flag), y_flag.mean())


def main():
    df = build3()
    print("target      stage model   F1     P      R     flag")
    best = {}
    for target in ["gold", "trash_abs", "trash", "gold_abs"]:
        for sname, feats in STAGES.items():
            for kind in ["lr", "hgb"]:
                f1, p, r, fl = loyo_f1(df, [f for f in feats if f in df.columns], target, kind)
                print(f"{target:11s} {sname:5s} {kind:5s} {f1:.3f}  {p:.1%}  {r:.1%}  {fl:.1%}")
                if f1 > best.get(target, (0,))[0]:
                    best[target] = (f1, sname, kind, p, r)
        print()
    print("BEST:")
    for t, (f1, s, k, p, r) in best.items():
        print(f"  {t:11s} F1={f1:.3f} ({s},{k})  P={p:.1%} R={r:.1%}")


if __name__ == "__main__":
    main()
