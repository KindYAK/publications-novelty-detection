#!/usr/bin/env python3
"""exp009 — precision>=90% with MAX recall, on expanded years 2015-2021 (no judges).

Judges cover only 2019-2022, capping data at ~1749 papers. Dropping them opens 2015-2021
(~3400 papers, ~2x gold positives) — and the precision workhorses (early-citation
trajectory + OA metadata + ref-age) exist for all years. Trades a little per-paper signal
for a much smoother, more reliable PR curve and higher recall at the 90%-precision floor.

Also: tests the Mukherjee-2017 reference-age hotspot + team-size lift on the PUBLICATION-DAY
(t0) detector, where they should matter most.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve

EXP9 = Path(__file__).resolve().parent
E = EXP9.parent
sys.path.insert(0, str(EXP9))
from stack import build_table, rank_norm  # noqa: E402
from detectors import venue_flags  # noqa: E402

YEARS = list(range(2015, 2022))
GEO = ["ref_pipeline", "ideas6_mean", "summary", "abstract_knn", "chunked_mean"]
SEM = GEO + ["lead_years", "flow_speed", "claim_strength", "hedging",
             "nov_problem", "nov_method", "nov_mechanism", "recomb_atypicality"]
OAM = ["n_refs", "n_authors", "n_institutions", "is_oa"]
VEN = ["is_workshop", "is_sharedtask", "title_len"]
REFAGE = ["ref_age_mean", "ref_age_cov", "ref_recent_share"]


def build_exp():
    df = build_table()
    rows = [json.loads(f.read_text()) for f in (EXP9 / "claims").glob("*.json")]
    df = df.merge(pd.DataFrame(rows), on="paper_id", how="left")
    vf = df["paper_id"].map(venue_flags)
    df["is_workshop"] = [float(v[0]) for v in vf]
    df["is_sharedtask"] = [float(v[1]) for v in vf]
    df["title_len"] = df["title"].str.len()
    meta = pd.read_parquet(E / "exp010_trajectories/openalex_meta.parquet")
    meta["is_oa"] = meta["is_oa"].astype(float)
    df = df.merge(meta, on="paper_id", how="left")
    ra_path = E / "exp010_trajectories/ref_age.parquet"
    if ra_path.exists():
        df = df.merge(pd.read_parquet(ra_path)[["paper_id"] + REFAGE], on="paper_id", how="left")
    else:
        for c in REFAGE:
            df[c] = np.nan
    oa = pd.read_parquet(E / "exp010_trajectories/openalex_counts.parquet")
    cm = {r["paper_id"]: {int(k): v for k, v in json.loads(r["counts"]).items()}
          for _, r in oa.iterrows()}
    df["has_oa"] = df["paper_id"].isin(cm).astype(float)
    for off in range(4):
        df[f"c{off}"] = [cm[p].get(int(y) + off, 0.0) if p in cm else np.nan
                         for p, y in zip(df["paper_id"], df["year"])]
    for u in (1, 2, 3):
        df[f"cum{u}"] = df[[f"c{i}" for i in range(u + 1)]].sum(axis=1)
        df[f"lcum{u}"] = np.log1p(df[f"cum{u}"])
        df[f"cpct{u}"] = df.groupby("year")[f"cum{u}"].rank(pct=True)
        df[f"zero{u}"] = ((df["has_oa"] > 0) & (df[f"cum{u}"] == 0)).astype(float)
    df["cp"] = df.groupby("year")["citation_count"].rank(pct=True)
    df["gold"] = (df["cp"] >= 0.9).astype(int)
    df["trash_abs"] = (df["citation_count"] <= 5).astype(int)
    return df


RANKABLE = set(SEM + OAM + REFAGE + [f"c{i}" for i in range(4)]
               + [f"lcum{u}" for u in (1, 2, 3)] + [f"cpct{u}" for u in (1, 2, 3)] + ["title_len"])


def oof(df, feats, target):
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
        probs = []
        for m in [LogisticRegression(C=0.5, max_iter=4000, class_weight="balanced"),
                  HistGradientBoostingClassifier(max_depth=4, max_iter=500, learning_rate=0.04, random_state=0),
                  HistGradientBoostingClassifier(max_depth=2, max_iter=400, learning_rate=0.06, random_state=1)]:
            m.fit(Xtr, tr[target].values)
            probs.append(m.predict_proba(Xte)[:, 1])
        p.loc[te.index] = np.mean(probs, axis=0)
    return sub.assign(p=p)


def report(sub, target, label, floor=0.90):
    y, s = sub[target].values, sub["p"].values
    prec, rec, _ = precision_recall_curve(y, s)
    ok = prec >= floor
    best_r = max([r for p_, r in zip(prec[ok], rec[ok])], default=0)
    f1_at = max([2 * p_ * r / (p_ + r + 1e-12) for p_, r in zip(prec[ok], rec[ok])], default=0)
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    i = int(np.argmax(f1s))
    print(f"  {label:40s} P>=90%: maxR={best_r:.1%} (F1={f1_at:.3f}) | F1max={f1s[i]:.3f} (P={prec[i]:.0%},R={rec[i]:.0%})")


def main():
    df = build_exp()
    n = df["year"].isin(YEARS).sum()
    has_ra = df[df.year.isin(YEARS)]["ref_age_mean"].notna().mean()
    print(f"expanded eval: {n} papers (2015-2021); ref-age coverage {has_ra:.0%}\n")

    STAGES = {
        "t0 publication-day": SEM + OAM + VEN,
        "t0 + ref-age + team": SEM + OAM + VEN + REFAGE,
        "t1 (+1y cit)": SEM + OAM + VEN + REFAGE + ["c0", "c1", "lcum1", "cpct1", "zero1"],
        "t2 (+2y cit)": SEM + OAM + VEN + REFAGE + ["c0", "c1", "c2", "lcum2", "cpct2", "zero2"],
        "t3 (+3y cit)": SEM + OAM + VEN + REFAGE + ["c0", "c1", "c2", "c3", "lcum3", "cpct3", "zero3"],
    }
    for target in ["gold", "trash_abs"]:
        print(f"=== {target.upper()} (prevalence {df[df.year.isin(YEARS)][target].mean():.0%}, n_pos={int(df[df.year.isin(YEARS)][target].sum())}) ===")
        for sname, feats in STAGES.items():
            sub = oof(df, [f for f in feats if f in df.columns], target)
            report(sub, target, sname)
        print()


if __name__ == "__main__":
    main()
