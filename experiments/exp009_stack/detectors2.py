#!/usr/bin/env python3
"""exp009 — the 90% PRECISION QUEST: time-staged gold/trash detectors.

Three observation stages (what a real screening product sees):
  t0   publication day: all causal features + OpenAlex metadata (n_refs, n_authors, is_oa)
  t1   + citations accumulated in the publication year and the year after
  t2   + the second year after

Targets (within-year, mature 2019-2021 so outcomes are settled):
  GOLD  = top-10% cited within year     TRASH = bottom-20% cited within year
Also reported: absolute definitions (>=100 cit / <=5 cit).

For each stage: logistic, LOYO by year, then a precision-vs-flag-rate sweep.
The question: at WHICH flag rate (if any) does precision cross 90%?
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EXP9 = Path(__file__).resolve().parent
E = EXP9.parent
sys.path.insert(0, str(EXP9))
from stack import build_table, rank_norm  # noqa: E402
from detectors import venue_flags  # noqa: E402

YEARS = [2019, 2020, 2021]
CAUSAL = ["ref_pipeline", "rag_mini", "rag_qwen35_9b", "rag_gemma4_e4b",
          "lead_years", "flow_speed", "claim_strength", "hedging",
          "nov_problem", "nov_method", "nov_mechanism",
          "fulltext_chars", "title_len", "ideas6_n_ideas"]
OAMETA = ["n_refs", "n_authors", "n_institutions", "is_oa"]
RANKED = CAUSAL + OAMETA + ["c0", "c1", "c2"]


def build():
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
    oa = pd.read_parquet(E / "exp010_trajectories/openalex_counts.parquet")
    cc = []
    for _, r in oa.iterrows():
        counts = {int(k): v for k, v in json.loads(r["counts"]).items()}
        cc.append({"paper_id": r["paper_id"],
                   "_c0": None, "_counts": counts})
    cm = {r["paper_id"]: r["_counts"] for r in cc}
    df["c0"] = [cm.get(p, {}).get(int(y), np.nan) if p in cm else np.nan
                for p, y in zip(df["paper_id"], df["year"])]
    df["c1"] = [cm.get(p, {}).get(int(y) + 1, np.nan) if p in cm else np.nan
                for p, y in zip(df["paper_id"], df["year"])]
    df["c2"] = [cm.get(p, {}).get(int(y) + 2, np.nan) if p in cm else np.nan
                for p, y in zip(df["paper_id"], df["year"])]
    df["cp"] = df.groupby("year")["citation_count"].rank(pct=True)
    df["gold"] = (df["cp"] >= 0.9).astype(int)
    df["trash"] = (df["cp"] <= 0.2).astype(int)
    df["gold_abs"] = (df["citation_count"] >= 100).astype(int)
    df["trash_abs"] = (df["citation_count"] <= 5).astype(int)
    return df


STAGES = {
    "t0 (publication day)": CAUSAL + OAMETA + ["is_workshop", "is_sharedtask"],
    "t1 (+1y citations)": CAUSAL + OAMETA + ["is_workshop", "is_sharedtask", "c0", "c1"],
    "t2 (+2y citations)": CAUSAL + OAMETA + ["is_workshop", "is_sharedtask", "c0", "c1", "c2"],
}


def loyo(df, feats, target):
    sub = df[df["year"].isin(YEARS)].copy()
    sub = rank_norm(sub, [f for f in feats if f in RANKED])
    preds = pd.Series(np.nan, index=sub.index)
    for hold in YEARS:
        tr, te = sub[sub["year"] != hold], sub[sub["year"] == hold]
        Xtr = tr[feats].values.astype(float)
        Xte = te[feats].values.astype(float)
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isnan(med), 0, med)
        Xtr = np.where(np.isnan(Xtr), med, Xtr)
        Xte = np.where(np.isnan(Xte), med, Xte)
        m = LogisticRegression(C=0.5, max_iter=3000).fit(Xtr, tr[target].values)
        preds.loc[te.index] = m.predict_proba(Xte)[:, 1]
    return sub.assign(p=preds)


def sweep(sub, target, label):
    base = sub[target].mean()
    print(f"  {label:24s} base={base:.0%}", end="  ")
    pts = []
    for k in [0.01, 0.02, 0.05, 0.10, 0.20]:
        flag = sub.groupby("year")["p"].rank(pct=True) >= 1 - k
        prec = sub.loc[flag, target].mean()
        rec = sub.loc[flag, target].sum() / max(sub[target].sum(), 1)
        pts.append((k, prec, rec))
        print(f"@{int(k*100)}%:{prec:.0%}/{rec:.0%}", end="  ")
    hit90 = [k for k, p, _ in pts if p >= 0.9]
    print(f"{'<== 90%+ at ' + str(int(min(hit90)*100)) + '% flag' if hit90 else ''}")
    return pts


def main():
    df = build()
    n = df["year"].isin(YEARS).sum()
    print(f"papers 2019-2021: {n}; judge coverage {df[df.year.isin(YEARS)]['rag_mini'].notna().mean():.0%}; "
          f"OA counts coverage {df[df.year.isin(YEARS)]['c1'].notna().mean():.0%}\n")
    print("format: @flag-rate: precision/recall\n")
    for target in ["gold", "trash", "gold_abs", "trash_abs"]:
        print(f"=== {target.upper()} ===")
        for sname, feats in STAGES.items():
            sub = loyo(df, [f for f in feats if f in df.columns], target)
            sweep(sub, target, sname)
        print()


if __name__ == "__main__":
    main()
