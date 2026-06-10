#!/usr/bin/env python3
"""exp006 — nonlinearity + tail detection + RAG fusion (all free).

1. Inverted-U check: the BPI paper's framing implies impact peaks at MODERATE novelty.
   Within-year novelty deciles -> mean log-citations curve (mature years 2019-2022).
2. Tail AUCs: maybe scores are tail detectors, not linear rankers.
   - top-10%-cited within year (breakthrough detection)
   - bottom-30%-cited within year ("trash" detection)
3. Fusion of RAG judge + geometric scores.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

EXP6 = Path(__file__).resolve().parent

KEY_SCORES = ["ref_pipeline", "summary", "ideas6_mean", "chunked_mean", "rag_novelty"]


def within_year_r(df, col, years=range(2019, 2026), min_n=80):
    rows = []
    for y in years:
        sub = df[df["year"] == y].dropna(subset=[col, "citation_count"])
        if len(sub) < min_n:
            continue
        r, _ = spearmanr(sub[col], np.log1p(sub["citation_count"]))
        rows.append((r, len(sub)))
    if not rows:
        return np.nan
    rs, ns = zip(*rows)
    return float(np.average(rs, weights=ns))


def main():
    df = pd.read_parquet(EXP6 / "scores.parquet")
    rag = pd.read_parquet(EXP6 / "rag_scores.parquet")
    df = df.merge(rag, on="paper_id", how="left")

    mature = df[(df["year"] >= 2019) & (df["year"] <= 2022)].copy()

    # ---------------- 1. Inverted-U / decile curves ----------------
    print("=== Decile curves (within-year deciles, mature 2019-2022): mean log1p(citations) ===")
    for col in KEY_SCORES:
        sub = mature.dropna(subset=[col, "citation_count"]).copy()
        sub["dec"] = sub.groupby("year")[col].transform(
            lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
        curve = sub.groupby("dec")["citation_count"].apply(lambda c: np.log1p(c).mean())
        peak = int(curve.idxmax())
        vals = "  ".join(f"{v:.2f}" for v in curve.values)
        print(f"  {col:14s} peak@dec{peak}: {vals}")

    # ---------------- 2. Tail AUCs ----------------
    print("\n=== Tail detection AUC (within-year labels, mature 2019-2022) ===")
    sub0 = mature.dropna(subset=["citation_count"]).copy()
    sub0["cit_pct"] = sub0.groupby("year")["citation_count"].rank(pct=True)
    for col in KEY_SCORES:
        s = sub0.dropna(subset=[col]).copy()
        # rank-normalize score within year so AUC is computed on comparable scales
        s["score_pct"] = s.groupby("year")[col].rank(pct=True)
        top = (s["cit_pct"] >= 0.9).astype(int)
        bot = (s["cit_pct"] <= 0.3).astype(int)
        auc_top = roc_auc_score(top, s["score_pct"])
        auc_bot = roc_auc_score(bot, -s["score_pct"])
        print(f"  {col:14s} breakthrough(top-10%) AUC={auc_top:.3f}   trash(bottom-30%) AUC={auc_bot:.3f}")

    # ---------------- 3. RAG + geometry fusion ----------------
    print("\n=== Fusion with RAG judge (within-year r, all test years) ===")
    for c in KEY_SCORES:
        df[f"z_{c}"] = df.groupby("year")[c].transform(lambda s: s.rank(pct=True) - 0.5)
    combos = [
        ["ref_pipeline", "rag_novelty"],
        ["ideas6_mean", "rag_novelty"],
        ["ref_pipeline", "ideas6_mean", "rag_novelty"],
        ["ref_pipeline", "summary", "ideas6_mean", "rag_novelty"],
    ]
    print(f"  rag_novelty alone: {within_year_r(df, 'rag_novelty'):+.3f}")
    print(f"  ref_pipeline alone: {within_year_r(df, 'ref_pipeline'):+.3f}")
    for combo in combos:
        df["_f"] = df[[f"z_{c}" for c in combo]].mean(axis=1)
        print(f"  {'+'.join(combo):55s} {within_year_r(df, '_f'):+.3f}")

    # correlation between the two modalities
    s = df.dropna(subset=["z_ref_pipeline", "z_rag_novelty"])
    r, _ = spearmanr(s["z_ref_pipeline"], s["z_rag_novelty"])
    print(f"\n  modality overlap: spearman(geometry, rag-judge) = {r:+.3f}")


if __name__ == "__main__":
    main()
