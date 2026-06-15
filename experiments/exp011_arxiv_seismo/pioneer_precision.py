#!/usr/bin/env python3
"""exp011 — precision of the pioneer score as an "important paper" finder, and how to fix it.

Recall is good (landmarks rank ~99th pct) but precision is the question: how much trash
sits at the top? Diagnose the failure modes and improve with signals we already have.

Failure modes of raw pioneer (frac_after):
  (1) SUB-YEAR EDGE: within a year, Jan papers trivially have more "after" than Dec papers.
  (2) DEAD REGION: early in a region that grew but stayed low-cited (populous != important).
Fixes:
  A. control sub-year timing: rank frac_after within MONTH, not year.
  B. require the seeded region to be CITED: combine with nbr_cit (mean log-cit of neighbors).
  C. originator = within-year rank of [pioneer + region-citedness], possibly + month control.

Report precision@top-k and trash-fraction for each score vs "important = top-10% cited
within year"; show landmark recall is preserved.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP11 = Path(__file__).resolve().parent
CATS = ["cs_CL", "cs_CV"]
LM = {"1810.04805": "BERT", "2005.14165": "GPT-3", "1907.11692": "RoBERTa",
      "2103.00020": "CLIP", "2112.10752": "LatentDiffusion", "2203.02155": "InstructGPT",
      "2010.11929": "ViT"}


def prec_at_k(df, score, target, ks=(0.01, 0.05, 0.10)):
    s = df[score].values
    out = []
    for k in ks:
        thr = np.quantile(s, 1 - k)
        flag = s >= thr
        out.append((k, df.loc[flag, target].mean(), flag.mean()))
    return out


def main():
    for cat in CATS:
        d = pd.read_parquet(EXP11 / f"pioneer_{cat}.parquet").copy()
        d["mo"] = pd.to_datetime(d["published"], errors="coerce", utc=True).dt.tz_localize(None).dt.to_period("M")
        d = d.dropna(subset=["mo", "citation_count"]).copy()
        d["logcit"] = np.log1p(d["citation_count"])
        # targets within year
        d["cp"] = d.groupby("yr")["citation_count"].rank(pct=True)
        d["good"] = (d["cp"] >= 0.90).astype(int)      # top-10% cited within year
        d["trash"] = (d["citation_count"] <= 5).astype(int)
        # scores (all within-year percentile-normalized so they're comparable)
        d["s_pioneer"] = d.groupby("yr")["frac_after"].rank(pct=True)
        d["s_nbrcit"] = d.groupby("yr")["nbr_cit"].rank(pct=True)
        # A: sub-year edge control — rank frac_after within MONTH
        d["s_pioneer_mo"] = d.groupby("mo")["frac_after"].rank(pct=True)
        # C: combined originator scores
        d["s_combo"] = (d["s_pioneer"] + d["s_nbrcit"]) / 2
        d["s_combo_mo"] = (d["s_pioneer_mo"] + d["s_nbrcit"]) / 2

        base = d["good"].mean()
        print(f"\n{'='*84}\n{cat}: n={len(d)}, base rate top-10%={base:.1%}, overall median cit={d.citation_count.median():.0f}")
        print(f"  {'score':16s}  prec@1%   prec@5%   prec@10%   (lift@5% vs base)   trash@1%")
        for score, lbl in [("s_pioneer", "pioneer (raw)"), ("s_pioneer_mo", "pioneer (month-ctl)"),
                           ("s_nbrcit", "region-citedness"), ("s_combo", "pioneer+region"),
                           ("s_combo_mo", "pioneer_mo+region")]:
            pk = prec_at_k(d, score, "good")
            tr = prec_at_k(d, score, "trash")[0][1]  # trash frac in top-1%
            p1, p5, p10 = pk[0][1], pk[1][1], pk[2][1]
            print(f"  {lbl:16s}  {p1:6.1%}   {p5:6.1%}   {p10:6.1%}     {p5/base:4.1f}x            {tr:5.1%}")

        # diagnostic: sub-year edge effect
        from scipy.stats import spearmanr
        d["moy"] = d["mo"].dt.month
        r, _ = spearmanr(-d["moy"], d["frac_after"])  # earlier month -> more after?
        print(f"  [diag] corr(earlier-month-in-year, frac_after) = {r:+.2f} (sub-year edge)")
        # trash-pioneers vs good-pioneers: region citedness
        topp = d[d["s_pioneer"] >= 0.99]
        print(f"  [diag] among top-1% pioneers: region-citedness of GOOD={topp[topp.good==1].nbr_cit.median():.2f} "
              f"vs TRASH(<=5cit)={topp[topp.trash==1].nbr_cit.median():.2f}")

        # landmark recall preserved under the improved score?
        print("  [landmark recall] percentile under raw pioneer vs combo:")
        for aid, name in LM.items():
            row = d[d["aid"] == aid]
            if len(row):
                r = row.iloc[0]
                print(f"    {name:14s} pioneer={r['s_pioneer']:.0%} -> combo={r['s_combo']:.0%} "
                      f"(combo_mo={r['s_combo_mo']:.0%})")
        d.to_parquet(EXP11 / f"pioneer_{cat}_scored.parquet")


if __name__ == "__main__":
    main()
