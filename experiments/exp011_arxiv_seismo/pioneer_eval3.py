#!/usr/bin/env python3
"""exp011 — push originator precision: structural features + learned blend, with the two
operating points the user asked for:
  (i) MAX-PRECISION regime: precision@top-1% (how many earth-quakers at the very top)
  (ii) <=5% TRASH operating point: largest flag-set whose trash fraction <=5%, report
       precision + recall there
  (iii) >=50% PRECISION operating point: largest flag-set with precision>=50%, report
       trash + recall.
All via leave-one-year-out logistic (no leakage). Compares feature tiers.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EXP11 = Path(__file__).resolve().parent
CATS = ["cs_CL", "cs_CV"]
LM = {"cs_CL": {"1810.04805": "BERT", "2005.14165": "GPT-3", "1907.11692": "RoBERTa",
                "2203.02155": "InstructGPT", "1901.11504": "MT-DNN"},
      "cs_CV": {"2103.00020": "CLIP", "2112.10752": "LatentDiffusion", "2010.11929": "ViT",
                "2006.11239": "DDPM", "2002.05709": "SimCLR"}}

TIERS = {
    "pioneer only": ["frac_after"],
    "+ region cit": ["frac_after", "nbr_mean", "nbr_p90", "nbr_max"],
    "+ structural": ["frac_after", "nbr_mean", "nbr_p90", "nbr_max",
                     "prior_nov", "after_density", "after_cit", "n_before"],
    "+ own-cit (ceiling)": ["frac_after", "nbr_mean", "nbr_p90", "nbr_max",
                            "prior_nov", "after_density", "after_cit", "n_before", "own_cit_pct"],
}


def loyo(d, feats, target):
    rf = []
    for c in feats:
        d[f"r_{c}"] = d.groupby("yr")[c].rank(pct=True)
        rf.append(f"r_{c}")
    pred = pd.Series(np.nan, index=d.index)
    for h in sorted(d["yr"].unique()):
        tr, te = d[d["yr"] != h], d[d["yr"] == h]
        if tr[target].sum() < 10 or len(te) < 30:
            continue
        X = tr[rf].fillna(tr[rf].median()).values
        Xte = te[rf].fillna(tr[rf].median()).values
        m = LogisticRegression(C=1.0, max_iter=3000).fit(X, tr[target])
        pred.loc[te.index] = m.predict_proba(Xte)[:, 1]
    return pred


def op_points(d, score):
    """precision@1%, then largest flag-set with trash<=5%, and with precision>=50%."""
    dd = d.dropna(subset=[score]).copy()
    dd = dd.sort_values(score, ascending=False)
    n = len(dd)
    good = dd["good"].values
    trash = dd["trash"].values
    cumg = np.cumsum(good) / (np.arange(n) + 1)       # precision among top-m
    cumt = np.cumsum(trash) / (np.arange(n) + 1)      # trash frac among top-m
    p1 = good[:max(1, n // 100)].mean()
    # largest m with trash<=5% (require m>=30 for stability)
    okt = np.where((cumt <= 0.05) & (np.arange(n) >= 30))[0]
    m_t = okt.max() if len(okt) else -1
    # largest m with precision>=50%
    okp = np.where((cumg >= 0.50) & (np.arange(n) >= 30))[0]
    m_p = okp.max() if len(okp) else -1
    tot_good = good.sum()
    res = {"p1": p1}
    res["trash5"] = (None if m_t < 0 else
                     (cumg[m_t], good[:m_t + 1].sum() / tot_good, (m_t + 1) / n, cumt[m_t]))
    res["prec50"] = (None if m_p < 0 else
                     (cumt[m_p], good[:m_p + 1].sum() / tot_good, (m_p + 1) / n))
    return res


def main():
    for cat in CATS:
        d = pd.read_parquet(EXP11 / f"pioneer_{cat}_v3.parquet").dropna(subset=["frac_after"]).copy()
        d["citation_count"] = pd.to_numeric(d["citation_count"], errors="coerce").fillna(0)
        d["cp"] = d.groupby("yr")["citation_count"].rank(pct=True)
        d["own_cit_pct"] = d["cp"]
        d["good"] = (d["cp"] >= 0.9).astype(int)
        d["trash"] = (d["citation_count"] <= 5).astype(int)
        base = d["good"].mean()
        print(f"\n{'='*80}\n{cat}: n={len(d)}, base top-10%={base:.1%}")
        for name, feats in TIERS.items():
            sc = loyo(d, feats, "good")
            d["_s"] = sc
            r = op_points(d, "_s")
            line = f"  {name:20s} prec@1%={r['p1']:.0%}"
            if r["trash5"]:
                pr, rc, fr, tr = r["trash5"]
                line += f" | <=5%trash: P={pr:.0%} recall={rc:.0%} (flag {fr:.1%})"
            else:
                line += " | <=5%trash: none"
            if r["prec50"]:
                tr, rc, fr = r["prec50"]
                line += f" | P>=50%: recall={rc:.0%} trash={tr:.0%} (flag {fr:.1%})"
            else:
                line += " | P>=50%: none"
            print(line)
        # landmark recall under best structural blend
        sc = loyo(d, TIERS["+ structural"], "good")
        d["_s"] = sc
        dd = d.dropna(subset=["_s"])
        print("  landmark percentiles (+ structural blend):")
        for aid, nm in LM[cat].items():
            row = dd[dd["aid"] == aid]
            if len(row):
                pct = (dd["_s"] < row.iloc[0]["_s"]).mean()
                print(f"    {nm:14s} {pct:.0%}")


if __name__ == "__main__":
    main()
