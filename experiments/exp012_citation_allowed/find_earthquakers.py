#!/usr/bin/env python3
"""exp012 — RETROSPECTIVE earth-quaker finder WITH citations allowed.

Honest framing: if "earth-quaking" == top-cited, then ranking by citations is trivially
perfect and trash vanishes by construction. The non-trivial question:

  Citations find POPULAR papers. Popular != earth-quaking — heavily-cited benchmarks,
  datasets, and surveys shift usage, not the field's direction. Can citations + structural
  originator-ness separate genuine FIELD-DEFINERS from the merely-popular?

Three scores (within-year):
  cit          own citation percentile (the popular axis)
  originator   structural blend (early + opened ground + spawned a tight family; NO own cit)
  combined     LOYO logistic on [structural features + own citation pct]

Deliverables:
  1. trash elimination: trash(<=5 cit) fraction in the top-1% of each score
  2. the 2x2 — within top-decile-cited, split by originator high/low: median cit, landmark
     density, example titles (earth-quaker vs popular-but-derivative)
  3. landmark recall: where the ~15 hand-labeled landmarks rank under each score
  4. combined top-list = the retrospective earth-quaker ranking
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EXP11 = Path(__file__).resolve().parent.parent / "exp011_arxiv_seismo"
ROOT = Path(__file__).resolve().parent.parent.parent
CATS = ["cs_CL", "cs_CV"]
STRUCT = ["frac_after", "nbr_mean", "nbr_p90", "nbr_max", "prior_nov",
          "after_density", "after_cit", "n_before"]
LM = {"cs_CL": {"1810.04805": "BERT", "2005.14165": "GPT-3", "1907.11692": "RoBERTa",
                "2203.02155": "InstructGPT", "1810.04805": "BERT"},
      "cs_CV": {"2103.00020": "CLIP", "2112.10752": "LatentDiffusion", "2010.11929": "ViT",
                "2002.05709": "SimCLR", "2006.11239": "DDPM"}}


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
        med = tr[rf].median()
        m = LogisticRegression(C=1.0, max_iter=3000).fit(tr[rf].fillna(med), tr[target])
        pred.loc[te.index] = m.predict_proba(te[rf].fillna(med))[:, 1]
    return pred


def main():
    titles = dict(zip(*[pd.read_parquet(ROOT / "data/processed/v3/dataset_v3.parquet",
                        columns=["arxiv_id", "title"])[c].astype(str)
                        for c in ["arxiv_id", "title"]]))
    for cat in CATS:
        d = pd.read_parquet(EXP11 / f"pioneer_{cat}_v3.parquet").dropna(subset=["frac_after"]).copy()
        d["citation_count"] = pd.to_numeric(d["citation_count"], errors="coerce").fillna(0)
        d["cit"] = d.groupby("yr")["citation_count"].rank(pct=True)
        d["giant"] = (d["cit"] >= 0.99).astype(int)     # top-1% cited within year
        d["good"] = (d["cit"] >= 0.90).astype(int)
        d["trash"] = (d["citation_count"] <= 5).astype(int)
        d["originator"] = loyo(d.copy(), STRUCT, "good")
        d["combined"] = loyo(d.copy(), STRUCT + ["cit"], "giant")
        d["orig_pct"] = d.groupby("yr")["originator"].rank(pct=True)

        print(f"\n{'='*84}\n{cat}: n={len(d)}")
        # 1. trash elimination at top-1% of each score
        print("  trash(<=5cit) fraction in top-1% of each score:")
        for s in ["cit", "originator", "combined"]:
            top = d.nlargest(max(1, len(d) // 100), s)
            print(f"    {s:11s}: {top['trash'].mean():.1%}  (giants in top-1%: {top['giant'].mean():.0%})")

        # 2. the 2x2 within top-decile cited
        print("\n  Within top-10% CITED, split by structural originator score:")
        hi = d[d["good"] == 1]
        eq = hi[hi["orig_pct"] >= 0.66]    # earth-quaker: cited AND originator
        po = hi[hi["orig_pct"] <= 0.33]    # popular but derivative
        for lbl, g in [("EARTH-QUAKER (cited + originator)", eq), ("POPULAR-DERIVATIVE (cited, low originator)", po)]:
            print(f"    {lbl}: n={len(g)} median_cit={g['citation_count'].median():.0f}")
            for _, r in g.nlargest(4, "citation_count").iterrows():
                print(f"        {int(r['citation_count']):6d}cit  {titles.get(r['aid'],'?')[:58]}")

        # 3. landmark recall
        print("  landmark percentiles (cit -> originator -> combined):")
        for aid, nm in LM[cat].items():
            row = d[d["aid"] == aid]
            if len(row):
                r = row.iloc[0]
                pc = (d["cit"] < r["cit"]).mean()
                po_ = (d["originator"] < r["originator"]).mean()
                pcomb = (d["combined"] < r["combined"]).mean()
                print(f"    {nm:12s} cit={pc:.0%}  originator={po_:.0%}  combined={pcomb:.0%}")

        d.to_parquet(Path(__file__).resolve().parent / f"earthquaker_{cat}.parquet")


if __name__ == "__main__":
    main()
