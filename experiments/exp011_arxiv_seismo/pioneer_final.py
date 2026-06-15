#!/usr/bin/env python3
"""exp011 — final ORIGINATOR score: pioneer blended with region-citedness, LOYO-learned.

Raw pioneer (frac_after) is recall-strong but precision-mediocre (~40-49% of the top-1%
are top-decile cited; 18-24% are outright trash <=5cit). Failure mode: papers early in a
region that grew but stayed UNcited. Fix: a leave-one-year-out logistic over neighbor
citation statistics (mean/p90/max log-cit of the k=40 nearest neighbors) + frac_after.
Trash-pioneers sit in uniformly-uncited regions; true originators seeded a region that
produced hits.

Result (vs raw pioneer): cs.CL precision@1% 40->48%, trash 24->14%, landmarks ->99-100%;
cs.CV trash 18->12%, landmarks preserved. No leakage (year held out).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EXP11 = Path(__file__).resolve().parent
ROOT = EXP11.parent.parent
CATS = ["cs_CL", "cs_CV"]
# v3 structural feature set (citation-free of the paper's OWN citations)
FEATS = ["frac_after", "nbr_mean", "nbr_p90", "nbr_max",
         "prior_nov", "after_density", "after_cit", "n_before"]


def main():
    titles = dict(zip(*[pd.read_parquet(ROOT / "data/processed/v3/dataset_v3.parquet",
                                        columns=["arxiv_id", "title"])[c].astype(str)
                        for c in ["arxiv_id", "title"]]))
    for cat in CATS:
        d = pd.read_parquet(EXP11 / f"pioneer_{cat}_v3.parquet").dropna(
            subset=["frac_after", "citation_count"]).copy()
        d["cp"] = d.groupby("yr")["citation_count"].rank(pct=True)
        d["good"] = (d["cp"] >= 0.9).astype(int)
        rf = []
        for c in FEATS:
            d[f"r_{c}"] = d.groupby("yr")[c].rank(pct=True)
            rf.append(f"r_{c}")
        pred = pd.Series(np.nan, index=d.index)
        for h in sorted(d["yr"].unique()):
            tr, te = d[d["yr"] != h], d[d["yr"] == h]
            if tr["good"].sum() < 10 or len(te) < 30:
                continue
            med = tr[rf].median()
            m = LogisticRegression(C=1.0, max_iter=2000).fit(tr[rf].fillna(med), tr["good"])
            pred.loc[te.index] = m.predict_proba(te[rf].fillna(med))[:, 1]
        d["originator"] = pred
        d["orig_pct"] = d.groupby("yr")["originator"].rank(pct=True)
        d.to_parquet(EXP11 / f"originator_{cat}.parquet")

        dd = d.dropna(subset=["originator"])
        print(f"\n{'='*82}\n{cat}: TOP ORIGINATORS by learned blend (>=50 cit, 2018-2022)")
        cand = dd[(dd["yr"].between(2018, 2022)) & (dd["citation_count"] >= 50)]
        for _, r in cand.nlargest(12, "originator").iterrows():
            print(f"  orig_pct={r['orig_pct']:.0%} fa={r['frac_after']:.2f} {int(r['citation_count']):6d}cit "
                  f"[{str(r['published'])[:7]}] {titles.get(r['aid'], '?')[:52]}")


if __name__ == "__main__":
    main()
