#!/usr/bin/env python3
"""exp012 — test my scores against the BLIND expert earth-quaker buckets.

The 4 field-expert agents nominated ~140 field-defining papers from their own knowledge
(no access to my scores). This script asks: do my citation-free originator score and my
citation-using combined score rank these independently-chosen earth-quakers at the top?

For each arXiv category corpus (cs_CL/CV/LG/AI) compute within-year:
  cit         own citation percentile
  originator  LOYO-logistic structural blend (NO own citations)
  combined    LOYO-logistic [structural + own citation], target = top-1% cited
Pool all four into one lookup (each paper lives in its source-category corpus), match the
expert papers by arXiv ID, and report where they land + recall@topK + misses.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EXP11 = Path(__file__).resolve().parent.parent / "exp011_arxiv_seismo"
EXP12 = Path(__file__).resolve().parent
CATS = ["cs_CL", "cs_CV", "cs_LG", "cs_AI"]
STRUCT = ["frac_after", "nbr_mean", "nbr_p90", "nbr_max", "prior_nov",
          "after_density", "after_cit", "n_before"]


def norm(aid):
    return re.sub(r"v\d+$", "", str(aid).strip())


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


def build_lookup():
    frames = []
    for cat in CATS:
        f = EXP11 / f"pioneer_{cat}_v3.parquet"
        if not f.exists():
            print(f"  [skip] {cat} v3 not ready")
            continue
        d = pd.read_parquet(f).dropna(subset=["frac_after"]).copy()
        d["citation_count"] = pd.to_numeric(d["citation_count"], errors="coerce").fillna(0)
        d["cit"] = d.groupby("yr")["citation_count"].rank(pct=True)
        d["giant"] = (d["cit"] >= 0.99).astype(int)
        d["good"] = (d["cit"] >= 0.90).astype(int)
        d["originator"] = loyo(d.copy(), STRUCT, "good")
        d["combined"] = loyo(d.copy(), STRUCT + ["cit"], "giant")
        d["orig_pct"] = d.groupby("yr")["originator"].rank(pct=True)
        d["comb_pct"] = d.groupby("yr")["combined"].rank(pct=True)
        d["cat"] = cat
        d["aidn"] = d["aid"].map(norm)
        frames.append(d[["aidn", "cat", "yr", "citation_count", "cit", "orig_pct", "comb_pct"]])
    return pd.concat(frames, ignore_index=True).drop_duplicates("aidn")


def main():
    buckets = json.loads((EXP12 / "expert_buckets.json").read_text())
    lut = build_lookup()
    lut_map = lut.set_index("aidn")
    print(f"\nlookup: {len(lut)} papers across {lut['cat'].nunique()} categories\n")

    all_rows = []
    for cat, papers in buckets.items():
        if cat.startswith("_"):
            continue
        rows = []
        for aid, yr, title in papers:
            if aid == "?":
                continue
            a = norm(aid)
            if a in lut_map.index:
                r = lut_map.loc[a]
                rows.append({"aid": a, "title": title, "cit": r["cit"],
                             "orig": r["orig_pct"], "comb": r["comb_pct"],
                             "ncit": int(r["citation_count"]), "found": True})
            else:
                rows.append({"aid": a, "title": title, "found": False})
        df = pd.DataFrame(rows)
        found = df[df["found"]]
        n_with_id = sum(1 for p in papers if p[0] != "?")
        print(f"=== {cat}: {len(found)}/{n_with_id} nominees found in corpus "
              f"({len(papers)-n_with_id} had no arXiv ID) ===")
        if len(found):
            for s, lbl in [("cit", "citations"), ("orig", "originator(no-cit)"), ("comb", "combined")]:
                med = found[s].median()
                top10 = (found[s] >= 0.90).mean()
                top1 = (found[s] >= 0.99).mean()
                print(f"    {lbl:20s} median pct={med:.0%}  in-top-10%={top10:.0%}  in-top-1%={top1:.0%}")
            all_rows.append(found.assign(cat=cat))
        # misses: found nominees that the originator score ranks LOW
        miss = found[found["orig"] < 0.90].sort_values("orig")
        if len(miss):
            print(f"    originator MISSES (expert earth-quaker, originator pct<90%):")
            for _, r in miss.head(6).iterrows():
                print(f"      orig={r['orig']:.0%} cit={r['cit']:.0%} ({r['ncit']}cit) {r['title'][:46]}")
        print()

    allf = pd.concat(all_rows, ignore_index=True)
    print(f"{'='*70}\nPOOLED ({len(allf)} expert earth-quakers found in corpus):")
    for s, lbl in [("cit", "citations"), ("orig", "originator (NO citations)"), ("comb", "combined")]:
        print(f"  {lbl:26s} median pct={allf[s].median():.0%}  "
              f"top-10%={ (allf[s]>=0.90).mean():.0%}  top-5%={(allf[s]>=0.95).mean():.0%}  "
              f"top-1%={(allf[s]>=0.99).mean():.0%}")
    allf.to_parquet(EXP12 / "bucket_validation.parquet")
    print(f"\nsaved {EXP12/'bucket_validation.parquet'}")


if __name__ == "__main__":
    main()
