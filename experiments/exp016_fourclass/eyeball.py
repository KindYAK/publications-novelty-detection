#!/usr/bin/env python3
"""Eyeball the ORDINARY-gold sample: reproduce the exact 200 random low-cit papers from metrics4,
print predicted cell + titles + influential-citation count, to spot anything that actually deserves
another class (data-gap famous papers = high influential but low cit; recognizable titles; the 39
that the method routed to FORGOTTEN)."""
from pathlib import Path
import pandas as pd
from explore import load_corpus, load_gold

DATA = Path(__file__).resolve().parent.parent.parent / "data/processed/v3/dataset_v3.parquet"
HI, THR = 0.90, 0.77


def predicted(i, o):
    return ("EARTH" if i >= HI and o >= THR else "POPULAR" if i >= HI
            else "FORGOTTEN" if o >= THR else "ORDINARY")


def main():
    df = load_corpus().drop_duplicates("aidn")
    earth, popd, under = load_gold()
    meta = pd.read_parquet(DATA, columns=["arxiv_id", "title", "categories", "influential_citation_count"])
    meta["arxiv_id"] = meta["arxiv_id"].astype(str)
    tmap = dict(zip(meta["arxiv_id"], meta["title"]))
    imap = dict(zip(meta["arxiv_id"], pd.to_numeric(meta["influential_citation_count"], errors="coerce").fillna(0)))
    pmap = dict(zip(meta["arxiv_id"], meta["categories"].map(lambda c: c[0] if len(c) else "")))
    gold = set(earth) | set(popd) | set(under) | {"2009.06857", "2005.09167", "2008.00312", "1607.00279"}
    df["prim"] = df["aidn"].map(pmap)
    cand = df[(df["cit"].between(0.10, 0.50)) & df["yr"].between(2015, 2022)
              & (df["prim"] == df["topic"]) & (~df["aidn"].isin(gold))]
    ordn = cand.sample(min(200, len(cand)), random_state=0)
    ordn["pred"] = [predicted(i, o) for i, o in zip(ordn["cit"], ordn["r_after_density"].fillna(0))]
    ordn["title"] = ordn["aidn"].map(tmap)
    ordn["infl"] = ordn["aidn"].map(imap)

    print(f"ORDINARY-gold sample n={len(ordn)}: predicted "
          f"{(ordn['pred'] == 'ORDINARY').sum()} ORDINARY, {(ordn['pred'] == 'FORGOTTEN').sum()} FORGOTTEN\n")
    print("=== the 39 routed to FORGOTTEN (high originator, low cit) — candidates for 'other class' ===")
    for _, r in ordn[ordn["pred"] == "FORGOTTEN"].sort_values("r_after_density", ascending=False).iterrows():
        print(f"  orig{r['r_after_density']:.2f} cit{r['cit']:.2f} infl{int(r['infl']):>3d} [{r['topic']}] {str(r['title'])[:72]}")
    print("\n=== ORDINARY-predicted but HIGH influential-citations (possible data-gap / mislabel) ===")
    od = ordn[ordn["pred"] == "ORDINARY"].sort_values("infl", ascending=False)
    for _, r in od.head(18).iterrows():
        print(f"  infl{int(r['infl']):>3d} cit{r['cit']:.2f} orig{r['r_after_density']:.2f} [{r['topic']}] {str(r['title'])[:72]}")


if __name__ == "__main__":
    main()
