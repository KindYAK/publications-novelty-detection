#!/usr/bin/env python3
"""Diagnose WHY single-summary kNN novelty is anti-correlated with citations."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

PROJECT = Path(__file__).resolve().parent.parent.parent
EXP1 = PROJECT / "experiments" / "exp001_embeddings" / "data"
EXP5 = PROJECT / "experiments" / "exp005_summary_anomaly"
EMB_CACHE = EXP5 / "embeddings"
CACHE = EXP5 / "summaries"

import run_exp  # noqa


def main():
    df = run_exp.build_base_df()
    sums = run_exp.load_summaries("novelty", "fulltext")
    have = df[df["paper_id"].isin(sums.keys())].copy().reset_index(drop=True)
    emb = np.load(EMB_CACHE / "novelty__fulltext.npy")
    assert len(emb) == len(have)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)

    # --- base rates ---
    print("=== Citation base rates (all valid papers) ===")
    cit = have["citation_count"].fillna(0)
    print(f"  <=9:  {(cit<=9).mean()*100:.1f}%")
    print(f"  <=19: {(cit<=19).mean()*100:.1f}%")
    print(f"  <=49: {(cit<=49).mean()*100:.1f}%")
    print(f"  median citations: {cit.median():.0f}")

    # --- novelty deciles vs median citations ---
    nov = run_exp.knn_novelty(emb, have["year"].values, k=10, pool="mean")
    have["nov"] = nov
    test = have[(have["year"] >= 2019) & have["citation_count"].notna()].copy()
    print(f"\n=== Summary-novelty decile vs citations (test set n={len(test)}) ===")
    test["nov_decile"] = pd.qcut(test["nov"], 10, labels=False, duplicates="drop")
    g = test.groupby("nov_decile").agg(
        median_cit=("citation_count", "median"),
        mean_cit=("citation_count", "mean"),
        n=("citation_count", "size"),
    )
    print(g.to_string())
    r, _ = spearmanr(test["nov"], np.log1p(test["citation_count"]))
    print(f"  spearman(nov, log cit) = {r:.4f}")

    # --- centrality hypothesis: are high-cit papers CLOSE to corpus centroid? ---
    print("\n=== Centrality: cosine distance to prior centroid vs citations ===")
    years = have["year"].values
    cosdist = np.full(len(have), np.nan)
    for y in sorted(set(years.tolist())):
        pm = years < y
        cm = years == y
        if pm.sum() < 30 or cm.sum() == 0:
            continue
        cen = emb[pm].mean(axis=0)
        cen /= np.linalg.norm(cen) + 1e-10
        cosdist[cm] = 1 - emb[cm] @ cen
    have["cosdist_centroid"] = cosdist
    t2 = have[(have["year"] >= 2019) & have["citation_count"].notna()]
    r2, _ = spearmanr(t2["cosdist_centroid"].dropna(),
                      np.log1p(t2.loc[t2["cosdist_centroid"].notna(), "citation_count"]))
    print(f"  spearman(dist_to_centroid, log cit) = {r2:.4f}  (negative => high-cit papers are CENTRAL)")

    # --- where do golden HIGH papers sit, and who are their nearest neighbors? ---
    print("\n=== Golden HIGH papers: novelty percentile + nearest prior neighbor ===")
    have["nov_pct"] = have["nov"].rank(pct=True) * 100
    pid_to_i = {p: i for i, p in enumerate(have["paper_id"])}
    for frag in run_exp.GOLDEN_HIGH:
        m = have["title"].str.contains(frag, case=False, na=False, regex=False)
        if not m.any():
            continue
        row = have[m].iloc[0]
        i = pid_to_i[row["paper_id"]]
        # nearest prior neighbor
        yr = row["year"]
        pm = have["year"].values < yr
        if pm.sum() >= 5:
            prior_idx = np.where(pm)[0]
            sims = emb[prior_idx] @ emb[i]
            order = np.argsort(-sims)[:3]
            nbrs = [f"{have.iloc[prior_idx[o]]['title'][:42]} (sim={sims[o]:.2f})" for o in order]
        else:
            nbrs = ["<insufficient prior>"]
        print(f"  [{row['nov_pct']:5.1f}pct] {row['title'][:48]:48s} ({int(yr)}, {int(row['citation_count'])}cit)")
        for nb in nbrs:
            print(f"            near: {nb}")


if __name__ == "__main__":
    main()
