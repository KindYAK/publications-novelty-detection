#!/usr/bin/env python3
"""Probe: is the summary-novelty failure caused by TOPIC dominating the embedding?

If the top principal components encode broad topic (which is shared by neighbors),
removing them before kNN should expose the residual 'mechanism' signal — IF one exists.
We sweep the number of removed top-PCs for both abstract and summary embeddings.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import run_exp

PROJECT = Path(__file__).resolve().parent.parent.parent
EMB_CACHE = PROJECT / "experiments" / "exp005_summary_anomaly" / "embeddings"


def remove_top_pcs(emb, n_remove):
    """Center, remove top-n principal components, return residual."""
    if n_remove <= 0:
        return emb
    X = emb - emb.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    V = Vt[:n_remove]               # (n_remove, D)
    proj = (X @ V.T) @ V            # projection onto top PCs
    return X - proj


def main():
    df = run_exp.build_base_df()
    for name, tag, loader in [
        ("abstract", "abstract_raw", None),
        ("summary", "novelty__fulltext", "novelty"),
    ]:
        emb = np.load(EMB_CACHE / f"{tag}.npy")
        if name == "abstract":
            have = df.dropna(subset=["abstract"]).copy()
            have = have[have["abstract"].str.len() >= 40].reset_index(drop=True)
        else:
            sums = run_exp.load_summaries("novelty", "fulltext")
            have = df[df["paper_id"].isin(sums.keys())].copy().reset_index(drop=True)
        assert len(emb) == len(have), f"{name}: {len(emb)} vs {len(have)}"
        yr = have["year"].values
        print(f"\n=== {name} embeddings: remove top-N PCs, then kNN(k=10,mean) ===")
        for n_rm in [0, 1, 2, 3, 5, 10, 20]:
            res = remove_top_pcs(emb, n_rm)
            nov = run_exp.knn_novelty(res.astype(np.float32), yr, k=10, pool="mean")
            have["_n"] = nov
            t = have[(have["year"] >= 2019) & have["citation_count"].notna()]
            r, _ = spearmanr(t["_n"], np.log1p(t["citation_count"]))
            print(f"  remove top-{n_rm:2d} PCs -> spearman r = {r:+.4f}")


if __name__ == "__main__":
    main()
