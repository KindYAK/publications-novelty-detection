#!/usr/bin/env python3
"""Why does a representation discriminate (or not)?

If a representation makes all papers look similar (low spread, high mean pairwise
similarity), kNN-novelty cannot separate novel from routine work. We quantify, per
representation: mean nearest-neighbor cosine similarity and the coefficient of
variation of the kNN-novelty distribution on the test set.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import run_exp
import build_ladder

EMB_CACHE = Path(__file__).resolve().parent / "embeddings"


def spread_stats(emb, years, label):
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)
    years = np.asarray(years)
    # test papers
    test = years >= 2019
    # mean similarity to 10 nearest PRIOR neighbors, averaged over test papers
    sims, novs = [], []
    for y in sorted(set(years[test].tolist())):
        prior = years < y
        cur = years == y
        if prior.sum() < 30 or cur.sum() == 0:
            continue
        nn = NearestNeighbors(n_neighbors=min(10, int(prior.sum())), metric="cosine").fit(emb[prior])
        d, _ = nn.kneighbors(emb[cur])
        novs.append(d.mean(axis=1))
        sims.append(1 - d.mean(axis=1))
    nov = np.concatenate(novs)
    sim = np.concatenate(sims)
    print(f"  {label:42s} mean_nn_sim={sim.mean():.3f}  nov_mean={nov.mean():.3f}  "
          f"nov_std={nov.std():.3f}  CoV={nov.std()/max(nov.mean(),1e-9):.3f}")


def main():
    df = run_exp.build_base_df()

    # abstract
    ab = df.dropna(subset=["abstract"]).copy()
    ab = ab[ab["abstract"].str.len() >= 40].reset_index(drop=True)
    emb = np.load(EMB_CACHE / "abstract_raw.npy")
    print("Spread of each representation (higher CoV of novelty => more discriminative):")
    spread_stats(emb, ab["year"].values, "abstract (1 vec)")

    # summary
    sums = run_exp.load_summaries("novelty", "fulltext")
    have = df[df["paper_id"].isin(sums.keys())].copy().reset_index(drop=True)
    emb = np.load(EMB_CACHE / "novelty__fulltext.npy")
    spread_stats(emb, have["year"].values, "holistic summary (1 vec)")

    # idea sources -> mean-pool paper vectors
    pid_to_year = dict(zip(df["paper_id"], df["year"]))
    for source in ["novelty", "comprehensive"]:
        dirpath = build_ladder.IDEA_SOURCES[source]
        if not dirpath.exists() or not any(dirpath.glob("*.json")):
            print(f"  ideas[{source}]: not available yet")
            continue
        idea_map = build_ladder.load_idealists(dirpath)
        paper_order = [p for p in df["paper_id"] if p in idea_map]
        idea_embs, idea_pid = build_ladder.embed_all_ideas(idea_map, paper_order, source)
        pe, pids = build_ladder.pool_paper_embeddings(idea_embs, idea_pid, paper_order, how="mean")
        spread_stats(pe, np.array([pid_to_year[p] for p in pids]), f"ideas[{source}] mean-pool")


if __name__ == "__main__":
    main()
