#!/usr/bin/env python3
"""Validate that exp005's knn_novelty reproduces exp004's precomputed knn_mean_pool.

exp004 has, per topic: idea_embeddings.npy, ideas.json, metrics.parquet (with
knn_mean_pool & knn_max_pool already computed by the original pipeline).
We recompute mean-pool kNN with OUR code and check correlation ~1.0.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

import run_exp

PROJECT = Path(__file__).resolve().parent.parent.parent
EXP4 = PROJECT / "experiments" / "exp004_multi_topic"


def main():
    for topic in ["transformers", "diffusion_models", "federated_learning"]:
        td = EXP4 / topic
        ideas = json.loads((td / "ideas.json").read_text())
        idea_embs = np.load(td / "idea_embeddings.npy")
        metrics = pd.read_parquet(td / "metrics.parquet")
        papers = pd.read_parquet(td / "papers.parquet")

        # ideas.json is a list of {paper_id, ideas:[...]}; idea_embeddings.npy is the
        # flat embedding of every idea in order. Reconstruct flat paper-id per idea.
        flat_pid = []
        for it in ideas:
            for _ in it["ideas"]:
                flat_pid.append(it["paper_id"])
        flat_pid = np.array(flat_pid)
        print(f"\n=== {topic} ===")
        print(f"  papers={len(papers)} ideas.json papers={len(ideas)} flat ideas={len(flat_pid)} emb rows={len(idea_embs)}")
        if len(flat_pid) != len(idea_embs):
            print("  MISMATCH between flat idea count and embedding rows -> skip")
            continue

        pid_to_year = dict(zip(papers["paper_id"], papers["year"]))
        # mean-pool per paper
        order = [it["paper_id"] for it in ideas]
        rows, pids = [], []
        for pid in order:
            m = flat_pid == pid
            if m.sum() == 0:
                continue
            v = idea_embs[m].mean(axis=0)
            v = v / (np.linalg.norm(v) + 1e-10)
            rows.append(v); pids.append(pid)
        pe = np.array(rows, dtype=np.float32)
        years = np.array([pid_to_year.get(p, 0) for p in pids])
        my_nov = run_exp.knn_novelty(pe, years, k=10, pool="mean")

        comp = pd.DataFrame({"paper_id": pids, "my_mean_nov": my_nov}).merge(
            metrics[["paper_id", "knn_mean_pool", "knn_max_pool", "citation_count", "year"]],
            on="paper_id", how="inner")
        comp = comp.dropna(subset=["my_mean_nov", "knn_mean_pool"])
        pr, _ = pearsonr(comp["my_mean_nov"], comp["knn_mean_pool"])
        sr, _ = spearmanr(comp["my_mean_nov"], comp["knn_mean_pool"])
        print(f"  MY mean-pool vs stored knn_mean_pool: pearson={pr:.3f} spearman={sr:.3f} (n={len(comp)})")
        # also check citation correlation of both on test set
        test = comp[comp["year"] >= 2020].dropna(subset=["citation_count"])
        if len(test) > 50:
            r_mine, _ = spearmanr(test["my_mean_nov"], np.log1p(test["citation_count"]))
            r_theirs, _ = spearmanr(test["knn_mean_pool"], np.log1p(test["citation_count"]))
            print(f"  citation-corr: mine={r_mine:+.4f}  stored knn_mean_pool={r_theirs:+.4f}  (n_test={len(test)})")


if __name__ == "__main__":
    main()
