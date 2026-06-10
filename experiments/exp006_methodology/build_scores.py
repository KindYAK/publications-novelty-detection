#!/usr/bin/env python3
"""exp006 — build a master per-paper scores table from exp005's cached embeddings.

Output: scores.parquet with one row per paper and one column per novelty score:
  ref_pipeline      : exp001 p_nn_novelty (original chunked pipeline, mean-pool)
  abstract          : kNN novelty on raw abstract embedding
  summary           : kNN novelty on holistic conceptual summary embedding [the proposal]
  ideas6_mean/max   : 1-call novelty-focused idea list (6 ideas), mean/max-pool
  ideas26_mean/max  : 1-call comprehensive idea list (26 ideas), mean/max-pool
  chunked_mean/max  : chunked per-passage extraction (14 ideas), mean/max-pool

Everything is computed from cached .npy embeddings — zero API cost.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EXP6 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP5))

import run_exp          # noqa: E402
import build_ladder     # noqa: E402


def main():
    df = run_exp.build_base_df()
    pid_to_year = dict(zip(df["paper_id"], df["year"]))
    scores = df[["paper_id", "title", "year", "citation_count"]].copy()
    # bring influential citations + fulltext length for confound analysis
    subset = pd.read_parquet(EXP5.parent / "exp001_embeddings" / "data" / "subset.parquet")
    scores = scores.merge(
        subset[["acl_id", "influential_citation_count", "abstract", "fulltext_path"]],
        left_on="paper_id", right_on="acl_id", how="left").drop(columns=["acl_id"])

    scores["ref_pipeline"] = df["p_nn_novelty"]

    # --- abstract ---
    have = df.dropna(subset=["abstract"]).copy()
    have = have[have["abstract"].str.len() >= 40].reset_index(drop=True)
    emb = np.load(EXP5 / "embeddings" / "abstract_raw.npy")
    nov = run_exp.knn_novelty(emb, have["year"].values, k=10, pool="mean")
    scores["abstract_knn"] = scores["paper_id"].map(dict(zip(have["paper_id"], nov)))

    # --- holistic summary ---
    sums = run_exp.load_summaries("novelty", "fulltext")
    have = df[df["paper_id"].isin(sums.keys())].copy().reset_index(drop=True)
    emb = np.load(EXP5 / "embeddings" / "novelty__fulltext.npy")
    nov = run_exp.knn_novelty(emb, have["year"].values, k=10, pool="mean")
    scores["summary"] = scores["paper_id"].map(dict(zip(have["paper_id"], nov)))

    # --- idea sources ---
    name_map = {"novelty": "ideas6", "comprehensive": "ideas26", "chunked": "chunked"}
    for source, sname in name_map.items():
        idea_map = build_ladder.load_idealists(build_ladder.IDEA_SOURCES[source])
        order = [p for p in df["paper_id"] if p in idea_map]
        idea_embs, idea_pid = build_ladder.embed_all_ideas(idea_map, order, source)
        scores[f"{sname}_n_ideas"] = scores["paper_id"].map(
            {p: len(idea_map[p]) for p in order})
        for how in ["mean", "max"]:
            pe, pids = build_ladder.pool_paper_embeddings(idea_embs, idea_pid, order, how=how)
            nov = run_exp.knn_novelty(pe, np.array([pid_to_year[p] for p in pids]), k=10, pool="mean")
            scores[f"{sname}_{how}"] = scores["paper_id"].map(dict(zip(pids, nov)))
        print(f"  {sname}: {len(order)} papers scored")

    # fulltext length
    def ft_len(pid):
        p = EXP5.parent.parent / "data" / "processed" / "v3" / "acl_all_fulltext" / (
            str(pid).replace(".", "_").replace("/", "_") + ".txt")
        try:
            return p.stat().st_size
        except OSError:
            return np.nan
    scores["fulltext_chars"] = scores["paper_id"].map(ft_len)
    scores = scores.drop(columns=["abstract"])

    out = EXP6 / "scores.parquet"
    scores.to_parquet(out)
    print(f"saved {out}: {len(scores)} rows, cols={list(scores.columns)}")


if __name__ == "__main__":
    main()
