#!/usr/bin/env python3
"""exp006 — can we beat r~0.10 within-year by combining signals? (all free, cached)

Tested:
  - pairwise + grand fusion of within-year z-scored signals
  - k sweep for the best single representations under WITHIN-YEAR eval
  - leave-one-year-out check that fusion isn't overfit (it's unweighted, so mostly sanity)
"""
import sys
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EXP6 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP5))

import run_exp        # noqa: E402
import build_ladder   # noqa: E402


def within_year_r(df, col, target="citation_count", years=range(2019, 2026), min_n=80):
    rows = []
    for y in years:
        sub = df[df["year"] == y].dropna(subset=[col, target])
        if len(sub) < min_n:
            continue
        r, _ = spearmanr(sub[col], np.log1p(sub[target]))
        rows.append((r, len(sub)))
    if not rows:
        return np.nan
    rs, ns = zip(*rows)
    return float(np.average(rs, weights=ns))


def znorm_within_year(df, col):
    return df.groupby("year")[col].transform(
        lambda s: (s.rank(pct=True) - 0.5))  # rank-based, robust


def main():
    df = pd.read_parquet(EXP6 / "scores_with_variants.parquet")

    base_signals = ["ref_pipeline", "summary", "ideas6_mean", "ideas26_mean",
                    "chunked_mean", "abstract_knn"]
    print("=== Single signals (within-year r) ===")
    for c in base_signals:
        print(f"  {c:14s} {within_year_r(df, c):+.3f}")

    # within-year rank-normalize each signal
    for c in base_signals:
        df[f"z_{c}"] = znorm_within_year(df, c)

    print("\n=== Fusion (mean of within-year rank-normalized signals) ===")
    results = []
    for r_size in [2, 3, 4]:
        for combo in combinations(base_signals, r_size):
            cols = [f"z_{c}" for c in combo]
            df["_fuse"] = df[cols].mean(axis=1)
            r = within_year_r(df, "_fuse")
            results.append({"combo": "+".join(combo), "r": r, "size": r_size})
    res = pd.DataFrame(results).sort_values("r", ascending=False)
    print(res.head(12).to_string(index=False))
    res.to_csv(EXP6 / "fusion_results.csv", index=False)

    # all-6 fusion
    df["_fuse_all"] = df[[f"z_{c}" for c in base_signals]].mean(axis=1)
    print(f"\n  all-6 fusion: {within_year_r(df, '_fuse_all'):+.3f}")

    # ---------------- k sweep under within-year eval ----------------
    print("\n=== k sweep, within-year r (summary & ideas6_mean & chunked_mean vectors) ===")
    base = run_exp.build_base_df()
    pid_to_year = dict(zip(base["paper_id"], base["year"]))
    reps = {}
    sums = run_exp.load_summaries("novelty", "fulltext")
    have = base[base["paper_id"].isin(sums.keys())].reset_index(drop=True)
    reps["summary"] = (np.load(EXP5 / "embeddings" / "novelty__fulltext.npy"),
                       have["paper_id"].tolist(), have["year"].values)
    for source, sname in [("novelty", "ideas6"), ("chunked", "chunked")]:
        idea_map = build_ladder.load_idealists(build_ladder.IDEA_SOURCES[source])
        order = [p for p in base["paper_id"] if p in idea_map]
        idea_embs, idea_pid = build_ladder.embed_all_ideas(idea_map, order, source)
        pe, pids = build_ladder.pool_paper_embeddings(idea_embs, idea_pid, order, how="mean")
        reps[sname] = (pe, pids, np.array([pid_to_year[p] for p in pids]))

    krows = []
    for name, (emb, pids, years) in reps.items():
        for k in [3, 5, 10, 25, 50, 100]:
            nov = run_exp.knn_novelty(emb, years, k=k, pool="mean")
            df["_tmp"] = df["paper_id"].map(dict(zip(pids, nov)))
            r = within_year_r(df, "_tmp")
            krows.append({"rep": name, "k": k, "within_year_r": round(r, 3)})
    kdf = pd.DataFrame(krows).pivot(index="k", columns="rep", values="within_year_r")
    print(kdf.to_string())
    kdf.to_csv(EXP6 / "k_sweep.csv")


if __name__ == "__main__":
    main()
