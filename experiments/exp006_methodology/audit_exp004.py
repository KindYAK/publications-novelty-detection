#!/usr/bin/env python3
"""exp006 — within-year audit of exp004's cross-topic results (free, cached).

exp004 claimed: BPI_original works across all 10 topics (pooled r=+0.22 mean), kNN weak.
Same pooled-over-years protocol as exp001-005 -> same citation-age confound risk.
Here: within-year r per topic per metric, compared to the pooled numbers.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXP4 = Path(__file__).resolve().parent.parent / "exp004_multi_topic"
TOPICS = ["transformers", "reinforcement_learning", "gans", "graph_neural_networks",
          "object_detection", "neural_machine_translation", "knowledge_distillation",
          "diffusion_models", "federated_learning", "few_shot_meta_learning"]
METRICS = ["knn_max_pool", "knn_mean_pool", "D_M", "BPI_original", "combined_best"]


def within_year_r(df, col, min_n=60):
    rows = []
    for y in sorted(df["year"].dropna().unique()):
        sub = df[df["year"] == y].dropna(subset=[col, "citation_count"])
        if len(sub) < min_n:
            continue
        r, _ = spearmanr(sub[col], np.log1p(sub["citation_count"]))
        rows.append((r, len(sub)))
    if not rows:
        return np.nan, 0
    rs, ns = zip(*rows)
    return float(np.average(rs, weights=ns)), int(sum(ns))


def main():
    print(f"{'topic':28s} {'metric':14s} {'pooled':>8s} {'within-yr':>10s} {'drift':>7s}")
    agg = {m: {"pooled": [], "wy": []} for m in METRICS}
    for topic in TOPICS:
        m = pd.read_parquet(EXP4 / topic / "metrics.parquet")
        test = m[m["year"] >= 2020].dropna(subset=["citation_count"])
        for col in METRICS:
            if col not in m.columns:
                continue
            sub = test.dropna(subset=[col])
            pooled, _ = spearmanr(sub[col], np.log1p(sub["citation_count"]))
            wy, n = within_year_r(test, col)
            drift, _ = spearmanr(sub[col], sub["year"])
            agg[col]["pooled"].append(pooled)
            agg[col]["wy"].append(wy)
            if col in ("knn_max_pool", "BPI_original"):
                print(f"{topic:28s} {col:14s} {pooled:+8.3f} {wy:+10.3f} {drift:+7.2f}")
    print("\n=== MEAN over 10 topics ===")
    for col in METRICS:
        if agg[col]["pooled"]:
            print(f"  {col:14s} pooled={np.nanmean(agg[col]['pooled']):+.3f}   "
                  f"within-year={np.nanmean(agg[col]['wy']):+.3f}")


if __name__ == "__main__":
    main()
