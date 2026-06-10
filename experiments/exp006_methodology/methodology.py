#!/usr/bin/env python3
"""exp006 — methodology audit of the novelty evaluation.

Issues with the original protocol (train <2019 / test 2019+, Spearman vs log-citations):
  A. CITATION MATURITY: 2023-2025 papers haven't accumulated citations yet. If a score
     correlates with recency in ANY direction, that alone manufactures correlation.
  B. YEAR DRIFT: scores computed against "all prior years" can drift with time
     (field topic shift), confounding novelty with recency.
  C. CONFOUNDS: fulltext length, number of extracted ideas.
  D. SINGLE-SPLIT FRAGILITY: one split year, no uncertainty estimates.

Fixes implemented here:
  1. WITHIN-YEAR Spearman (rank papers only against same-year peers) — kills A and B.
  2. Mature (2019-2022) vs immature (2023-2025) test windows.
  3. Score-vs-year drift + confound correlations.
  4. Bootstrap 95% CIs on headline numbers.
  5. Alternative target: influential citations.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXP6 = Path(__file__).resolve().parent

SCORES = ["ref_pipeline", "abstract_knn", "summary", "ideas6_mean", "ideas6_max",
          "ideas26_mean", "ideas26_max", "chunked_mean", "chunked_max"]


def within_year_spearman(df, col, target="citation_count", years=range(2019, 2026), min_n=80):
    rows = []
    for y in years:
        sub = df[(df["year"] == y)].dropna(subset=[col, target])
        if len(sub) < min_n:
            continue
        r, p = spearmanr(sub[col], np.log1p(sub[target]))
        rows.append({"year": y, "r": r, "n": len(sub)})
    if not rows:
        return np.nan, []
    rs = pd.DataFrame(rows)
    wmean = float(np.average(rs["r"], weights=rs["n"]))
    return wmean, rows


def pooled_spearman(df, col, y0, y1, target="citation_count"):
    sub = df[(df["year"] >= y0) & (df["year"] <= y1)].dropna(subset=[col, target])
    if len(sub) < 80:
        return np.nan, 0
    r, _ = spearmanr(sub[col], np.log1p(sub[target]))
    return float(r), len(sub)


def bootstrap_ci(df, col, y0=2019, y1=2022, target="citation_count", n_boot=2000, seed=0):
    sub = df[(df["year"] >= y0) & (df["year"] <= y1)].dropna(subset=[col, target])
    x = sub[col].values
    yv = np.log1p(sub[target].values)
    rng = np.random.default_rng(seed)
    rs = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        r, _ = spearmanr(x[idx], yv[idx])
        rs.append(r)
    return float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))


def main():
    df = pd.read_parquet(EXP6 / "scores.parquet")
    print(f"papers: {len(df)}")

    # ---------------- 1. The headline table: protocol comparison ----------------
    print("\n=== Protocol comparison: pooled-2019+ (original) vs within-year vs mature-only ===")
    rows = []
    for col in SCORES:
        pooled_all, n_all = pooled_spearman(df, col, 2019, 2025)
        pooled_mature, n_mat = pooled_spearman(df, col, 2019, 2022)
        pooled_immature, n_imm = pooled_spearman(df, col, 2023, 2025)
        wy, per_year = within_year_spearman(df, col)
        wy_mature, _ = within_year_spearman(df, col, years=range(2019, 2023))
        rows.append({
            "score": col,
            "pooled 2019+ (orig)": round(pooled_all, 3),
            "pooled 2019-22 (mature)": round(pooled_mature, 3),
            "pooled 2023+ (immature)": round(pooled_immature, 3),
            "within-year (all)": round(wy, 3),
            "within-year 2019-22": round(wy_mature, 3),
        })
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(EXP6 / "protocol_comparison.csv", index=False)

    # ---------------- 2. Score-vs-year drift ----------------
    print("\n=== Drift: Spearman(score, year) on 2019+ — nonzero means recency confound ===")
    test = df[df["year"] >= 2019]
    cit_year_r, _ = spearmanr(test.dropna(subset=["citation_count"])["year"],
                              np.log1p(test.dropna(subset=["citation_count"])["citation_count"]))
    print(f"  [target] log-citations vs year: r={cit_year_r:+.3f}  (citation maturity confound)")
    for col in SCORES:
        sub = test.dropna(subset=[col])
        r, _ = spearmanr(sub[col], sub["year"])
        print(f"  {col:14s} vs year: r={r:+.3f}")

    # ---------------- 3. Confounds ----------------
    print("\n=== Confounds (within-year weighted mean correlation with score) ===")
    for col in SCORES:
        for conf in ["fulltext_chars"]:
            wy, _ = within_year_spearman(df.dropna(subset=[conf]), col, target=conf)
            print(f"  {col:14s} vs {conf}: within-year r={wy:+.3f}")
    # n_ideas confound for idea-based scores
    for col, nc in [("ideas6_max", "ideas6_n_ideas"), ("ideas26_max", "ideas26_n_ideas"),
                    ("chunked_max", "chunked_n_ideas"), ("chunked_mean", "chunked_n_ideas")]:
        wy, _ = within_year_spearman(df.dropna(subset=[nc]), col, target=nc)
        print(f"  {col:14s} vs {nc}: within-year r={wy:+.3f}")
    # and does target correlate with length?
    wy, _ = within_year_spearman(df.dropna(subset=["fulltext_chars"]), "fulltext_chars")
    print(f"  [target] log-citations vs fulltext_chars: within-year r={wy:+.3f}")

    # ---------------- 4. Bootstrap CIs on headline numbers ----------------
    print("\n=== Bootstrap 95% CI (pooled 2019-2022, mature citations) ===")
    for col in ["ref_pipeline", "chunked_max", "chunked_mean", "summary", "abstract_knn"]:
        lo, hi = bootstrap_ci(df, col)
        point, n = pooled_spearman(df, col, 2019, 2022)
        print(f"  {col:14s} r={point:+.3f}  CI=[{lo:+.3f}, {hi:+.3f}]  (n={n})")

    # ---------------- 5. Influential citations target ----------------
    print("\n=== Alternative target: influential citations (within-year, 2019-22) ===")
    for col in ["ref_pipeline", "chunked_max", "chunked_mean", "summary"]:
        wy, _ = within_year_spearman(df, col, target="influential_citation_count",
                                     years=range(2019, 2023))
        print(f"  {col:14s} within-year r={wy:+.3f}")

    # ---------------- 6. Per-year detail for the two key scores ----------------
    print("\n=== Per-year detail ===")
    for col in ["chunked_max", "summary", "ref_pipeline"]:
        _, per_year = within_year_spearman(df, col)
        s = "  ".join([f"{r['year']}: {r['r']:+.2f}(n={r['n']})" for r in per_year])
        print(f"  {col}:\n    {s}")


if __name__ == "__main__":
    main()
