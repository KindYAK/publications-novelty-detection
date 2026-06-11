#!/usr/bin/env python3
"""exp007 — the PIONEER score: how early were you to your own semantic neighborhood?

Insight from the displacement test: displaced into the past, followers look just as novel
as breakthroughs (they inherit the same vocabulary). What separates an ORIGINATOR is
TIMING: it occupied its semantic region FIRST, and the region filled up afterwards.

pioneer(p) = over p's K nearest neighbors across ALL years:
    frac_after  = fraction published after p
    lead_years  = mean(neighbor_year - p_year)

Taxonomy (interpretable quadrants, within-cohort percentiles):
    pioneer x pre-novelty:
      high/high  = TRAILBLAZER  (opened a new region, region filled after)
      high/low   = EARLY ADOPTER (early in a forming region near existing work)
      low/high   = ISOLATE      (odd region, nobody followed)
      low/low    = ME-TOO       (late in a crowded region)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EXP7 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP5))

from temporal_profiles import build_matrix, GOLDEN  # noqa: E402

KNN = 20


def main():
    sim, pids, years, meta = build_matrix()
    N = len(pids)

    # K nearest neighbors over ALL years
    frac_after = np.full(N, np.nan)
    lead = np.full(N, np.nan)
    for i in range(N):
        nn_idx = np.argpartition(sim[i], -KNN)[-KNN:]
        dy = years[nn_idx] - years[i]
        frac_after[i] = float((dy > 0).mean())
        lead[i] = float(dy.mean())

    out = meta.copy()
    out["frac_after"] = frac_after
    out["lead_years"] = lead

    # within +-2y cohort percentiles (controls for edge effects: early papers have more "after")
    out["pioneer_pct"] = np.nan
    for i in range(N):
        coh = np.abs(years - years[i]) <= 2
        v = frac_after[coh]
        out.loc[i, "pioneer_pct"] = float((v < frac_after[i]).mean() * 100)

    # merge pre-novelty from temporal profiles
    tp = pd.read_parquet(EXP7 / "temporal_profiles.parquet")
    out = out.merge(tp[["paper_id", "pre_novelty", "pre_pct", "convergence", "conv_pct"]],
                    on="paper_id", how="left")

    # ---------------- validation ----------------
    print("=== Pioneer score: golden set (cohort percentile of frac_after) ===")
    for tier, frags in GOLDEN.items():
        for frag in frags:
            m = out["title"].str.contains(frag, case=False, na=False, regex=False)
            if m.any():
                r = out[m].iloc[0]
                print(f"  [{tier.upper():4s}] pioneer={r['pioneer_pct']:5.1f}pct  frac_after={r['frac_after']:.2f} "
                      f"lead={r['lead_years']:+.1f}y  pre={r['pre_pct']:5.1f}pct  "
                      f"{r['title'][:46]} ({int(r['year'])})")

    # citation sanity, within-year (NOT the target, just a check), mature span
    val = out[(out["year"] >= 2005) & (out["year"] <= 2021)].dropna(subset=["frac_after", "citation_count"])
    wy = []
    for y in sorted(val["year"].unique()):
        sub = val[val["year"] == y]
        if len(sub) < 60:
            continue
        r, _ = spearmanr(sub["frac_after"], np.log1p(sub["citation_count"]))
        wy.append((r, len(sub)))
    rs, ns = zip(*wy)
    print(f"\n  sanity: within-year r(frac_after, log-cit) = {np.average(rs, weights=ns):+.3f} (n={sum(ns)})")

    # combined: pioneer + convergence + pre (all citation-free)
    for c in ["frac_after", "convergence", "pre_novelty"]:
        val[f"z_{c}"] = val.groupby("year")[c].transform(lambda s: s.rank(pct=True) - 0.5)
    val["trailblazer"] = val[["z_frac_after", "z_convergence"]].mean(axis=1)
    wy2 = []
    for y in sorted(val["year"].unique()):
        sub = val[val["year"] == y].dropna(subset=["trailblazer"])
        if len(sub) < 60:
            continue
        r, _ = spearmanr(sub["trailblazer"], np.log1p(sub["citation_count"]))
        wy2.append((r, len(sub)))
    rs2, ns2 = zip(*wy2)
    print(f"  sanity: within-year r(pioneer+convergence, log-cit) = {np.average(rs2, weights=ns2):+.3f}")

    # ---------------- taxonomy quadrants ----------------
    print("\n=== Taxonomy (2010-2020): counts and median citations ===")
    span = out[(out["year"] >= 2010) & (out["year"] <= 2020)].dropna(subset=["pioneer_pct", "pre_pct"])
    hi_p = span["pioneer_pct"] >= 70
    hi_n = span["pre_pct"] >= 70
    quads = {
        "TRAILBLAZER (pioneer+, novel+)": span[hi_p & hi_n],
        "EARLY ADOPTER (pioneer+, novel-)": span[hi_p & (span["pre_pct"] <= 30)],
        "ISOLATE (pioneer-, novel+)": span[(span["pioneer_pct"] <= 30) & hi_n],
        "ME-TOO (pioneer-, novel-)": span[(span["pioneer_pct"] <= 30) & (span["pre_pct"] <= 30)],
    }
    for name, q in quads.items():
        print(f"  {name:34s} n={len(q):4d}  median cit={q['citation_count'].median():5.0f}  "
              f"p90 cit={q['citation_count'].quantile(0.9):6.0f}")

    print("\n  Top TRAILBLAZERS by frac_after (2010-2020, pre_pct>=70):")
    tb = span[hi_n].nlargest(10, "frac_after")
    for _, r in tb.iterrows():
        print(f"    fa={r['frac_after']:.2f} lead={r['lead_years']:+.1f}y  {r['title'][:62]} "
              f"({int(r['year'])}, {int(r['citation_count'])}cit)")

    out.to_parquet(EXP7 / "pioneer_scores.parquet")
    print(f"\nsaved {EXP7/'pioneer_scores.parquet'}")


if __name__ == "__main__":
    main()
