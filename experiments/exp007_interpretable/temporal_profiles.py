#!/usr/bin/env python3
"""exp007 — temporal novelty profiles: time-displacement + citation-free influence.

Core object: the full cosine-similarity matrix between paper vectors (ideas6 mean-pool,
5,234 x 5,234 — fits in RAM). Everything below is slicing of that matrix.

Three citation-free constructs:

1. DISPLACEMENT (the "inject into the past" test, done rigorously):
   For paper p (year y) and displacement k: rank p's novelty against the corpus as it
   existed k years before p's publication, WITHIN the cohort of papers actually published
   in year y-k. A breakthrough displaced into the past should rank near the top of that
   year's novelty distribution. Validated on the golden set (known breakthroughs vs
   known-incremental LOW-tier papers + matched same-year controls).

2. ANACHRONISM GAIN: how much MORE novel would p look vs a reference window ending k
   years earlier? Profile N_k(p) = mean kNN distance to papers in [y-k-W, y-k-1].

3. FIELD CONVERGENCE (influence WITHOUT citations):
   pre(p)  = kNN distance to papers BEFORE y      (how far ahead of the field it was)
   post(p) = kNN distance to papers in (y, y+3]   (how close the field came afterwards)
   convergence = pre - post. The field MOVED TOWARD a breakthrough (positive), never
   came to a niche oddity (~0 or negative), and was already sitting on incremental work
   (pre small). Two interpretable axes: (pre, convergence).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EXP6 = Path(__file__).resolve().parent.parent / "exp006_methodology"
EXP7 = Path(__file__).resolve().parent
EXP7.mkdir(exist_ok=True)
sys.path.insert(0, str(EXP5))

import run_exp        # noqa: E402
import build_ladder   # noqa: E402

K = 10
GOLDEN = {
    "high": ["GloVe: Global Vectors", "Linguistic Regularities in Continuous Space",
             "Learning Word Vectors for Sentiment Analysis",
             "Convolutional Neural Networks for Sentence Classification",
             "Learning Phrase Representations using", "Word Representations: A Simple and General Method"],
    "low": ["Named Entity Recognition with Bidirectional", "Relation Classification via Convolutional Deep",
            "Knowledge Graph Embedding via Dynamic Mapping Matrix"],
}


def build_matrix():
    base = run_exp.build_base_df()
    pid_to_year = dict(zip(base["paper_id"], base["year"]))
    im = build_ladder.load_idealists(build_ladder.IDEA_SOURCES["novelty"])
    order = [p for p in base["paper_id"] if p in im]
    ie, ip = build_ladder.embed_all_ideas(im, order, "novelty")
    pe, pids = build_ladder.pool_paper_embeddings(ie, ip, order, how="mean")
    pe = pe / (np.linalg.norm(pe, axis=1, keepdims=True) + 1e-10)
    years = np.array([pid_to_year[p] for p in pids])
    sim = pe @ pe.T            # (N, N) cosine similarity
    np.fill_diagonal(sim, -1)  # exclude self
    meta = base.set_index("paper_id").loc[pids][["title", "year", "citation_count"]].reset_index()
    return sim, np.array(pids), years, meta


def knn_dist_to_set(sim_row, mask, k=K):
    """Mean cosine DISTANCE from one paper to its k nearest in masked set."""
    s = sim_row[mask]
    if len(s) < k:
        return np.nan
    top = np.partition(s, -k)[-k:]
    return float(1 - top.mean())


def main():
    sim, pids, years, meta = build_matrix()
    N = len(pids)
    print(f"papers: {N}, sim matrix {sim.shape}")

    # ---------------- 3. field convergence (influence without citations) ----------------
    pre = np.full(N, np.nan)
    post = np.full(N, np.nan)
    for i in range(N):
        y = years[i]
        m_pre = years < y
        m_post = (years > y) & (years <= y + 3)
        if m_pre.sum() >= 50:
            pre[i] = knn_dist_to_set(sim[i], m_pre)
        if m_post.sum() >= 50:
            post[i] = knn_dist_to_set(sim[i], m_post)
    conv = pre - post

    out = meta.copy()
    out["pre_novelty"] = pre
    out["post_dist"] = post
    out["convergence"] = conv

    # validity: does convergence correlate with citations (sanity, not target)?
    val = out[(out["year"] >= 2005) & (out["year"] <= 2021)].dropna(subset=["convergence", "citation_count"])
    wy = []
    for y in sorted(val["year"].unique()):
        sub = val[val["year"] == y]
        if len(sub) < 60:
            continue
        r, _ = spearmanr(sub["convergence"], np.log1p(sub["citation_count"]))
        wy.append((r, len(sub)))
    rs, ns = zip(*wy)
    print(f"\n=== Field convergence (citation-free influence) ===")
    print(f"  sanity: within-year r(convergence, log-cit) = {np.average(rs, weights=ns):+.3f}  "
          f"(n={sum(ns)}, {len(ns)} years)")
    for y in [2014, 2018, 2021]:
        sub = val[val["year"] == y]
        if len(sub) < 60:
            continue
        r, _ = spearmanr(sub["convergence"], np.log1p(sub["citation_count"]))
        print(f"    {y}: r={r:+.3f} (n={len(sub)})")

    # quadrant view for golden papers
    print("\n  Golden papers in (pre_novelty pct, convergence pct) space (within +-2y cohort):")
    out["pre_pct"] = np.nan
    out["conv_pct"] = np.nan
    for i in range(N):
        coh = (np.abs(years - years[i]) <= 2)
        coh[i] = True
        for col, arr in [("pre_pct", pre), ("conv_pct", conv)]:
            v = arr[coh]
            if np.isnan(arr[i]) or np.sum(~np.isnan(v)) < 50:
                continue
            out.loc[i, col] = float((v[~np.isnan(v)] < arr[i]).mean() * 100)
    for tier, frags in GOLDEN.items():
        for frag in frags:
            m = out["title"].str.contains(frag, case=False, na=False, regex=False)
            if m.any():
                r = out[m].iloc[0]
                print(f"    [{tier.upper():4s}] pre={r['pre_pct']:5.1f}pct conv={r['conv_pct']:5.1f}pct  "
                      f"{r['title'][:50]} ({int(r['year'])}, {int(r['citation_count'])}cit)")

    # top-10 by convergence (mature years), for qualitative reading
    print("\n  Top 10 by convergence (2010-2020, field moved toward them):")
    top = out[(out["year"] >= 2010) & (out["year"] <= 2020)].nlargest(10, "convergence")
    for _, r in top.iterrows():
        print(f"    conv={r['convergence']:.3f} pre={r['pre_novelty']:.3f}  {r['title'][:60]} "
              f"({int(r['year'])}, {int(r['citation_count'])}cit)")

    # ---------------- 1+2. displacement test on golden set ----------------
    print("\n=== Time-displacement test (inject into past cohorts) ===")
    print("  percentile rank of displaced paper within the ACTUAL novelty distribution")
    print("  of papers published in the target year (reference corpus = before target year)")
    targets = {}
    for tier, frags in GOLDEN.items():
        for frag in frags:
            m = meta["title"].str.contains(frag, case=False, na=False, regex=False)
            if m.any():
                targets[frag[:40]] = (int(np.where(m)[0][0]), tier)
    # cache per-target-year cohort novelty distributions
    for disp in [0, 3, 6]:
        print(f"  --- displaced {disp} years into the past ---")
        for name, (i, tier) in targets.items():
            ty = int(years[i]) - disp
            m_prior = years < ty
            m_coh = years == ty
            if m_prior.sum() < 100 or m_coh.sum() < 30:
                continue
            nov_p = knn_dist_to_set(sim[i], m_prior)
            coh_idx = np.where(m_coh)[0]
            coh_nov = np.array([knn_dist_to_set(sim[j], m_prior) for j in coh_idx if j != i])
            pct = float((coh_nov < nov_p).mean() * 100)
            print(f"    [{tier.upper():4s}] {name:40s} -> {ty}: {pct:5.1f} pct of cohort (n={len(coh_nov)})")

    out.to_parquet(EXP7 / "temporal_profiles.parquet")
    print(f"\nsaved {EXP7/'temporal_profiles.parquet'}")


if __name__ == "__main__":
    main()
