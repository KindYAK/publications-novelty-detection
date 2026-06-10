#!/usr/bin/env python3
"""exp006 — prior-pool gap sensitivity + age-adjusted pooled validation (all free).

User question: "for paper A use all papers BEFORE it, maybe with a gap (-1 month to -inf)?"

Layer 1 (SCORE): the reference pool. Already 'all prior years'; here we vary the gap:
    gap=0   prior = years <  y      (current default; 0-12 month effective gap)
    gap=1   prior = years <  y-1
    gap=2   prior = years <  y-2
    contemp prior = years <= y, excluding self  (include same-year contemporaries)
    month   prior = arxiv-dated papers >= 1 month older (arXiv subset only, n~2.4K)

Layer 2 (VALIDATION): instead of within-year grouping, an age-adjusted POOLED protocol:
    target = citation PERCENTILE within publication year, pooled over 2019-2022,
    correlated against the RAW score. Keeps all cross-paper pairs while removing age
    from the target. (If the score itself drifts with year, this is still biased —
    which is exactly what we show.)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EXP6 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP5))

import run_exp        # noqa: E402
import build_ladder   # noqa: E402


def knn_novelty_gap(emb, time_idx, k=10, gap=0, contemp=False, min_prior=30):
    """kNN novelty with a configurable gap. time_idx: int array (year, or year*12+month).
    contemp=True: prior includes same-period papers (excluding self)."""
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)
    t = np.asarray(time_idx)
    nov = np.full(len(emb), np.nan)
    for v in sorted(set(t.tolist())):
        cur = t == v
        if contemp:
            prior = t <= v
        else:
            prior = t < (v - gap)
        n_prior = prior.sum() - (cur.sum() if contemp else 0)
        if n_prior < min_prior or cur.sum() == 0:
            continue
        P = emb[prior]
        kk = min(k + (1 if contemp else 0), len(P))
        nn = NearestNeighbors(n_neighbors=kk, metric="cosine").fit(P)
        d, _ = nn.kneighbors(emb[cur])
        if contemp:
            d = d[:, 1:]  # drop self-match (distance 0)
        nov[cur] = d.mean(axis=1)
    return nov


def within_year_r(df, col, years=range(2019, 2023), min_n=80):
    rows = []
    for y in years:
        sub = df[df["year"] == y].dropna(subset=[col, "citation_count"])
        if len(sub) < min_n:
            continue
        r, _ = spearmanr(sub[col], np.log1p(sub["citation_count"]))
        rows.append((r, len(sub)))
    if not rows:
        return np.nan
    rs, ns = zip(*rows)
    return float(np.average(rs, weights=ns))


def get_reps():
    base = run_exp.build_base_df()
    pid_to_year = dict(zip(base["paper_id"], base["year"]))
    reps = {}
    sums = run_exp.load_summaries("novelty", "fulltext")
    have = base[base["paper_id"].isin(sums.keys())].reset_index(drop=True)
    reps["summary"] = (np.load(EXP5 / "embeddings" / "novelty__fulltext.npy"),
                       have["paper_id"].tolist(), have["year"].values)
    im = build_ladder.load_idealists(build_ladder.IDEA_SOURCES["novelty"])
    order = [p for p in base["paper_id"] if p in im]
    ie, ip = build_ladder.embed_all_ideas(im, order, "novelty")
    pe, pids = build_ladder.pool_paper_embeddings(ie, ip, order, how="mean")
    reps["ideas6"] = (pe, pids, np.array([pid_to_year[p] for p in pids]))
    return base, reps


def main():
    df = pd.read_parquet(EXP6 / "scores.parquet")
    base, reps = get_reps()

    # ---------------- 1. year-gap sweep ----------------
    print("=== Prior-pool gap sweep (within-year r, mature 2019-2022) ===")
    for name, (emb, pids, years) in reps.items():
        line = [f"  {name:8s}"]
        for label, kw in [("gap=0 (now)", dict(gap=0)), ("gap=1y", dict(gap=1)),
                          ("gap=2y", dict(gap=2)), ("incl. same-year", dict(contemp=True))]:
            nov = knn_novelty_gap(emb, years, k=10, **kw)
            df["_t"] = df["paper_id"].map(dict(zip(pids, nov)))
            line.append(f"{label}: {within_year_r(df, '_t'):+.3f}")
        print("  ".join(line))

    # ---------------- 2. month-granular prior (arXiv-dated subset) ----------------
    print("\n=== Month-granular prior, arXiv-dated subset ('-1 month to -inf') ===")
    subset = pd.read_parquet(EXP5.parent / "exp001_embeddings" / "data" / "subset.parquet")
    ax = subset[["acl_id", "arxiv_id"]].copy()
    ax["arxiv_id"] = ax["arxiv_id"].fillna("")

    def parse_month(aid):
        # arxiv ids: 'YYMM.NNNNN' (2007+) — returns absolute month index or None
        if len(aid) >= 4 and aid[:4].isdigit():
            yy, mm = int(aid[:2]), int(aid[2:4])
            if 1 <= mm <= 12:
                year = 2000 + yy if yy < 90 else 1900 + yy
                return year * 12 + mm
        return None
    ax["month_idx"] = ax["arxiv_id"].map(parse_month)
    pid_to_month = dict(zip(ax["acl_id"], ax["month_idx"]))

    for name, (emb, pids, years) in reps.items():
        months = np.array([pid_to_month.get(p) or -1 for p in pids], dtype=float)
        keep = months > 0
        emb_m = emb[keep]
        pids_m = [p for p, k in zip(pids, keep) if k]
        m_idx = months[keep].astype(int)
        # month prior with 1-month gap
        nov = knn_novelty_gap(emb_m, m_idx, k=10, gap=1, min_prior=100)
        df["_tm"] = df["paper_id"].map(dict(zip(pids_m, nov)))
        r_month = within_year_r(df, "_tm")
        # same subset, plain year prior (for apples-to-apples)
        yr_m = np.array([int(y) for y, k in zip(years, keep) if k])
        nov_y = knn_novelty_gap(emb_m, yr_m, k=10, gap=0, min_prior=100)
        df["_ty"] = df["paper_id"].map(dict(zip(pids_m, nov_y)))
        r_year = within_year_r(df, "_ty")
        n_scored = df["_tm"].notna().sum()
        print(f"  {name:8s} month-prior(gap=1mo): {r_month:+.3f}   year-prior same subset: {r_year:+.3f}   (n scored={n_scored})")

    # ---------------- 3. age-adjusted POOLED validation ----------------
    print("\n=== Age-adjusted pooled validation (target = citation pctile within year) ===")
    mature = df[(df["year"] >= 2019) & (df["year"] <= 2022)].copy()
    mature["cit_pct"] = mature.groupby("year")["citation_count"].rank(pct=True)
    print(f"  {'score':14s} {'pooled raw-score vs cit-pct':>28s} {'within-year (ref)':>18s}")
    for col in ["ref_pipeline", "summary", "ideas6_mean", "chunked_mean", "chunked_max"]:
        sub = mature.dropna(subset=[col, "cit_pct"])
        r_pool, _ = spearmanr(sub[col], sub["cit_pct"])
        r_wy = within_year_r(df, col)
        print(f"  {col:14s} {r_pool:+28.3f} {r_wy:+18.3f}")
    print("\n  If pooled(raw) != within-year, the residual gap is the score's own year-drift")
    print("  leaking into the pooled estimate — the reason within-year is the safe protocol.")


if __name__ == "__main__":
    main()
