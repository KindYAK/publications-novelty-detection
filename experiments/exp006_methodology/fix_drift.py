#!/usr/bin/env python3
"""exp006 — drift-free scoring + audit of the trash-detection claim.

methodology.py showed kNN novelty scores drift with year (prior pool grows -> distances
shrink), which aligned with citation maturity and inflated pooled correlations.

Fixes tested here (all from cached embeddings, $0):
  A. FIXED-SIZE PRIOR: kNN against a fixed random subsample (n=800) of prior papers
     -> distance scale no longer depends on year.
  B. WINDOWED PRIOR (3y): compare only against the last 3 years.
  C. WITHIN-YEAR Z-NORM: post-hoc per-year standardization of the raw score.

Also: audit the trash detector (bottom-20% by novelty -> <=19 citations).
  - original protocol: flag bottom 20% pooled over 2019+  (year-leaky)
  - honest protocol:   flag bottom 20% WITHIN each year, compare to per-year base rate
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

import run_exp          # noqa: E402
import build_ladder     # noqa: E402


def knn_novelty_fixedpool(emb, years, k=10, pool_size=800, seed=0, min_prior=50):
    """kNN novelty against a FIXED-SIZE random subsample of prior papers."""
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)
    years = np.asarray(years)
    rng = np.random.default_rng(seed)
    nov = np.full(len(emb), np.nan)
    for y in sorted(set(years.tolist())):
        prior_idx = np.where(years < y)[0]
        cur = years == y
        if len(prior_idx) < min_prior or cur.sum() == 0:
            continue
        if len(prior_idx) > pool_size:
            prior_idx = rng.choice(prior_idx, pool_size, replace=False)
        kk = min(k, len(prior_idx))
        nn = NearestNeighbors(n_neighbors=kk, metric="cosine").fit(emb[prior_idx])
        d, _ = nn.kneighbors(emb[cur])
        nov[cur] = d.mean(axis=1)
    return nov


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


def drift_r(df, col):
    sub = df[(df["year"] >= 2019)].dropna(subset=[col])
    r, _ = spearmanr(sub[col], sub["year"])
    return float(r)


def get_representation_embeddings():
    """Return {name: (emb, paper_ids, years)} for key representations from cache."""
    df = run_exp.build_base_df()
    out = {}
    # summary
    sums = run_exp.load_summaries("novelty", "fulltext")
    have = df[df["paper_id"].isin(sums.keys())].reset_index(drop=True)
    out["summary"] = (np.load(EXP5 / "embeddings" / "novelty__fulltext.npy"),
                      have["paper_id"].tolist(), have["year"].values)
    # idea sources, mean-pool paper vectors
    pid_to_year = dict(zip(df["paper_id"], df["year"]))
    for source, sname in [("novelty", "ideas6"), ("chunked", "chunked")]:
        idea_map = build_ladder.load_idealists(build_ladder.IDEA_SOURCES[source])
        order = [p for p in df["paper_id"] if p in idea_map]
        idea_embs, idea_pid = build_ladder.embed_all_ideas(idea_map, order, source)
        pe, pids = build_ladder.pool_paper_embeddings(idea_embs, idea_pid, order, how="mean")
        out[f"{sname}_meanvec"] = (pe, pids, np.array([pid_to_year[p] for p in pids]))
    return out


def main():
    scores = pd.read_parquet(EXP6 / "scores.parquet")
    reps = get_representation_embeddings()

    # ---------------- drift-free scoring variants ----------------
    print("=== Drift-free kNN variants (within-year r should be the same; drift should vanish) ===")
    print(f"{'score':28s} {'drift(vs year)':>14s} {'pooled 2019+':>13s} {'within-year':>12s}")
    rows = []
    for name, (emb, pids, years) in reps.items():
        for variant, fn in [
            ("allprior", lambda e, y: run_exp.knn_novelty(e, y, k=10, pool="mean")),
            ("fixed800", lambda e, y: knn_novelty_fixedpool(e, y, k=10, pool_size=800)),
            ("window3y", lambda e, y: run_exp.knn_novelty(e, y, k=10, pool="mean", window=3)),
        ]:
            nov = fn(emb, years)
            col = f"{name}_{variant}"
            scores[col] = scores["paper_id"].map(dict(zip(pids, nov)))
            d = drift_r(scores, col)
            sub = scores[scores["year"] >= 2019].dropna(subset=[col, "citation_count"])
            pooled, _ = spearmanr(sub[col], np.log1p(sub["citation_count"]))
            wy = within_year_r(scores, col)
            print(f"{col:28s} {d:+14.3f} {pooled:+13.3f} {wy:+12.3f}")
            rows.append({"score": col, "drift": d, "pooled": pooled, "within_year": wy})
    pd.DataFrame(rows).to_csv(EXP6 / "drift_free_variants.csv", index=False)

    # ---------------- trash detection audit ----------------
    print("\n=== TRASH DETECTION AUDIT (bottom 20% by score -> precision of <=19 citations) ===")
    test = scores[(scores["year"] >= 2019)].dropna(subset=["citation_count"])
    base_all = (test["citation_count"] <= 19).mean()
    print(f"  base rate <=19 cit, pooled 2019+: {base_all*100:.1f}%")
    for y in range(2019, 2026):
        sub = test[test["year"] == y]
        print(f"    {y}: base rate {(sub['citation_count']<=19).mean()*100:5.1f}%  (n={len(sub)})")

    for col in ["ref_pipeline", "chunked_max", "chunked_mean", "summary", "ideas6_mean"]:
        sub = test.dropna(subset=[col])
        # POOLED flagging (original protocol)
        thr = sub[col].quantile(0.20)
        flag_pool = sub[sub[col] <= thr]
        prec_pool = (flag_pool["citation_count"] <= 19).mean()
        # year composition of pooled flags
        recent_share = (flag_pool["year"] >= 2023).mean()
        # WITHIN-YEAR flagging (honest protocol)
        precs, lifts, ns = [], [], []
        for y in range(2019, 2026):
            ysub = sub[sub["year"] == y]
            if len(ysub) < 80:
                continue
            ythr = ysub[col].quantile(0.20)
            yflag = ysub[ysub[col] <= ythr]
            if len(yflag) < 10:
                continue
            p = (yflag["citation_count"] <= 19).mean()
            b = (ysub["citation_count"] <= 19).mean()
            precs.append(p); lifts.append(p - b); ns.append(len(yflag))
        prec_wy = float(np.average(precs, weights=ns)) if precs else np.nan
        lift_wy = float(np.average(lifts, weights=ns)) if lifts else np.nan
        print(f"  {col:14s} pooled prec={prec_pool*100:5.1f}% (recent-share={recent_share*100:4.1f}%)"
              f"  | within-year prec={prec_wy*100:5.1f}%  lift vs base={lift_wy*100:+5.1f}pp")

    scores.to_parquet(EXP6 / "scores_with_variants.parquet")
    print("\nsaved scores_with_variants.parquet")


if __name__ == "__main__":
    main()
