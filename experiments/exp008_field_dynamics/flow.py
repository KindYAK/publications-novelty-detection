#!/usr/bin/env python3
"""exp008 — the field as a FLUID: three cross-domain tricks, all causal, all free.

1. SEMANTIC FLOW FIELD (particle-image-velocimetry style):
   At each paper's location in idea-space, estimate the LOCAL velocity of the field
   from PRIOR papers only: regress neighbor embeddings on publication year.
   Decompose the paper's novelty displacement d = e - mean(prior kNN) into
       alignment = cos(d, v)        (with-the-current vs cross-current novelty)
   Hypothesis: novelty ALONG the flow -> TRAILBLAZER; novelty ACROSS it -> ISOLATE.

2. DMD (dynamic mode decomposition, fluid dynamics):
   Fit ridge-regularized linear dynamics on the yearly field centroids (PCA-d space,
   years < y only), predict the centroid 2 years AHEAD; score each paper by
   future_pull = cos(e, predicted_future) - cos(e, current_centroid).

3. LOW-RANK + RESIDUAL (Robust-PCA framing):
   Mainstream = rank-r subspace of prior papers; subspace novelty = norm of the
   paper's component OUTSIDE that subspace ("the part no combination of existing
   work can reconstruct").
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EXP7 = Path(__file__).resolve().parent.parent / "exp007_interpretable"
EXP8 = Path(__file__).resolve().parent
EXP8.mkdir(exist_ok=True)
sys.path.insert(0, str(EXP5))
sys.path.insert(0, str(EXP7))

import run_exp        # noqa: E402
import build_ladder   # noqa: E402
from temporal_profiles import GOLDEN  # noqa: E402

K = 30          # neighbors for local flow estimation
RANK = 64       # mainstream subspace rank
DMD_DIM = 8     # PCA dim for centroid dynamics


def load_embeddings():
    base = run_exp.build_base_df()
    pid_to_year = dict(zip(base["paper_id"], base["year"]))
    im = build_ladder.load_idealists(build_ladder.IDEA_SOURCES["novelty"])
    order = [p for p in base["paper_id"] if p in im]
    ie, ip = build_ladder.embed_all_ideas(im, order, "novelty")
    pe, pids = build_ladder.pool_paper_embeddings(ie, ip, order, how="mean")
    pe = pe / (np.linalg.norm(pe, axis=1, keepdims=True) + 1e-10)
    years = np.array([pid_to_year[p] for p in pids]).astype(int)
    meta = base.set_index("paper_id").loc[pids][["title", "year", "citation_count"]].reset_index()
    return pe.astype(np.float32), np.array(pids), years, meta


def within_year(df, col, lo=2005, hi=2021, min_n=60):
    val = df[(df["year"] >= lo) & (df["year"] <= hi)].dropna(subset=[col, "citation_count"])
    wy = []
    for y in sorted(val["year"].unique()):
        sub = val[val["year"] == y]
        if len(sub) < min_n:
            continue
        r, _ = spearmanr(sub[col], np.log1p(sub["citation_count"]))
        wy.append((r, len(sub)))
    if not wy:
        return np.nan, 0
    rs, ns = zip(*wy)
    return float(np.average(rs, weights=ns)), int(sum(ns))


def cohort_pct(values, years, window=2, min_n=50):
    out = np.full(len(values), np.nan)
    for i in range(len(values)):
        if np.isnan(values[i]):
            continue
        v = values[np.abs(years - years[i]) <= window]
        v = v[~np.isnan(v)]
        if len(v) >= min_n:
            out[i] = float((v < values[i]).mean() * 100)
    return out


def main():
    pe, pids, years, meta = load_embeddings()
    N, D = pe.shape
    print(f"papers: {N}, dim {D}")
    out = meta.copy()

    # ============ 1. semantic flow field ============
    align = np.full(N, np.nan)
    nov_mag = np.full(N, np.nan)
    flow_speed = np.full(N, np.nan)
    for y in sorted(set(years.tolist())):
        cur = np.where(years == y)[0]
        prior = np.where(years < y)[0]
        if len(prior) < 200 or len(cur) == 0:
            continue
        t = years[prior].astype(np.float64)
        if t.std() < 1.0:
            continue
        nn = NearestNeighbors(n_neighbors=min(K, len(prior)), metric="cosine").fit(pe[prior])
        _, idx = nn.kneighbors(pe[cur])
        for ci, nbrs in zip(cur, idx):
            gi = prior[nbrs]
            E = pe[gi].astype(np.float64)
            tt = years[gi].astype(np.float64)
            if tt.std() < 0.8:        # neighborhood has no temporal spread -> no velocity
                continue
            tc = tt - tt.mean()
            v = (E * tc[:, None]).sum(axis=0) / (tc ** 2).sum()   # OLS slope: d(embedding)/d(year)
            d = pe[ci].astype(np.float64) - E.mean(axis=0)
            nv, ndd = np.linalg.norm(v), np.linalg.norm(d)
            if nv < 1e-9 or ndd < 1e-9:
                continue
            align[ci] = float(d @ v / (nv * ndd))
            nov_mag[ci] = float(ndd)
            flow_speed[ci] = float(nv)

    out["flow_align"] = align
    out["nov_mag"] = nov_mag
    out["flow_speed"] = flow_speed
    out["aligned_novelty"] = align * nov_mag   # signed: how far ahead ALONG the current

    print("\n=== 1. Flow field: within-year r vs log-citations ===")
    for c in ["flow_align", "nov_mag", "aligned_novelty", "flow_speed"]:
        r, n = within_year(out, c)
        print(f"  {c:18s} r={r:+.3f} (n={n})")

    # quadrants among high-novelty papers: with-current vs cross-current
    out["nov_pct"] = cohort_pct(nov_mag, years)
    out["align_pct"] = cohort_pct(align, years)
    span = out[(out["year"] >= 2010) & (out["year"] <= 2020)].dropna(subset=["nov_pct", "align_pct"])
    hi_n = span["nov_pct"] >= 70
    print("\n  Among HIGH-NOVELTY papers (top 30% displacement), split by flow alignment:")
    for name, q in [("WITH-CURRENT (align >= 70pct)", span[hi_n & (span["align_pct"] >= 70)]),
                    ("CROSS-CURRENT (align <= 30pct)", span[hi_n & (span["align_pct"] <= 30)])]:
        print(f"    {name:32s} n={len(q):4d} median cit={q['citation_count'].median():5.0f} "
              f"p90={q['citation_count'].quantile(0.9):6.0f}")
    print("  Low-novelty control, same split:")
    lo_n = span["nov_pct"] <= 30
    for name, q in [("with-current", span[lo_n & (span["align_pct"] >= 70)]),
                    ("cross-current", span[lo_n & (span["align_pct"] <= 30)])]:
        print(f"    {name:32s} n={len(q):4d} median cit={q['citation_count'].median():5.0f}")

    print("\n  Golden set (cohort pct):")
    for tier, frags in GOLDEN.items():
        for frag in frags:
            m = out["title"].str.contains(frag, case=False, na=False, regex=False)
            if m.any():
                r = out[m].iloc[0]
                print(f"    [{tier.upper():4s}] align={r['align_pct']:5.1f}pct nov={r['nov_pct']:5.1f}pct  "
                      f"{r['title'][:48]} ({int(r['year'])})")

    # ============ 2. DMD: predict the field's future centroid ============
    # PCA basis from earliest years only (causal enough for a basis; dynamics strictly causal)
    yr_list = sorted(set(years.tolist()))
    cents = {y: pe[years == y].mean(axis=0) for y in yr_list if (years == y).sum() >= 30}
    cy = sorted(cents.keys())
    C = np.stack([cents[y] for y in cy])                  # (T, D)
    Cc = C - C.mean(axis=0)
    _, _, Vt = np.linalg.svd(Cc, full_matrices=False)
    P = Vt[:DMD_DIM].T                                    # (D, d)
    X = Cc @ P                                            # (T, d) centroid trajectory

    future_pull = np.full(N, np.nan)
    for y in cy:
        ti = cy.index(y)
        if ti < 8:                                        # need history to fit dynamics
            continue
        Xp, Xf = X[:ti - 1], X[1:ti]                      # pairs strictly before y
        lam = 1e-2
        A = np.linalg.solve(Xp.T @ Xp + lam * np.eye(DMD_DIM), Xp.T @ Xf).T
        x = X[ti - 1]                                     # last observed state (year y-1)
        for _ in range(3):                                # roll 3 years ahead -> year y+2
            x = A @ x
        pred = C.mean(axis=0) + P @ x                     # back to embedding space
        pred /= np.linalg.norm(pred) + 1e-10
        cur_c = cents[cy[ti - 1]] / (np.linalg.norm(cents[cy[ti - 1]]) + 1e-10)
        m = years == y
        future_pull[m] = pe[m] @ pred - pe[m] @ cur_c
    out["dmd_future_pull"] = future_pull
    r, n = within_year(out, "dmd_future_pull")
    print(f"\n=== 2. DMD future-pull: within-year r={r:+.3f} (n={n}) ===")

    # ============ 3. low-rank mainstream + residual novelty ============
    sub_nov = np.full(N, np.nan)
    for y in sorted(set(years.tolist())):
        cur = years == y
        prior = years < y
        if prior.sum() < 300 or cur.sum() == 0:
            continue
        Ep = pe[prior] - pe[prior].mean(axis=0)
        _, _, Vt = np.linalg.svd(Ep, full_matrices=False)
        B = Vt[:min(RANK, Vt.shape[0])]                   # mainstream basis
        Ec = pe[cur] - pe[prior].mean(axis=0)
        res = Ec - (Ec @ B.T) @ B
        sub_nov[cur] = np.linalg.norm(res, axis=1) / (np.linalg.norm(Ec, axis=1) + 1e-10)
    out["subspace_novelty"] = sub_nov
    r, n = within_year(out, "subspace_novelty")
    print(f"\n=== 3. Subspace (low-rank residual) novelty: within-year r={r:+.3f} (n={n}) ===")
    both = out.dropna(subset=["subspace_novelty", "nov_mag"])
    rho, _ = spearmanr(both["subspace_novelty"], both["nov_mag"])
    print(f"    correlation with kNN novelty magnitude: rho={rho:+.2f}")

    # fused directional score
    val = out.copy()
    for c in ["aligned_novelty", "dmd_future_pull"]:
        val[f"z_{c}"] = val.groupby("year")[c].transform(lambda s: s.rank(pct=True) - 0.5)
    val["flow_fused"] = val[["z_aligned_novelty", "z_dmd_future_pull"]].mean(axis=1)
    r, n = within_year(val, "flow_fused")
    print(f"\n=== Fused (aligned_novelty + dmd_future_pull): within-year r={r:+.3f} (n={n}) ===")

    out.to_parquet(EXP8 / "flow_scores.parquet")
    print(f"\nsaved {EXP8/'flow_scores.parquet'}")


if __name__ == "__main__":
    main()
