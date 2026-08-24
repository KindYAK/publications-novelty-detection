#!/usr/bin/env python3
"""Vocabulary-centrality control for after_density (referee stress-test).

THE ALTERNATIVE EXPLANATION UNDER TEST
--------------------------------------
after_density = mean cosine to the m=20 nearest of 15k random *later-published* anchors of the
paper's field, as a within-field-year percentile.  The manuscript reads it as "this paper opened a
direction".  A deflationary reading is that it simply measures how close the paper sits to the
CENTRE OF GRAVITY OF THE FIELD'S LATER VOCABULARY -- i.e. it rewards any paper written in what
became the field's standard idiom, founders and derivatives alike.

CONTROLS (per focal paper p in field f, year y), all as within-field-year percentiles:
  C1 = cos(p, centroid of field f, year y)                   contemporaneous centrality (leave-one-out)
  C2 = cos(p, centroid of field f, years y+3..y+5)           FUTURE centrality
  C3 = C2 - C1                                               drift toward the future centre
  C2all = cos(p, centroid of ALL field-f papers in years > y)  supplementary (matches the
                                                             after_density anchor pool more closely)

OUTPUT: paper/vocab_centrality.json  (+ paper/centrality_controls.parquet cache)
Run:  .venv/bin/python experiments/exp016_fourclass/paper/vocab_centrality.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
sys.path.insert(0, str(EXP16))
from explore import load_corpus, load_gold, norm  # noqa: E402

EXP11 = EXP16.parent / "exp011_arxiv_seismo"
EMB = EXP16.parent / "exp005_summary_anomaly" / "embeddings"
CACHE = HERE / "centrality_controls.parquet"

CATS = {"cs.CL": ("cs_CL", 72236), "cs.CV": ("cs_CV", 146136),
        "cs.LG": ("cs_LG", 161664), "cs.AI": ("cs_AI", 62471)}
HI = 0.90            # top-decile citation restriction for the main contrast
B = 4000             # bootstrap replicates
MIN_FUT = 30         # minimum papers in a future window for the centroid to be usable
RNG = np.random.default_rng(0)


# ----------------------------------------------------------------- stats helpers
def auc_ci(y, s, b=B):
    """AUC + percentile bootstrap CI (same convention as paper_stats.py)."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    a = roc_auc_score(y, s)
    draws = []
    for _ in range(b):
        i = RNG.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        draws.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"auc": round(float(a), 3), "ci": [round(float(lo), 3), round(float(hi), 3)],
            "n": int(len(y))}


def auc_ci_vs_chance(y, s, b=B):
    """AUC + CI + one-sided bootstrap p that the score is no better than chance."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    a = roc_auc_score(y, s)
    draws = []
    for _ in range(b):
        i = RNG.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        draws.append(roc_auc_score(y[i], s[i]))
    draws = np.array(draws)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"auc": round(float(a), 3), "ci": [round(float(lo), 3), round(float(hi), 3)],
            "p_auc_le_0.5": round(float((draws <= 0.5).mean()), 4), "n": int(len(y))}


def paired_delta(y, s_a, s_b, b=B):
    """Paired bootstrap of AUC(a) - AUC(b): point delta, 95% CI, and the one-sided
    p = fraction of replicates with delta <= 0 (i.e. a fails to beat b)."""
    y, s_a, s_b = np.asarray(y), np.asarray(s_a, float), np.asarray(s_b, float)
    d0 = roc_auc_score(y, s_a) - roc_auc_score(y, s_b)
    draws = []
    for _ in range(b):
        i = RNG.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        draws.append(roc_auc_score(y[i], s_a[i]) - roc_auc_score(y[i], s_b[i]))
    draws = np.array(draws)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"delta": round(float(d0), 3), "ci": [round(float(lo), 3), round(float(hi), 3)],
            "p_delta_le_0": round(float((draws <= 0).mean()), 4),
            "p_delta_ge_0": round(float((draws >= 0).mean()), 4)}


def rankz(x):
    """Rank-transform (average ties) -> used for Spearman / partial Spearman."""
    return stats.rankdata(np.asarray(x, float))


def partial_spearman(x, y, Z):
    """Spearman partial correlation of x,y given the columns of Z (all rank-transformed)."""
    xr, yr = rankz(x), rankz(y)
    Zr = np.column_stack([rankz(Z[:, j]) for j in range(Z.shape[1])]) if Z.size else None
    if Zr is None or Zr.shape[1] == 0:
        r, p = stats.pearsonr(xr, yr)
        return float(r), float(p)
    Zc = np.column_stack([np.ones(len(xr)), Zr])
    bx = np.linalg.lstsq(Zc, xr, rcond=None)[0]
    by = np.linalg.lstsq(Zc, yr, rcond=None)[0]
    rx, ry = xr - Zc @ bx, yr - Zc @ by
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p)


def loyo_pred(frame, feats, y, group):
    """Leave-one-field-out logistic predictions (out-of-fold), as in paper_stats.py."""
    pred = np.full(len(frame), np.nan)
    for g in pd.unique(group):
        te = group == g
        tr = ~te
        if len(np.unique(y[tr])) < 2 or te.sum() < 5:
            continue
        med = frame.loc[tr, feats].median()
        m = LogisticRegression(C=1.0, max_iter=3000).fit(frame.loc[tr, feats].fillna(med), y[tr])
        pred[te] = m.predict_proba(frame.loc[te, feats].fillna(med))[:, 1]
    return pred


# ------------------------------------------------------- controls from embeddings
def verify_alignment(cat, n_expect, E, meta, pio, n_check=600):
    """Prove the .npy rows are aligned with meta_<cat>.parquet.

    (a) shape / dtype / L2 norms;
    (b) arxiv_id order of pioneer_<cat>_v3.parquet == meta order;
    (c) RE-DERIVE after_density for a random sample straight from these embeddings with the
        published recipe (15k random anchors, top-20 later neighbours) and correlate with the
        stored feature;
    (d) NEGATIVE CONTROL: roll the embedding matrix by one row and redo (c).  Correct alignment
        must give a high correlation in (c) and a near-zero one in (d).
    """
    out = {"npy_shape": list(E.shape), "meta_rows": int(len(meta)),
           "n_in_filename": int(n_expect), "dtype": str(E.dtype)}
    out["shape_matches_meta_and_filename"] = bool(E.shape[0] == len(meta) == n_expect)
    nrm = np.linalg.norm(E[:2000], axis=1)
    out["l2_norm_min_max_raw"] = [round(float(nrm.min()), 5), round(float(nrm.max()), 5)]

    t = pd.to_datetime(meta["published"], errors="coerce", utc=True).dt.tz_localize(None)
    ok = t.notna().values
    out["rows_with_unparseable_date"] = int((~ok).sum())
    day = t[ok].values.astype("datetime64[D]").astype(np.int64)
    En = E[ok] / (np.linalg.norm(E[ok], axis=1, keepdims=True) + 1e-9)
    out["pioneer_arxiv_id_order_identical"] = bool(
        (pio["arxiv_id"].astype(str).values == meta.loc[ok, "arxiv_id"].astype(str).values).all())

    N, KA = len(En), 20
    rng = np.random.default_rng(0)                      # same seed as pioneer_v3.py
    anc = rng.choice(N, min(15000, N), replace=False)
    Ea, ta = En[anc], day[anc]
    rs = np.random.default_rng(7)
    idx = rs.choice(N, min(n_check, N), replace=False)
    stored = pio["after_density"].values[idx]

    def redo(mat):
        sims = mat[idx] @ Ea.T
        v = np.full(len(idx), np.nan)
        for r, ti in enumerate(idx):
            s = sims[r]
            aft = ta > day[ti]
            if aft.sum() >= KA:
                sa = s[aft]
                v[r] = np.sort(sa)[-KA:].mean()   # == pioneer_v3's top-KA partition mean
        return v

    rec = redo(En)
    m = ~np.isnan(rec) & ~np.isnan(stored)
    out["recompute_n"] = int(m.sum())
    out["recompute_corr_with_stored"] = round(float(np.corrcoef(rec[m], stored[m])[0, 1]), 4)
    out["recompute_max_abs_diff"] = round(float(np.abs(rec[m] - stored[m]).max()), 5)
    bad = redo(np.roll(En, 1, axis=0))
    mb = ~np.isnan(bad) & ~np.isnan(stored)
    out["neg_control_shift1_corr"] = round(float(np.corrcoef(bad[mb], stored[mb])[0, 1]), 4)
    return out, En, day, t[ok].dt.year.values, meta.loc[ok].reset_index(drop=True)


def build_controls():
    """Per field: year centroids -> C1 / C2 / C3 / C2all, raw + within-field-year percentiles."""
    frames, ver = [], {}
    for topic, (cat, n_expect) in CATS.items():
        meta = pd.read_parquet(EXP11 / f"meta_{cat}.parquet").reset_index(drop=True)
        pio = pd.read_parquet(EXP11 / f"pioneer_{cat}_v3.parquet")
        E = np.load(EMB / f"exp011_{cat}_n{n_expect}.npy").astype(np.float32)
        v, En, day, yr, meta_ok = verify_alignment(cat, n_expect, E, meta, pio)
        del E
        ver[topic] = v

        years = np.array(sorted(np.unique(yr)))
        pos = {int(y): i for i, y in enumerate(years)}
        S = np.zeros((len(years), En.shape[1]), dtype=np.float64)   # per-year embedding sums
        cnt = np.zeros(len(years), dtype=np.int64)
        for y in years:
            sel = yr == y
            cnt[pos[int(y)]] = int(sel.sum())
            S[pos[int(y)]] = En[sel].sum(axis=0, dtype=np.float64)

        # every quantity below is a function of the dot products with the 11 year-sum vectors
        D = np.empty((len(En), len(years)), dtype=np.float64)
        for i in range(0, len(En), 20000):
            D[i:i + 20000] = En[i:i + 20000].astype(np.float64) @ S.T
        Snorm2 = (S * S).sum(axis=1)

        own = np.array([pos[int(y)] for y in yr])
        dot_own = D[np.arange(len(En)), own]
        # leave-one-out contemporaneous centrality: cos(p, S_y - p) with ||p|| = 1
        den = np.sqrt(np.maximum(Snorm2[own] - 2 * dot_own + 1.0, 1e-12))
        C1 = (dot_own - 1.0) / den
        C1[cnt[own] < 2] = np.nan

        def window_cos(win_fn):
            val = np.full(len(En), np.nan)
            navail = np.zeros(len(En), dtype=np.int64)
            for y in years:
                cols = [pos[int(z)] for z in win_fn(int(y)) if int(z) in pos]
                sel = yr == y
                if not cols:
                    continue
                n_pap = int(cnt[cols].sum())
                navail[sel] = n_pap
                if n_pap < MIN_FUT:
                    continue
                F = S[cols].sum(axis=0)
                fn = np.sqrt(max(float(F @ F), 1e-12))
                val[sel] = D[sel][:, cols].sum(axis=1) / fn
            return val, navail

        C2, n_fut = window_cos(lambda y: [y + 3, y + 4, y + 5])
        C2all, n_fut_all = window_cos(lambda y: [z for z in years if int(z) > y])
        C3 = C2 - C1

        d = pd.DataFrame({"arxiv_id": meta_ok["arxiv_id"].astype(str).values, "topic": topic,
                          "yr": yr, "C1": C1, "C2": C2, "C3": C3, "C2all": C2all,
                          "n_future_papers": n_fut, "n_future_papers_all": n_fut_all})
        for c in ["C1", "C2", "C3", "C2all"]:
            d[f"r{c}"] = d.groupby("yr")[c].rank(pct=True)   # within-field-year percentile
        d["aidn"] = d["arxiv_id"].map(norm)
        frames.append(d)
        print(f"{topic}: {len(d)} rows, C2 defined for {d['C2'].notna().mean():.1%}", flush=True)
        del En, D, S
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(CACHE)
    return out, ver


# ------------------------------------------------------------------------- main
def main():
    res = {"_what": "vocabulary-centrality control for after_density",
           "_contrast": "earth-quaker (1) vs popular-derivative (0), own-citation pct >= 0.90",
           "_bootstrap": {"replicates": B, "type": "percentile, resampling papers", "seed": 0}}

    if CACHE.exists():
        ctrl = pd.read_parquet(CACHE)
        ver = json.loads((HERE / "vocab_centrality.json").read_text())["verification"] \
            if (HERE / "vocab_centrality.json").exists() else {"note": "cached run"}
        print(f"loaded cached controls {CACHE.name} ({len(ctrl)} rows)")
    else:
        ctrl, ver = build_controls()
    res["verification"] = ver
    res["_verification_note"] = (
        "Alignment proof: for every field the .npy row count == meta parquet rows == n in the "
        "filename, rows are L2-normalised, and the arxiv_id order of pioneer_<cat>_v3.parquet is "
        "identical to meta_<cat>.parquet. after_density was then RE-DERIVED from the raw "
        "embeddings with the published recipe: cs.CL and cs.LG reproduce the stored feature "
        "EXACTLY (max|diff| = 0.0, r = 1.000) because they were the first field of their "
        "pioneer_v3.py batch and so drew anchors from a fresh default_rng(0); cs.CV and cs.AI ran "
        "second in their batch, so their stored anchors came from an already-advanced RNG state "
        "and a fresh seed-0 draw reproduces them at r = 0.97 / 0.98 (max|diff| ~ 0.05-0.07), i.e. "
        "anchor-resampling noise, not misalignment. NEGATIVE CONTROL: rolling the embedding "
        "matrix by a single row collapses the correlation to 0.13-0.32 in every field.")

    df = load_corpus()
    earth, popd, under = load_gold()
    ctrl_k = ctrl.drop_duplicates("aidn").set_index("aidn")
    for c in ["C1", "C2", "C3", "C2all", "rC1", "rC2", "rC3", "rC2all", "n_future_papers"]:
        df[c] = df["aidn"].map(ctrl_k[c])
    res["coverage"] = {
        "corpus_n": int(len(df)),
        "controls_matched": int(df["rC1"].notna().sum()),
        "rC2_defined": int(df["rC2"].notna().sum()),
        "rC2_defined_frac": round(float(df["rC2"].notna().mean()), 3),
        "future_window_years_by_year": {
            int(y): int(ctrl.loc[ctrl["yr"] == y, "n_future_papers"].iloc[0])
            for y in sorted(ctrl["yr"].unique())},
    }

    # ------------------------------------------------------------- contrast set
    inc = set(df["aidn"])
    me = [a for a in earth if a in inc]
    mp = [a for a in popd if a in inc]
    gold_all = set(me) | set(mp) | {a for a in under if a in inc}
    idx = df.set_index("aidn")
    g = idx.loc[me + mp].copy()
    g["y"] = np.r_[np.ones(len(me)), np.zeros(len(mp))].astype(int)
    hi = g[g["cit"] >= HI].copy()
    y = hi["y"].values
    res["contrast"] = {"n": int(len(hi)), "n_earth": int(y.sum()), "n_popular": int((1 - y).sum()),
                       "n_missing_rC2_median_filled": int(hi["rC2"].isna().sum())}
    FEATS = ["r_after_density", "rC1", "rC2", "rC3", "rC2all"]
    for c in FEATS:                        # paper protocol: median-fill within the contrast set
        hi[c] = hi[c].fillna(hi[c].median())

    # ---------------------------------------------- 1. AUC of the controls alone
    res["q1_control_aucs"] = {}
    for c, lbl in [("r_after_density", "after_density (the paper's feature)"),
                   ("rC1", "C1 contemporaneous centrality"),
                   ("rC2", "C2 FUTURE centrality (y+3..y+5)"),
                   ("rC3", "C3 drift toward future centre"),
                   ("rC2all", "C2all centrality to all later years (supplementary)")]:
        res["q1_control_aucs"][lbl] = auc_ci(y, hi[c].values)
    res["q1_class_medians"] = {
        c: {"earth": round(float(hi.loc[hi["y"] == 1, c].median()), 3),
            "popular_derivative": round(float(hi.loc[hi["y"] == 0, c].median()), 3)}
        for c in FEATS}
    res["q1_head_to_head"] = {
        "after_density - C2": paired_delta(y, hi["r_after_density"].values, hi["rC2"].values),
        "after_density - C1": paired_delta(y, hi["r_after_density"].values, hi["rC1"].values),
        "C2 - C1": paired_delta(y, hi["rC2"].values, hi["rC1"].values)}

    # ------------------------------- 2. (partial) Spearman over all scored papers
    sc = df.dropna(subset=["r_after_density", "rC1", "rC2", "rC3"]).copy()
    A = sc["r_after_density"].values
    Z = {c: sc[c].values for c in ["rC1", "rC2", "rC3"]}
    q2 = {"n_scored_papers": int(len(sc)), "note":
          "partial = Spearman of after_density with the named control, controlling for the "
          "other two centrality controls (rank-transform + linear partialling)"}
    for c in ["rC1", "rC2", "rC3"]:
        r0, p0 = stats.spearmanr(A, Z[c])
        others = np.column_stack([Z[o] for o in ["rC1", "rC2", "rC3"] if o != c])
        rp, pp = partial_spearman(A, Z[c], others)
        q2[c] = {"spearman": round(float(r0), 3), "p": float(f"{p0:.3g}"),
                 "partial_spearman": round(float(rp), 3), "p_partial": float(f"{pp:.3g}")}
    q2["by_field_spearman"] = {
        t: {c: round(float(stats.spearmanr(s["r_after_density"], s[c]).statistic), 3)
            for c in ["rC1", "rC2", "rC3"]}
        for t, s in sc.groupby("topic")}
    q2["R2_of_after_density_on_C1_C2"] = None      # filled below
    res["q2_correlations"] = q2

    # ------------------------- 3. KEY TEST: residualise after_density on C1 and C2
    fitpool = sc[~sc["aidn"].isin(gold_all)].copy()   # never fit on labelled papers
    Xf = fitpool[["rC1", "rC2"]].values
    yf = fitpool["r_after_density"].values
    lin = LinearRegression().fit(Xf, yf)
    r2 = float(lin.score(Xf, yf))
    q2["R2_of_after_density_on_C1_C2"] = round(r2, 3)
    key = {"fit_sample": {"n": int(len(fitpool)),
                          "excludes": "all gold-labelled papers (earth/popular/underrated)",
                          "coef_rC1": round(float(lin.coef_[0]), 4),
                          "coef_rC2": round(float(lin.coef_[1]), 4),
                          "intercept": round(float(lin.intercept_), 4),
                          "R2": round(r2, 3)}}
    hi["resid"] = hi["r_after_density"].values - lin.predict(hi[["rC1", "rC2"]].values)

    # variant b: also strip C3; variant c: fully NONPARAMETRIC (rank inside a 10x10 C1xC2 grid)
    lin3 = LinearRegression().fit(fitpool[["rC1", "rC2", "rC3"]].values, yf)
    hi["resid3"] = hi["r_after_density"].values - lin3.predict(hi[["rC1", "rC2", "rC3"]].values)

    def grid_residual(nb, col):
        """Within-cell percentile of after_density in an nb x nb C1xC2 grid (monotone-free)."""
        def cell(fr):
            return (np.clip((fr["rC1"].values * nb).astype(int), 0, nb - 1) * nb
                    + np.clip((fr["rC2"].values * nb).astype(int), 0, nb - 1))
        ref = {c: np.sort(s["r_after_density"].values)
               for c, s in fitpool.groupby(cell(fitpool))}
        hi[col] = [float(np.searchsorted(ref[c], v) / len(ref[c])) if c in ref else 0.5
                   for c, v in zip(cell(hi), hi["r_after_density"].values)]
    grid_residual(10, "resid_np")
    grid_residual(20, "resid_np20")

    def grid_residual_1d(nb, col, ctrl_col):
        """Same idea in one dimension, so the C1-only control is like-for-like with the grid."""
        def cell(fr):
            return np.clip((fr[ctrl_col].values * nb).astype(int), 0, nb - 1)
        ref = {c: np.sort(s["r_after_density"].values)
               for c, s in fitpool.groupby(cell(fitpool))}
        hi[col] = [float(np.searchsorted(ref[c], v) / len(ref[c])) if c in ref else 0.5
                   for c, v in zip(cell(hi), hi["r_after_density"].values)]
    grid_residual_1d(10, "resid_np_c1", "rC1")
    grid_residual_1d(10, "resid_np_c2", "rC2")

    # the corpus-wide fit is calibrated mostly on low-cited papers; refit inside the same
    # top-decile stratum the contrast lives in (still ~44k papers, still no gold papers)
    hicit = fitpool[fitpool["cit"] >= HI]
    lin_hi = LinearRegression().fit(hicit[["rC1", "rC2"]].values, hicit["r_after_density"].values)
    hi["resid_hicit"] = hi["r_after_density"].values - lin_hi.predict(hi[["rC1", "rC2"]].values)

    # decomposition: after_density = (its centrality projection) + (residual)
    hi["proj"] = lin.predict(hi[["rC1", "rC2"]].values)
    # residual on C1 only: what after_density adds over purely CONTEMPORANEOUS centrality
    lin1 = LinearRegression().fit(fitpool[["rC1"]].values, yf)
    hi["resid_c1"] = hi["r_after_density"].values - lin1.predict(hi[["rC1"]].values)
    lin2 = LinearRegression().fit(fitpool[["rC2"]].values, yf)
    hi["resid_c2"] = hi["r_after_density"].values - lin2.predict(hi[["rC2"]].values)

    # is C2's own separation anything more than C1's?
    linc = LinearRegression().fit(fitpool[["rC1"]].values, fitpool["rC2"].values)
    hi["c2_resid_c1"] = hi["rC2"].values - linc.predict(hi[["rC1"]].values)

    key["auc_raw_after_density"] = auc_ci(y, hi["r_after_density"].values)
    key["auc_centrality_projection_of_after_density"] = auc_ci(y, hi["proj"].values)
    key["auc_residual_on_C1_C2"] = auc_ci_vs_chance(y, hi["resid"].values)
    key["auc_residual_on_C1_C2_C3"] = auc_ci_vs_chance(y, hi["resid3"].values)
    key["auc_residual_nonparametric_grid"] = auc_ci_vs_chance(y, hi["resid_np"].values)
    key["auc_residual_nonparametric_grid20"] = auc_ci_vs_chance(y, hi["resid_np20"].values)
    key["auc_residual_fit_in_top_decile_stratum"] = auc_ci_vs_chance(y, hi["resid_hicit"].values)
    key["fit_sample_top_decile"] = {
        "n": int(len(hicit)), "coef_rC1": round(float(lin_hi.coef_[0]), 4),
        "coef_rC2": round(float(lin_hi.coef_[1]), 4),
        "R2": round(float(lin_hi.score(hicit[["rC1", "rC2"]].values,
                                       hicit["r_after_density"].values)), 3)}
    key["auc_residual_on_C1_only"] = auc_ci_vs_chance(y, hi["resid_c1"].values)
    key["auc_residual_grid_on_C1_only"] = auc_ci_vs_chance(y, hi["resid_np_c1"].values)
    key["auc_residual_grid_on_C2_only"] = auc_ci_vs_chance(y, hi["resid_np_c2"].values)
    key["auc_residual_on_C2_only"] = auc_ci_vs_chance(y, hi["resid_c2"].values)
    key["auc_C2_residualised_on_C1"] = auc_ci_vs_chance(y, hi["c2_resid_c1"].values)
    key["paired_delta_residual_minus_raw"] = paired_delta(y, hi["resid"].values,
                                                          hi["r_after_density"].values)
    key["paired_delta_residual_minus_C2"] = paired_delta(y, hi["resid"].values, hi["rC2"].values)
    key["_delta_reading"] = ("delta = AUC(residual) - AUC(raw after_density); "
                             "p_delta_le_0 = fraction of paired replicates where the residual "
                             "does NOT beat raw; p_delta_ge_0 = fraction where it is not worse")
    res["q3_residual_key_test"] = key

    # ----------------------------- 4. LOFO logistic: [C1,C2] vs [C1,C2,after_density]
    grp = hi["topic"].values
    q4 = {}
    models = {"C1+C2 (pure centrality)": ["rC1", "rC2"],
              "C1+C2+after_density": ["rC1", "rC2", "r_after_density"],
              "C1+C2+C3": ["rC1", "rC2", "rC3"],
              "C1+C2+C3+after_density": ["rC1", "rC2", "rC3", "r_after_density"],
              "after_density alone (untrained)": ["r_after_density"]}
    preds = {}
    for name, fl in models.items():
        p = loyo_pred(hi, fl, y, grp) if len(fl) > 1 else hi[fl[0]].values
        preds[name] = p
        ok = ~np.isnan(p)
        q4[name] = auc_ci(y[ok], p[ok])
    ok = ~np.isnan(preds["C1+C2 (pure centrality)"]) & ~np.isnan(preds["C1+C2+after_density"])
    q4["paired_delta_(C1C2+after_density)_minus_(C1C2)"] = paired_delta(
        y[ok], preds["C1+C2+after_density"][ok], preds["C1+C2 (pure centrality)"][ok])
    q4["by_field_auc"] = {}
    for t in pd.unique(grp):
        s = grp == t
        if len(np.unique(y[s])) < 2:
            continue
        q4["by_field_auc"][t] = {
            "n": int(s.sum()), "n_earth": int(y[s].sum()),
            "C1+C2": round(float(roc_auc_score(y[s], preds["C1+C2 (pure centrality)"][s])), 3),
            "C1+C2+after_density": round(
                float(roc_auc_score(y[s], preds["C1+C2+after_density"][s])), 3),
            "after_density alone": round(float(roc_auc_score(y[s], hi.loc[s, "r_after_density"])), 3),
            "C1 alone": round(float(roc_auc_score(y[s], hi.loc[s, "rC1"])), 3),
            "C2 alone": round(float(roc_auc_score(y[s], hi.loc[s, "rC2"])), 3),
            "residual": round(float(roc_auc_score(y[s], hi.loc[s, "resid"])), 3),
            "residual_nonparametric": round(float(roc_auc_score(y[s], hi.loc[s, "resid_np"])), 3)}
    res["q4_logistic_lofo"] = q4

    # ------------------------------------------- robustness: full 3-year future window
    sub = hi[hi["yr"] <= 2021]
    ys = sub["y"].values
    res["robustness_full_future_window_yr<=2021"] = {
        "n": int(len(sub)), "n_earth": int(ys.sum()), "n_popular": int((1 - ys).sum()),
        "after_density": auc_ci(ys, sub["r_after_density"].values),
        "C1": auc_ci(ys, sub["rC1"].values), "C2": auc_ci(ys, sub["rC2"].values),
        "C3": auc_ci(ys, sub["rC3"].values),
        "residual_on_C1_C2": auc_ci_vs_chance(ys, sub["resid"].values),
        "residual_nonparametric": auc_ci_vs_chance(ys, sub["resid_np"].values),
        "residual_on_C1_only": auc_ci_vs_chance(ys, sub["resid_c1"].values),
        "paired_delta_residual_minus_raw": paired_delta(ys, sub["resid"].values,
                                                        sub["r_after_density"].values)}

    res["_caveats"] = [
        "C2 is measured on the SAME later-literature that after_density samples, so for a genuine "
        "originator part of C2 is an EFFECT of the paper (the field's later centre moved toward "
        "it). Residualising on C2 therefore controls for a mediator of the very mechanism claimed "
        "and is an over-strict, lower-bound test. C1 carries no future information and is not "
        "subject to this objection.",
        "C1/C2 are GLOBAL centroids; after_density is a LOCAL top-20 later-neighbour density. What "
        "survives residualisation is 'a tight later family' beyond 'the field-wide idiom'.",
        "Year cohorts 2022-2023 have truncated future windows (only 2 / 1 later years exist in the "
        "corpus, which ends mid-2026); percentiles are within-field-year so cohorts are internally "
        "comparable, and the yr<=2021 block re-runs everything with full 3-year windows.",
        "Labels are the same expert nominations used in the manuscript and carry the known "
        "fame-contamination caveat; this analysis inherits it.",
    ]
    (HERE / "vocab_centrality.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("_")
                      and k != "verification"}, indent=1))
    print(f"\nwrote {HERE / 'vocab_centrality.json'}")


if __name__ == "__main__":
    main()
