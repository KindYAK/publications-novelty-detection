#!/usr/bin/env python3
"""Side experiment, not used in the paper: what if the neighbourhood were searched over the whole
field instead of a 15,000-paper anchor sample?

The published axis takes the mean cosine to the m nearest ANCHORS published after a paper, where the
anchors are a fixed random sample of 15,000 papers per field. This script recomputes the same
statistic EXACTLY over every paper of the field, with no sampling and no approximation, and asks
whether the main-contrast AUC improves.

An exact search is affordable here because only the evaluated papers need scoring: the 140 contrast
papers plus a reference sample per field-year used to turn the raw statistic into a percentile.

The percentile is taken two ways. `full_index` ranks within publication year over the four fields
pooled, which is the figure the manuscript quotes. `full_index_field_year` ranks within field and
year, as the manuscript defines the normalisation of the axis itself. Both leave the conclusion
where it is.

Writes full_index_probe.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
ROOT = EXP16.parent.parent
sys.path.insert(0, str(EXP16))
from explore import load_corpus, load_gold, norm  # noqa: E402

EMB = ROOT / "experiments/exp005_summary_anomaly/embeddings"
META = ROOT / "experiments/exp011_arxiv_seismo"
CATS = {"cs.CL": "cs_CL", "cs.CV": "cs_CV", "cs.LG": "cs_LG", "cs.AI": "cs_AI"}
MS = [20, 100, 200, 400]  # neighbourhood sizes to try; 20 is the published one
M = max(MS)
REF_PER_YEAR = 400        # reference sample per field-year for the percentile
HI = 0.90
B = 4000
CHUNK = 2048


def boot(y, s, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s, float)
    d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], s[i]))
    return {"auc": round(float(roc_auc_score(y, s)), 3),
            "ci": [round(float(np.percentile(d, 2.5)), 3),
                   round(float(np.percentile(d, 97.5)), 3)], "n": int(len(y))}


def paired(y, a, b_, seed=1):
    rng = np.random.default_rng(seed)
    y, a, b_ = np.asarray(y), np.asarray(a, float), np.asarray(b_, float)
    d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b_[i]))
    d = np.array(d)
    return {"delta": round(float(roc_auc_score(y, a) - roc_auc_score(y, b_)), 3),
            "ci": [round(float(np.percentile(d, 2.5)), 3),
                   round(float(np.percentile(d, 97.5)), 3)],
            "p_one_sided": round(float((d <= 0).mean()), 4)}


def field_scores(cat, want, rng):
    """Exact top-M after-density over the whole field for `want` (a set of normalised ids)."""
    meta = pd.read_parquet(META / f"meta_{cat}.parquet").reset_index(drop=True)
    n = len(meta)
    E = np.load(EMB / f"exp011_{cat}_n{n}.npy", mmap_mode="r")
    assert E.shape[0] == n, (E.shape, n)
    t = pd.to_datetime(meta["published"], utc=True, errors="coerce").values.astype("datetime64[s]")
    yr = pd.to_datetime(meta["published"], utc=True, errors="coerce").dt.year.values
    aid = meta["arxiv_id"].map(norm).values

    # query rows: the wanted papers plus a reference sample per year
    idx_want = np.flatnonzero(pd.Series(aid).isin(want).values)
    ref = []
    for y in np.unique(yr[~pd.isna(yr)]):
        pool = np.flatnonzero((yr == y))
        if len(pool):
            ref.append(rng.choice(pool, size=min(REF_PER_YEAR, len(pool)), replace=False))
    q = np.unique(np.concatenate([idx_want] + ref)) if ref else idx_want

    X = np.array(E[q], dtype=np.float32, copy=True)
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    out = np.full(len(q), np.nan, dtype=np.float64)
    best = np.full((len(q), M), -np.inf, dtype=np.float32)

    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        Cm = np.array(E[s:e], dtype=np.float32, copy=True)
        Cm /= (np.linalg.norm(Cm, axis=1, keepdims=True) + 1e-12)
        S = X @ Cm.T                                   # (len(q), chunk)
        later = t[None, s:e] > t[q][:, None]           # only papers published after the query
        S = np.where(later, S, -np.inf)
        cand = np.concatenate([best, S], axis=1)
        part = np.partition(cand, -M, axis=1)[:, -M:]
        best = part
    best = np.sort(best, axis=1)[:, ::-1]          # descending
    cols = {"aidn": aid[q], "yr": yr[q]}
    for m in MS:
        sl = best[:, :m]
        cols[f"ad_full_{m}"] = np.where(np.isfinite(sl).all(axis=1), sl.mean(axis=1), np.nan)
    return pd.DataFrame(cols)


def main():
    corp = load_corpus()
    earth, popd, under = load_gold()
    gold = set(earth) | set(popd) | set(under)
    rng = np.random.default_rng(0)

    parts = []
    for topic, cat in CATS.items():
        print("field", cat, flush=True)
        f = field_scores(cat, gold, rng)
        f["topic"] = topic
        for m in MS:                                   # percentile within this field and year
            f[f"r_fy_{m}"] = f.groupby("yr")[f"ad_full_{m}"].rank(pct=True)
        parts.append(f)
    A = pd.concat(parts, ignore_index=True)
    F = A.sort_values("ad_full_20", ascending=False).drop_duplicates("aidn")
    keep = ["aidn"]
    for m in MS:                                       # percentile within year, fields pooled
        F[f"r_ad_full_{m}"] = F.groupby("yr")[f"ad_full_{m}"].rank(pct=True)
        keep.append(f"r_ad_full_{m}")

    d = corp.merge(F[keep], on="aidn", how="left")
    # for the field-year percentile, take the row of the field the corpus assigns the paper to
    G = A.merge(corp[["aidn", "topic"]], on=["aidn", "topic"]).drop_duplicates("aidn")
    d = d.merge(G[["aidn"] + [f"r_fy_{m}" for m in MS]], on="aidn", how="left")
    d = d.set_index("aidn")
    me = [a for a in earth if a in d.index]
    mp = [a for a in popd if a in d.index]
    g = d.loc[me + mp].copy()
    g["y"] = np.r_[np.ones(len(me)), np.zeros(len(mp))].astype(int)
    hi = g[g["cit"] >= HI].copy()
    hi = hi[hi["r_after_density"].notna()]
    y = hi["y"].values
    res = {"_what": "exact whole-field neighbourhood search vs the published 15,000-anchor sample",
           "config": {"neighbourhood_sizes": MS, "ref_per_field_year": REF_PER_YEAR,
                      "search": "exact, no approximation",
                      "percentile": {"full_index": "within publication year, fields pooled",
                                     "full_index_field_year": "within field and year"}},
           "n": int(len(hi)), "n_pos": int(y.sum()),
           "anchor_sample_published_m20": boot(y, hi["r_after_density"].values, seed=2),
           "full_index": {}, "full_index_field_year": {}}
    field_n = {"cs.CL": 72236, "cs.CV": 146136, "cs.LG": 161664, "cs.AI": 62471}
    med_n = float(np.median(list(field_n.values())))
    for m in MS:
        c = f"r_ad_full_{m}"
        ok = hi[c].notna()
        rec = boot(y[ok.values], hi.loc[ok, c].values)
        rec["coverage_pct_of_median_field"] = round(100.0 * m / med_n, 4)
        rec["delta_vs_anchor"] = paired(y[ok.values], hi.loc[ok, c].values,
                                        hi.loc[ok, "r_after_density"].values)
        rec["spearman_vs_anchor"] = round(float(
            hi.loc[ok, [c, "r_after_density"]].corr(method="spearman").iloc[0, 1]), 3)
        res["full_index"][f"m={m}"] = rec
        c2 = f"r_fy_{m}"
        ok2 = hi[c2].notna()
        rec2 = boot(y[ok2.values], hi.loc[ok2, c2].values)
        rec2["delta_vs_anchor"] = paired(y[ok2.values], hi.loc[ok2, c2].values,
                                         hi.loc[ok2, "r_after_density"].values)
        res["full_index_field_year"][f"m={m}"] = rec2
    res["anchor_coverage_pct"] = round(100.0 * 20 / 15000, 4)
    (HERE / "full_index_probe.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
