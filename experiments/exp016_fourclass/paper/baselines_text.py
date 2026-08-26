#!/usr/bin/env python3
"""Competing text-based indicators, reimplemented on our corpus and evaluated head-to-head.

Two families, both computed without the citation graph:

KELLY-STYLE (after Kelly, Papanikolaou, Seru & Taddy, 2021). Their construction scores a document by
its textual similarity to what came before and to what came after. We reimplement it with TF-IDF
rather than embeddings, on exactly the same anchor design as our own features, so the comparison
isolates the representation: backward similarity BS, forward similarity FS, and the ratio FS/BS.

ARTS-STYLE (after Arts, Melluso & Veugelers, 2025). Novelty is the introduction of new terms, impact
is their later reuse. We take title+abstract unigrams and bigrams with corpus frequency >= 20,
determine each term's first appearance in date order over all 442K papers, and score a paper by the
number of terms it introduces and by how many later papers reuse them.

Both are normalised to within-field-year percentiles, like everything else in the paper, and
evaluated on the same contrast. Writes paper/baselines_text.parquet + baselines_text.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
EXP11 = EXP16.parent / "exp011_arxiv_seismo"
DATA = EXP16.parent.parent / "data/processed/v3/dataset_v3.parquet"
sys.path.insert(0, str(EXP16))
from explore import load_corpus, load_gold, norm  # noqa: E402

CATS = {"cs.CL": "cs_CL", "cs.CV": "cs_CV", "cs.LG": "cs_LG", "cs.AI": "cs_AI"}
ANCHOR, M, MIN_DF, HI, B = 15000, 20, 20, 0.90, 4000


def boot(y, s, seed=0, b=B):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s, float)
    d = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], s[i]))
    lo, up = np.percentile(d, [2.5, 97.5])
    return round(float(roc_auc_score(y, s)), 3), round(float(lo), 3), round(float(up), 3)


def main():
    print("loading corpus text ...", flush=True)
    d = pd.read_parquet(DATA, columns=["arxiv_id", "title", "abstract", "published", "source_category"])
    d["aidn"] = d["arxiv_id"].astype(str).map(norm)
    d = d.drop_duplicates("aidn").reset_index(drop=True)
    t = pd.to_datetime(d["published"], errors="coerce", utc=True).dt.tz_localize(None)
    d = d[t.notna()].reset_index(drop=True)
    t = t[t.notna()].reset_index(drop=True)
    d["day"] = t.values.astype("datetime64[D]").astype(np.int64)
    d["yr"] = t.dt.year.values
    d["field"] = d["source_category"].astype(str)
    text = (d["title"].fillna("") + ". " + d["abstract"].fillna("")).str.slice(0, 1200)
    print(f"  {len(d):,} papers", flush=True)

    # ---------------------------------------------------------------- ARTS-STYLE
    print("counting terms (min_df=%d, uni+bi) ..." % MIN_DF, flush=True)
    cv = CountVectorizer(min_df=MIN_DF, ngram_range=(1, 2), stop_words="english",
                         lowercase=True, dtype=np.int32, max_features=1_500_000)
    X = cv.fit_transform(text)
    X.data[:] = 1                                    # presence, not frequency
    print(f"  vocabulary {X.shape[1]:,}, nnz {X.nnz:,}", flush=True)

    order = np.argsort(d["day"].values, kind="stable")   # date order
    Xo = X[order].tocsc()
    first_row = np.full(X.shape[1], -1, dtype=np.int64)
    df_cnt = np.diff(Xo.indptr)
    for j in range(X.shape[1]):
        s, e = Xo.indptr[j], Xo.indptr[j + 1]
        if e > s:
            first_row[j] = Xo.indices[s:e].min()
    intro = np.zeros(len(d), dtype=np.int32)             # terms introduced by each paper
    reuse = np.zeros(len(d), dtype=np.int64)             # later papers reusing them
    for j in range(X.shape[1]):
        r = first_row[j]
        if r >= 0:
            intro[order[r]] += 1
            reuse[order[r]] += df_cnt[j] - 1
    d["arts_new_terms"] = intro
    d["arts_reuse"] = reuse
    d["arts_reuse_per_term"] = np.where(intro > 0, reuse / np.maximum(intro, 1), 0.0)
    print(f"  papers introducing >=1 term: {(intro > 0).mean():.1%}", flush=True)
    del X, Xo

    # ---------------------------------------------------------------- KELLY-STYLE
    print("TF-IDF forward/backward similarity, per field ...", flush=True)
    rng = np.random.default_rng(0)
    corp = load_corpus().drop_duplicates("aidn").set_index("aidn")
    earth, popd, under = load_gold()
    inc = set(corp.index)
    targets = {a for a in list(earth) + list(popd) + list(under) if a in inc}
    bs = np.full(len(d), np.nan)
    fs = np.full(len(d), np.nan)
    for field in CATS:
        idx = np.where(d["field"].values == field)[0]
        tv = TfidfVectorizer(min_df=5, max_features=200_000, stop_words="english", sublinear_tf=True)
        Tf = tv.fit_transform(text.iloc[idx])
        Tf = sparse.csr_matrix(Tf)
        anc = rng.choice(len(idx), min(ANCHOR, len(idx)), replace=False)
        A = Tf[anc]
        ad = d["day"].values[idx][anc]
        want = np.isin(d["aidn"].values[idx], list(targets))
        for y in np.unique(d["yr"].values[idx]):          # reference sample for the percentile scale
            cand = np.where(d["yr"].values[idx] == y)[0]
            want[rng.choice(cand, min(400, len(cand)), replace=False)] = True
        foc = np.where(want)[0]
        for s0 in range(0, len(foc), 256):
            blk = foc[s0:s0 + 256]
            S = (Tf[blk] @ A.T).toarray()
            for r, loc in enumerate(blk):
                day = d["day"].values[idx][loc]
                sim = S[r]
                for mask, out in ((ad < day, bs), (ad > day, fs)):
                    if mask.sum() > M:
                        v = sim[mask]
                        out[idx[loc]] = float(v[np.argpartition(-v, M)[:M]].mean())
        print(f"  {field}: {len(foc)} focal papers", flush=True)
    d["kelly_backward"] = bs
    d["kelly_forward"] = fs
    d["kelly_ratio"] = np.where(np.isfinite(bs) & (bs > 1e-6), fs / bs, np.nan)

    # ---------------------------------------------------------- normalise + score
    cols = ["arts_new_terms", "arts_reuse", "arts_reuse_per_term",
            "kelly_backward", "kelly_forward", "kelly_ratio"]
    for c in cols:
        d[f"r_{c}"] = d.groupby(["yr", "field"])[c].rank(pct=True)
    keep = d[["aidn", "yr", "field"] + cols + [f"r_{c}" for c in cols]]
    keep.to_parquet(HERE / "baselines_text.parquet")

    K = keep.set_index("aidn")
    me = [a for a in earth if a in inc and a in K.index]
    mp = [a for a in popd if a in inc and a in K.index]
    g = pd.concat([K.loc[me].assign(y=1), K.loc[mp].assign(y=0)])
    g["cit"] = corp.loc[g.index, "cit"].values
    g["r_after_density"] = corp.loc[g.index, "r_after_density"].values
    hi = g[g["cit"] >= HI]
    y = hi["y"].values
    out = {"n": int(len(hi)), "n_pos": int(y.sum()), "auc": {}}
    for c in [f"r_{x}" for x in cols] + ["r_after_density", "cit"]:
        v = hi[c]
        ok = v.notna().values
        if ok.sum() < 30 or len(np.unique(y[ok])) < 2:
            continue
        a, lo, up = boot(y[ok], v.values[ok])
        out["auc"][c] = {"auc": a, "ci": [lo, up], "n": int(ok.sum())}
    (HERE / "baselines_text.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))

    # ---------------------------------------------------------- paired differences vs the axis
    # Each reimplemented indicator against later-neighbourhood density on the same resampled papers,
    # which is the DeltaAUC column the manuscript reports for the comparison table.
    rng = np.random.default_rng(0)
    ad = hi["r_after_density"].values
    delta = {}
    for c in [f"r_{x}" for x in cols] + ["cit"]:
        v = hi[c].values
        ok = np.isfinite(v) & np.isfinite(ad)
        if ok.sum() < 30 or len(np.unique(y[ok])) < 2:
            continue
        yy, aa, vv = y[ok], ad[ok], v[ok]
        obs = roc_auc_score(yy, aa) - roc_auc_score(yy, vv)
        draws = []
        for _ in range(B):
            i = rng.integers(0, len(yy), len(yy))
            if yy[i].min() == yy[i].max():
                continue
            draws.append(roc_auc_score(yy[i], aa[i]) - roc_auc_score(yy[i], vv[i]))
        lo, up = np.percentile(draws, [2.5, 97.5])
        delta[c] = {"delta_vs_after_density": round(float(obs), 3),
                    "ci": [round(float(lo), 3), round(float(up), 3)],
                    "p_one_sided": round(float(np.mean(np.asarray(draws) <= 0)), 3),
                    "n": int(ok.sum())}
    (HERE / "baselines_delta.json").write_text(json.dumps(delta, ensure_ascii=False, indent=1))
    print(json.dumps(delta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
