#!/usr/bin/env python3
"""Reviewer control: is after_density a ROLE signal, or just 'my subfield got crowded'?

If the axis merely records how dense a paper's semantic region became, then the density of the
region BEFORE the paper should carry the same signal. We therefore compute, against one and the
same fresh anchor draw and with the identical top-m estimator:

    AD(p) = mean cosine to the m nearest anchors published AFTER  p
    BD(p) = mean cosine to the m nearest anchors published BEFORE p
    DD(p) = AD(p) - BD(p)                (the after-vs-before contrast)

all normalised to within-year percentiles against a random reference sample, and evaluate each on
the main contrast (expert earthquake vs popular derivative among top-decile-cited papers).

Writes paper/control_before_after.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
EXP11 = EXP16.parent / "exp011_arxiv_seismo"
EXP5 = EXP16.parent / "exp005_summary_anomaly"
sys.path.insert(0, str(EXP16))
from explore import load_corpus, load_gold, norm  # noqa: E402

CATS = {"cs.CL": "cs_CL", "cs.CV": "cs_CV", "cs.LG": "cs_LG", "cs.AI": "cs_AI"}
ANCHOR, M = 15000, 20
REF_PER_YEAR = 400          # random reference papers per year per field, for the percentile scale
HI = 0.90
B = 4000


def auc_ci(y, s, rng, b=B):
    a = roc_auc_score(y, s)
    d = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return round(float(a), 3), round(float(lo), 3), round(float(hi), 3)


def main():
    rng = np.random.default_rng(1)

    # who we need scored: the gold papers, the LLM-labelled papers, and a per-year reference sample
    df = load_corpus().drop_duplicates("aidn").set_index("aidn")
    earth, popd, under = load_gold()
    inc = set(df.index)
    targets = {a for a in list(earth) + list(popd) + list(under) if a in inc}
    lab = json.loads((EXP16 / "agent_labels.json").read_text())["papers"]
    targets |= {norm(r["id"]) for r in lab if norm(r["id"]) in inc}

    rows = []
    for field, cat in CATS.items():
        meta = pd.read_parquet(EXP11 / f"meta_{cat}.parquet").reset_index(drop=True)
        E = np.load(sorted((EXP5 / "embeddings").glob(f"exp011_{cat}_n*.npy"))[0]).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        t = pd.to_datetime(meta["published"], errors="coerce", utc=True).dt.tz_localize(None)
        ok = t.notna().values
        E, meta, t = E[ok], meta[ok].reset_index(drop=True), t[ok].reset_index(drop=True)
        day = t.values.astype("datetime64[D]").astype(np.int64)
        yr = t.dt.year.values
        aidn = np.array([norm(a) for a in meta["arxiv_id"].astype(str)])

        anc = rng.choice(len(E), min(ANCHOR, len(E)), replace=False)
        Ea, ta = E[anc], day[anc]

        # focal set for this field: targets present here + a random reference sample per year
        want = np.isin(aidn, list(targets))
        for y in np.unique(yr):
            idx = np.where(yr == y)[0]
            take = rng.choice(idx, min(REF_PER_YEAR, len(idx)), replace=False)
            want[take] = True
        foc = np.where(want)[0]

        for s0 in range(0, len(foc), 512):
            blk = foc[s0:s0 + 512]
            sims = E[blk] @ Ea.T
            for r, i in enumerate(blk):
                s = sims[r]
                before, after = ta < day[i], ta > day[i]
                ad = bd = np.nan
                if after.sum() > M:
                    sa = s[after]
                    ad = float(sa[np.argpartition(-sa, M)[:M]].mean())
                if before.sum() > M:
                    sb = s[before]
                    bd = float(sb[np.argpartition(-sb, M)[:M]].mean())
                rows.append((aidn[i], field, int(yr[i]), ad, bd))
        print(f"{field}: scored {len(foc)} focal papers", flush=True)

    R = pd.DataFrame(rows, columns=["aidn", "field", "yr", "AD", "BD"]).drop_duplicates("aidn")
    R["DD"] = R["AD"] - R["BD"]
    for c in ["AD", "BD", "DD"]:
        R[f"r_{c}"] = R.groupby("yr")[c].rank(pct=True)
    R.to_parquet(HERE / "control_before_after.parquet")

    # evaluate on the main contrast
    R = R.set_index("aidn")
    me = [a for a in earth if a in inc and a in R.index]
    mp = [a for a in popd if a in inc and a in R.index]
    g = pd.concat([R.loc[me].assign(y=1), R.loc[mp].assign(y=0)])
    g["cit"] = df.loc[g.index, "cit"].values
    hi = g[g["cit"] >= HI].dropna(subset=["r_AD", "r_BD", "r_DD"])
    y = hi["y"].values

    out = {"n": int(len(hi)), "n_earth": int(y.sum()), "n_popular": int((1 - y).sum()),
           "anchor_seed": 1, "m": M, "ref_per_year_per_field": REF_PER_YEAR,
           "auc": {},
           # pairwise-complete: reindexing one column onto the other's index reintroduces the NaNs
           # it just dropped, and a single NaN makes the whole correlation NaN, which is not valid JSON
           "corr_AD_BD": round(float(R[["r_AD", "r_BD"]].dropna().corr().iloc[0, 1]), 3),
           "n_corr": int(len(R[["r_AD", "r_BD"]].dropna()))}
    for c, nm in [("r_AD", "after-density (within-year pct)"),
                  ("r_BD", "before-density (within-year pct)"),
                  ("r_DD", "after minus before (within-year pct)")]:
        a, lo, up = auc_ci(y, hi[c].values, np.random.default_rng(0))
        out["auc"][nm] = {"auc": a, "ci": [lo, up]}
    # raw (unnormalised) versions, to show the era effect on this estimator too
    for c, nm in [("AD", "after-density (raw)"), ("BD", "before-density (raw)")]:
        a, lo, up = auc_ci(y, hi[c].values, np.random.default_rng(0))
        out["auc"][nm] = {"auc": a, "ci": [lo, up]}
    out["medians"] = {"earth": {"AD": round(float(hi.loc[hi.y == 1, "AD"].median()), 4),
                                "BD": round(float(hi.loc[hi.y == 1, "BD"].median()), 4)},
                      "popular": {"AD": round(float(hi.loc[hi.y == 0, "AD"].median()), 4),
                                  "BD": round(float(hi.loc[hi.y == 0, "BD"].median()), 4)}}
    (HERE / "control_before_after.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
