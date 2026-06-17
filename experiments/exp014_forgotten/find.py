#!/usr/bin/env python3
"""exp014 — REAL forgotten pioneers of the earth-quakers.

For each blind expert earth-quaker E (exp012 buckets), find PRIOR papers that are *very
semantically similar* to E (abstract embedding cosine >= threshold) but got *few citations* —
i.e. someone did closely related work BEFORE the famous paper and was not noticed. Then ask the
forward question: at THEIR publication time, do these forgotten pioneers look any different from
the earth-quaker they anticipated? (novelty `prior_nov`, citations.) If they look the same on
pub-day signals, then nothing observable at submission separated the winner from the forgotten one.

Data: exp011 arXiv abstract embeddings (per-cat .npy, row-aligned to meta_{cat}.parquet) +
prior_nov from pioneer_{cat}_v3.parquet + titles from dataset_v3.
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

E = Path(__file__).resolve().parent.parent
EMB_DIR = E / "exp005_summary_anomaly" / "embeddings"
EXP11 = E / "exp011_arxiv_seismo"
EXP12 = E / "exp012_citation_allowed"
CATS = ["cs_CL", "cs_CV", "cs_LG", "cs_AI"]
SIM_T = 0.80          # "very similar"
WIN = 8               # anticipation window (years before E)
FORGOT_PCT = 0.50     # "unnoticed" = within-year citation percentile <= this


def norm(a):
    return re.sub(r"v\d+$", "", str(a).strip())


def main():
    metas, blocks, total = [], [], 0
    for cat in CATS:
        npy = sorted(glob.glob(str(EMB_DIR / f"exp011_{cat}_n*.npy")))[0]
        Eb = np.load(npy).astype(np.float32)
        m = pd.read_parquet(EXP11 / f"meta_{cat}.parquet")
        assert len(m) == len(Eb), f"{cat} mismatch {len(m)} vs {len(Eb)}"
        m["cat"] = cat
        metas.append(m)
        blocks.append(Eb)
        total += len(Eb)
    EMB = np.empty((total, blocks[0].shape[1]), dtype=np.float32)
    off = 0
    for b in blocks:
        EMB[off:off + len(b)] = b
        off += len(b)
        del b
    EMB /= (np.linalg.norm(EMB, axis=1, keepdims=True) + 1e-9)
    meta = pd.concat(metas, ignore_index=True)
    meta["year"] = pd.to_datetime(meta["published"], errors="coerce").dt.year
    meta["citation_count"] = pd.to_numeric(meta["citation_count"], errors="coerce").fillna(0)
    meta["cit_pct"] = meta.groupby("year")["citation_count"].rank(pct=True)
    meta["aidn"] = meta["arxiv_id"].map(norm)
    years = meta["year"].values.astype(float)
    cit = meta["citation_count"].values
    citpct = meta["cit_pct"].values
    aidns = meta["aidn"].values

    # prior_nov + titles
    pnov = {}
    for cat in CATS:
        v = pd.read_parquet(EXP11 / f"pioneer_{cat}_v3.parquet")[["arxiv_id", "prior_nov"]]
        pnov.update(dict(zip(v["arxiv_id"].map(norm), v["prior_nov"])))
    dv = pd.read_parquet(E.parent / "data/processed/v3/dataset_v3.parquet")[["arxiv_id", "title"]]
    title = dict(zip(dv["arxiv_id"].map(norm), dv["title"]))

    aidn_row = {}
    for i, a in enumerate(aidns):
        aidn_row[a] = i  # last wins (dupes negligible)

    buckets = json.loads((EXP12 / "expert_buckets.json").read_text())
    eq = []
    for c, papers in buckets.items():
        if c.startswith("_"):
            continue
        for aid, *_ in papers:
            a = norm(aid)
            if aid != "?" and a in aidn_row:
                eq.append(a)
    eq = sorted(set(eq))
    print(f"corpus {total}; expert earth-quakers matched {len(eq)}\n")

    SIM_GRID = [0.62, 0.66, 0.70, 0.75, 0.80]
    EX_T = 0.66
    sweep = {t: {"sim": [], "forgot": []} for t in SIM_GRID}
    rows = []
    for a in eq:
        row = aidn_row[a]
        yE = years[row]
        if np.isnan(yE):
            continue
        sims = EMB @ EMB[row]
        pri = np.where((years < yE) & (years >= yE - WIN))[0]
        psim, pcp = sims[pri], citpct[pri]
        for t in SIM_GRID:
            sm = psim >= t
            sweep[t]["sim"].append(int(sm.sum()))
            sweep[t]["forgot"].append(int((sm & (pcp <= FORGOT_PCT)).sum()))
        for j in pri[(psim >= EX_T) & (pcp <= FORGOT_PCT)]:
            rows.append({"eq": a, "eq_title": str(title.get(a, ""))[:46], "eq_cit": int(cit[row]),
                         "ant": aidns[j], "ant_title": str(title.get(aidns[j], ""))[:46],
                         "sim": float(sims[j]), "ant_year": int(years[j]), "ant_cit": int(cit[j]),
                         "ant_citpct": float(citpct[j]), "ant_prior_nov": pnov.get(aidns[j], np.nan)})

    print(f"=== PART A: similar PRIOR papers per earth-quaker (published 1-{WIN}y before; "
          f"forgotten = within-year cit pct <= {FORGOT_PCT:.0%}) ===")
    print(f"  {'sim>=':>6s}  {'%eq w/ similar-prior':>20s}  {'%eq w/ forgotten-prior':>22s}  {'median forgotten/eq':>19s}")
    for t in SIM_GRID:
        s, f = np.array(sweep[t]["sim"]), np.array(sweep[t]["forgot"])
        print(f"  {t:>6.2f}  {(s > 0).mean():>19.0%}  {(f > 0).mean():>21.0%}  {np.median(f):>19.0f}")

    fr = pd.DataFrame(rows)
    if len(fr):
        fr = fr.drop_duplicates(["eq", "ant"]).sort_values("sim", ascending=False)
    nuniq = fr["ant"].nunique() if len(fr) else 0
    fpct = (np.array(sweep[EX_T]["forgot"]) > 0).mean()
    print(f"\n  At sim>={EX_T}: {nuniq} unique forgotten-pioneer papers; "
          f"{fpct:.0%} of earth-quakers have >=1.\n")

    if len(fr):
        print(f"  Most striking forgotten pioneers (highest similarity to a famous earth-quaker, low cit):")
        for _, r in fr.head(16).iterrows():
            print(f"   sim {r['sim']:.2f} | {r['ant_year']} {r['ant_cit']:>5}cit (p{r['ant_citpct']*100:.0f}) "
                  f"{r['ant_title']}\n        ↳ anticipated: {r['eq_title']} ({r['eq_cit']}cit)")

    print("\n=== PART B: could a pub-day signal tell the forgotten pioneer from the earth-quaker? ===")
    eqnov = np.array([pnov.get(a, np.nan) for a in eq], float)
    fpnov = fr["ant_prior_nov"].values.astype(float) if len(fr) else np.array([])
    corpus_nov = np.array(list(pnov.values()), float)

    def med(x):
        x = x[~np.isnan(x)]
        return (np.median(x) if len(x) else float("nan"),
                np.mean(x) if len(x) else float("nan"), len(x))
    for lbl, x in [("earth-quakers", eqnov), ("forgotten pioneers", fpnov), ("corpus (all)", corpus_nov)]:
        m, mn, n = med(x)
        print(f"  prior_nov (pub-day novelty vs prior)  {lbl:20s} median={m:.3f} mean={mn:.3f} n={n}")
    if len(fr):
        print(f"\n  citations: earth-quakers ~99th pct  vs  forgotten pioneers median "
              f"{np.nanmedian(fr['ant_citpct']) * 100:.0f}th pct  (n={len(fr)})")
        fr.to_parquet(Path(__file__).parent / "forgotten.parquet")
        print(f"saved {Path(__file__).parent/'forgotten.parquet'}")


if __name__ == "__main__":
    main()
