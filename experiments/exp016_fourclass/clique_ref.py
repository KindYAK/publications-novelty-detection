#!/usr/bin/env python3
"""Within-year-NORMALIZED clique-timing features (kills the era confound caught in v2).

Computes top-K global-clique features for (a) all eval targets (gold + agent-labeled) and (b) a RANDOM
per-year reference sample of the corpus; converts targets' raw values to within-year percentiles against
the reference ECDF. Features per paper:
    fm  = first_mover: share of top-K clique published strictly AFTER the paper
    wl  = wake_lag: median(clique year) − own year
    ew  = excess_wake: own r_after_density − mean(clique r_after_density)
Saves clique_norm.parquet (targets, raw + r_* percentiles) and clique_refdist.parquet (reference)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from explore import load_gold, norm
from allcorpus_index import AllCorpusIndex

HERE = Path(__file__).resolve().parent
K = 50
REF_PER_YEAR = 400
BLOCK = 4096


def main():
    ix = AllCorpusIndex()
    row = {norm(a): j for j, a in enumerate(ix.ids)}
    yr = pd.to_numeric(pd.Series(ix.year), errors="coerce").values

    earth, popd, under = load_gold()
    lab = json.loads((HERE / "agent_labels.json").read_text())["papers"]
    targets = sorted(({norm(a) for a in list(earth) + list(popd) + list(under)} |
                      {r["id"] for r in lab}) & set(row))
    tgt_rows = [row[a] for a in targets]

    rng = np.random.default_rng(0)
    ref_rows = []
    for y in range(2016, 2027):
        c = np.where(yr == y)[0]
        if len(c):
            ref_rows += rng.choice(c, min(REF_PER_YEAR, len(c)), replace=False).tolist()
    all_rows = sorted(set(tgt_rows) | set(ref_rows))
    print(f"targets={len(tgt_rows)}  reference={len(ref_rows)}  unique={len(all_rows)}")

    fm = np.full(len(all_rows), np.nan)
    wl = np.full(len(all_rows), np.nan)
    ew = np.full(len(all_rows), np.nan)
    ar = np.asarray(all_rows)
    for s in range(0, len(ar), BLOCK):
        idx = ar[s:s + BLOCK]
        S = ix.E[idx] @ ix.E.T
        top = np.argpartition(-S, K + 2, axis=1)[:, :K + 2]
        for t, r in enumerate(idx):
            tt = top[t][top[t] != r][:K]
            if not np.isfinite(yr[r]):
                continue
            nyr = yr[tt]
            fm[s + t] = np.nanmean(nyr > yr[r])
            wl[s + t] = np.nanmedian(nyr) - yr[r]
            if np.isfinite(ix.orig[r]):
                ew[s + t] = ix.orig[r] - np.nanmean(ix.orig[tt])
        print(f"  {min(s + BLOCK, len(ar))}/{len(ar)}", flush=True)
        del S

    D = pd.DataFrame({"row": ar, "year": yr[ar], "fm": fm, "wl": wl, "ew": ew})
    ref = D[D["row"].isin(set(ref_rows))].dropna(subset=["fm"])
    ref.to_parquet(HERE / "clique_refdist.parquet")

    # within-year percentile of targets against reference ECDF (midrank)
    def pct(v, refv):
        if not len(refv) or not np.isfinite(v):
            return np.nan
        return ((refv < v).mean() + 0.5 * (refv == v).mean())

    rid = {r: i for i, r in enumerate(ar)}
    out = []
    for a in targets:
        r = row[a]
        i = rid[r]
        y = yr[r]
        rv = ref[ref["year"] == y]
        out.append({"id": a, "year": y, "fm": fm[i], "wl": wl[i], "ew": ew[i],
                    "r_fm": pct(fm[i], rv["fm"].values), "r_wl": pct(wl[i], rv["wl"].values)})
    O = pd.DataFrame(out).set_index("id")
    O.to_parquet(HERE / "clique_norm.parquet")
    print(f"saved clique_norm.parquet ({len(O)} targets) + clique_refdist.parquet ({len(ref)} ref)")
    print(O[["fm", "r_fm", "wl", "r_wl", "ew"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
