#!/usr/bin/env python3
"""Clique-timing features for the ENTIRE 442K corpus (background batch, ~1-2h on 80 cores).
For every paper: fm=first_mover (share of top-K clique published after), wl=wake_lag (median clique year −
own year), + within-year percentile ranks. Writes clique_all.parquet (arxiv_id, fm, wl, r_fm, r_wl)."""
from pathlib import Path

import numpy as np
import pandas as pd

from allcorpus_index import AllCorpusIndex

HERE = Path(__file__).resolve().parent
K = 50
BLOCK = 6144


def main():
    ix = AllCorpusIndex()
    n = len(ix.ids)
    yr = pd.to_numeric(pd.Series(ix.year), errors="coerce").values
    fm = np.full(n, np.nan, dtype=np.float32)
    wl = np.full(n, np.nan, dtype=np.float32)
    for s in range(0, n, BLOCK):
        e = min(s + BLOCK, n)
        S = ix.E[s:e] @ ix.E.T
        top = np.argpartition(-S, K + 2, axis=1)[:, :K + 2]
        del S
        for t in range(e - s):
            r = s + t
            if not np.isfinite(yr[r]):
                continue
            tt = top[t][top[t] != r][:K]
            nyr = yr[tt]
            ok = np.isfinite(nyr)
            if not ok.any():
                continue
            fm[r] = (nyr[ok] > yr[r]).mean()
            wl[r] = np.median(nyr[ok]) - yr[r]
        print(f"{e}/{n}", flush=True)
    D = pd.DataFrame({"arxiv_id": ix.ids, "year": yr, "fm": fm, "wl": wl})
    for c in ["fm", "wl"]:
        D[f"r_{c}"] = D.groupby("year")[c].rank(pct=True)
    D.to_parquet(HERE / "clique_all.parquet")
    print(f"saved clique_all.parquet: {np.isfinite(fm).sum():,}/{n:,} scored")


if __name__ == "__main__":
    main()
