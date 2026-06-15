#!/usr/bin/env python3
"""exp011 — pioneer v2: richer neighbor citation stats to fix precision without losing
landmark recall.

v1 used MEAN neighbor log-citation as region-importance; it penalizes originators of large
regions with many small followers (Latent Diffusion fell 100->60th pct). Fix: also compute
the region's PEAK citedness (max + p90 of neighbor log-cit) = "did this region produce a
hit?" A true originator seeded a region with at least one big follower; a trash-pioneer's
region stayed uniformly small.

Saves per paper: frac_after, nbr_cit_mean, nbr_cit_p90, nbr_cit_max.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP11 = Path(__file__).resolve().parent
EXP5 = EXP11.parent / "exp005_summary_anomaly"
CATS = ["cs_CL", "cs_CV"]
K = 40
ANCHOR = 15000


def main():
    rng = np.random.default_rng(0)
    for cat in CATS:
        meta = pd.read_parquet(EXP11 / f"meta_{cat}.parquet").reset_index(drop=True)
        npy = list((EXP5 / "embeddings").glob(f"exp011_{cat}_n*.npy"))
        E = np.load(npy[0]).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        t = pd.to_datetime(meta["published"], errors="coerce", utc=True).dt.tz_localize(None)
        ok = t.notna().values
        E, meta, t = E[ok], meta[ok].reset_index(drop=True), t[ok].reset_index(drop=True)
        day = t.values.astype("datetime64[D]").astype(np.int64)
        cit = pd.to_numeric(meta["citation_count"], errors="coerce").fillna(0).values
        logcit = np.log1p(cit)
        N = len(E)

        anc = rng.choice(N, min(ANCHOR, N), replace=False)
        Ea, ta, la = E[anc], day[anc], logcit[anc]
        fa = np.full(N, np.nan)
        nm = np.full(N, np.nan)
        n90 = np.full(N, np.nan)
        nmx = np.full(N, np.nan)
        for i in range(0, N, 1000):
            sims = E[i:i + 1000] @ Ea.T
            top = np.argpartition(-sims, K, axis=1)[:, :K]
            for r, ti in enumerate(range(i, min(i + 1000, N))):
                nb = top[r]
                aft = ta[nb] > day[ti]
                fa[ti] = float(aft.mean())
                lc = la[nb]
                nm[ti] = float(lc.mean())
                n90[ti] = float(np.quantile(lc, 0.9))
                nmx[ti] = float(lc.max())
        meta["frac_after"] = fa
        meta["nbr_mean"] = nm
        meta["nbr_p90"] = n90
        meta["nbr_max"] = nmx
        meta["aid"] = meta["arxiv_id"].astype(str)
        meta["yr"] = t.dt.year
        meta.to_parquet(EXP11 / f"pioneer_{cat}_v2.parquet")
        print(f"{cat}: saved {N} rows with neighbor mean/p90/max")


if __name__ == "__main__":
    main()
