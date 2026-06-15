#!/usr/bin/env python3
"""exp011 — PIONEER score at arXiv scale: find the originators of populous regions.

The displacement-vector epicenter failed at category scale (direction too diffuse). The
pioneer score is local and robust: for each paper, of its k nearest semantic neighbors
across ALL years, what fraction were published AFTER it? An originator seeded a region
that filled up later.

Scale trick: exact all-pairs is 72K^2; instead score each paper vs a fixed random
ANCHOR sample (15k) — frac_after among its top-k anchors is an unbiased estimate of the
true frac_after. Restrict ranking to papers with >=20 citations (real seeds), and weight
by neighbor citation mass so we surface regions that became IMPORTANT, not just populous.

Validation: percentile of landmark papers; top-originator list with titles.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP11 = Path(__file__).resolve().parent
ROOT = EXP11.parent.parent
EXP5 = EXP11.parent / "exp005_summary_anomaly"

CATS = ["cs_CL", "cs_CV"]
K = 40
ANCHOR = 15000
LANDMARKS = {
    "1706.03762": "Transformer", "1810.04805": "BERT", "2005.14165": "GPT-3",
    "2010.11929": "ViT", "2103.00020": "CLIP", "2112.10752": "LatentDiffusion",
    "1907.11692": "RoBERTa", "2203.02155": "InstructGPT", "1409.0473": "Bahdanau-attn",
}


def main():
    d = pd.read_parquet(ROOT / "data/processed/v3/dataset_v3.parquet",
                        columns=["arxiv_id", "title"])
    titles = dict(zip(d["arxiv_id"].astype(str), d["title"]))
    rng = np.random.default_rng(0)

    for cat in CATS:
        meta = pd.read_parquet(EXP11 / f"meta_{cat}.parquet").reset_index(drop=True)
        npy = list((EXP5 / "embeddings").glob(f"exp011_{cat}_n*.npy"))
        E = np.load(npy[0]).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        t = pd.to_datetime(meta["published"], errors="coerce", utc=True).dt.tz_localize(None)
        ok = t.notna().values
        E, meta, t = E[ok], meta[ok].reset_index(drop=True), t[ok].reset_index(drop=True)
        order_time = t.values.astype("datetime64[D]").astype(np.int64)
        cit = pd.to_numeric(meta["citation_count"], errors="coerce").fillna(0).values
        N = len(E)

        anc = rng.choice(N, min(ANCHOR, N), replace=False)
        Ea, ta, ca = E[anc], order_time[anc], cit[anc]
        frac_after = np.full(N, np.nan)
        nbr_cit = np.full(N, np.nan)
        for i in range(0, N, 1000):
            sims = E[i:i + 1000] @ Ea.T            # (chunk, ANCHOR)
            top = np.argpartition(-sims, K, axis=1)[:, :K]
            for r, ti in enumerate(range(i, min(i + 1000, N))):
                nb = top[r]
                frac_after[ti] = float((ta[nb] > order_time[ti]).mean())
                nbr_cit[ti] = float(np.log1p(ca[nb]).mean())
        meta["frac_after"] = frac_after
        meta["nbr_cit"] = nbr_cit
        meta["aid"] = meta["arxiv_id"].astype(str)

        # originator score: early to a region (frac_after) that became cited (nbr_cit),
        # and itself adopted (own citations). within-year percentile of frac_after.
        meta["yr"] = t.dt.year
        meta["pio_pct"] = meta.groupby("yr")["frac_after"].rank(pct=True)
        print(f"\n{'='*86}\n{cat}: {N} papers")
        for aid, name in LANDMARKS.items():
            row = meta[meta["aid"] == aid]
            if len(row):
                r = row.iloc[0]
                print(f"  {name:16s} {aid}: frac_after={r['frac_after']:.2f} "
                      f"pioneer_pct={r['pio_pct']:.0%} ({int(r['citation_count'] or 0)}cit, {r['yr']})")

        # top originators 2017-2021: high pioneer pct, >=50 cit, neighborhood became cited
        cand = meta[(meta["yr"].between(2017, 2021)) & (meta["citation_count"] >= 50)].copy()
        cand["orig"] = cand["pio_pct"] * cand["nbr_cit"]
        print(f"  TOP ORIGINATORS (2017-2021, >=50cit, by pioneer_pct x neighbor-citedness):")
        for _, r in cand.nlargest(12, "orig").iterrows():
            print(f"    fa={r['frac_after']:.2f} pio={r['pio_pct']:.0%} {int(r['citation_count']):6d}cit "
                  f"[{str(r['published'])[:7]}] {titles.get(r['aid'], '?')[:54]}")
        meta.to_parquet(EXP11 / f"pioneer_{cat}.parquet")


if __name__ == "__main__":
    main()
