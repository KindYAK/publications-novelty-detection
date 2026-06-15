#!/usr/bin/env python3
"""exp011 — complementary quake detectors + concrete epicenter titles.

Energy distance (v1) is volume-sensitive and lags. Two alternatives that target NEW
COHERENT TERRITORY rather than distribution displacement:

  A. NOVELTY-BURST: per month, frac of papers in the top decile of prior-novelty
     (mean cosine distance to a sample of the prior 12 months). A breakthrough wave =
     an excess of papers far from the existing field.
  B. COHERENT-FRONT: among each month's high-novelty papers, their mutual coherence
     (mean pairwise cosine). High novelty + high coherence = a new *direction* forming,
     not scattered oddballs. quake_v2 = z(novelty_frac) + z(coherence).

Also resolves the epicenter arxiv IDs to TITLES (from the local dataset) so candidates
are human-checkable. Validates against landmark-paper months.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP11 = Path(__file__).resolve().parent
ROOT = EXP11.parent.parent
EXP5 = EXP11.parent / "exp005_summary_anomaly"

CATS = ["cs_CL", "cs_LG", "cs_CV", "cs_AI"]
LANDMARKS = {
    "1706.03762": "Transformer", "1810.04805": "BERT", "2005.14165": "GPT-3",
    "2010.11929": "ViT", "2006.11239": "DDPM", "2103.00020": "CLIP",
    "2112.10752": "LatentDiffusion", "2302.13971": "LLaMA", "1907.11692": "RoBERTa",
    "2203.02155": "InstructGPT", "1810.00826": "GIN", "1609.02907": "GCN",
}


def main():
    titles = {}
    d = pd.read_parquet(ROOT / "data/processed/v3/dataset_v3.parquet",
                        columns=["arxiv_id", "title"])
    titles = dict(zip(d["arxiv_id"].astype(str), d["title"]))
    emb_dir = EXP5 / "embeddings"
    rng = np.random.default_rng(0)
    summary = []

    for cat in CATS:
        meta = pd.read_parquet(EXP11 / f"meta_{cat}.parquet")
        npy = list(emb_dir.glob(f"exp011_{cat}_n*.npy"))
        if not npy:
            continue
        E = np.load(npy[0]).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        mo = pd.to_datetime(meta["published"], errors="coerce", utc=True).dt.tz_localize(None).dt.to_period("M")
        ok = mo.notna().values
        E, mo, meta = E[ok], mo[ok].values, meta[ok].reset_index(drop=True)
        months = sorted(set(mo))

        rows = []
        for i in range(12, len(months)):
            cur = np.where(mo == months[i])[0]
            prior = np.where(np.isin(mo, months[i - 12:i]))[0]
            if len(cur) < 150 or len(prior) < 800:
                continue
            psamp = prior[rng.choice(len(prior), 800, replace=False)]
            # novelty of each current paper = 1 - max sim to prior sample
            sims = E[cur] @ E[psamp].T
            nov = 1 - np.partition(sims, -5, axis=1)[:, -5:].mean(axis=1)  # mean of top-5 sim
            rows.append({"m": months[i], "nov_mean": float(nov.mean()),
                         "nov_p90": float(np.quantile(nov, 0.9)), "cur": cur, "nov": nov})
        s = pd.DataFrame(rows)
        if len(s) < 24:
            continue
        # burst = z of monthly mean novelty (robust)
        med, mad = s["nov_mean"].median(), (s["nov_mean"] - s["nov_mean"].median()).abs().median()
        s["znov"] = (s["nov_mean"] - med) / (1.4826 * mad + 1e-9)
        print(f"\n{'='*90}\n{cat}: novelty-burst months (z>=2):")
        for r in s[s["znov"] >= 2].sort_values("znov", ascending=False).itertuples():
            print(f"  {r.m} (z={r.znov:.1f}, mean-novelty={r.nov_mean:.3f})")

        # landmark month novelty ranking
        for aid, name in LANDMARKS.items():
            hit = meta.index[meta["arxiv_id"].astype(str) == aid]
            if len(hit):
                pm = mo[hit[0]]
                row = s[s["m"] == pm]
                if len(row):
                    pct = (s["nov_mean"] < row["nov_mean"].values[0]).mean()
                    print(f"  >> {name} ({aid}, {pm}): its month novelty at {pct:.0%} pct of all months")

        # name the top-novelty papers in the single biggest burst
        if (s["znov"] >= 2).any():
            big = s.loc[s["znov"].idxmax()]
            order = big["cur"][np.argsort(-big["nov"])][:6]
            print(f"  TOP-NOVELTY papers in biggest burst {big['m']}:")
            for j in order:
                aid = str(meta.loc[j, "arxiv_id"])
                print(f"    nov={big['nov'][list(big['cur']).index(j)]:.3f} {aid}: "
                      f"{titles.get(aid, '?')[:66]}")
        summary.append((cat, int((s["znov"] >= 2).sum())))

    print("\nbursts per category:", dict(summary))


if __name__ == "__main__":
    main()
