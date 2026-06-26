#!/usr/bin/env python3
"""Yearly seismograph per arXiv field (interpretable, unlike the noisy monthly one): year-over-year
ENERGY DISTANCE between abstract-embedding clouds + within-year dispersion. Saves seismo_yearly.parquet."""
import re
from pathlib import Path
import numpy as np
import pandas as pd

EMB = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly/embeddings"
META = Path(__file__).resolve().parent.parent / "exp011_arxiv_seismo"
HERE = Path(__file__).resolve().parent
FILES = {"cs.CL": "cs_CL", "cs.CV": "cs_CV", "cs.LG": "cs_LG", "cs.AI": "cs_AI"}


def energy_distance(X, Y, rng, m=500):
    xi = rng.choice(len(X), min(m, len(X)), replace=False)
    yi = rng.choice(len(Y), min(m, len(Y)), replace=False)
    A, B = X[xi], Y[yi]
    return float(2 * (1 - A @ B.T).mean() - (1 - A @ A.T).mean() - (1 - B @ B.T).mean())


def main():
    rng = np.random.default_rng(0)
    rows = []
    for topic, cat in FILES.items():
        E = np.load(sorted(EMB.glob(f"exp011_{cat}_n*.npy"))[0]).astype(np.float32)
        E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
        yr = pd.to_datetime(pd.read_parquet(META / f"meta_{cat}.parquet")["published"],
                            errors="coerce", utc=True).dt.year.values
        years = sorted(y for y in set(yr[~np.isnan(yr)].tolist()) if (yr == y).sum() >= 50 and 2010 <= y <= 2025)
        for a, b in zip(years[:-1], years[1:]):
            if b - a != 1:
                continue
            Xa, Xb = E[yr == a], E[yr == b]
            ed = energy_distance(Xa, Xb, rng) * 1000
            disp = float(np.linalg.norm(Xb - Xb.mean(0), axis=1).mean())
            rows.append({"topic": topic, "year": int(b), "shift": ed, "dispersion": disp, "n": int((yr == b).sum())})
        del E
        d = pd.DataFrame([r for r in rows if r["topic"] == topic])
        top = d.nlargest(3, "shift")[["year", "shift"]].values
        print(f"  {topic}: top-shift years {[(int(y), round(s,1)) for y,s in top]}")
    pd.DataFrame(rows).to_parquet(HERE / "seismo_yearly.parquet")
    print("saved seismo_yearly.parquet")


if __name__ == "__main__":
    main()
