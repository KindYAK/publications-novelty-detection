#!/usr/bin/env python3
"""exp008 — SEISMOGRAPH of the field: regime shifts without citations.

Imports from statistical physics / ecology:
  1. Year-over-year ENERGY DISTANCE between embedding distributions
     (how much did the field's semantic mass move this year?)
  2. Within-year DISPERSION (variance around centroid) — exploration vs consolidation.
     Ecology's "critical slowing down": rising variance can precede a regime shift.
  3. Cluster BIRTH timeline (first year a KMeans topic reaches critical mass)
     and cluster GROWTH spurts.

All citation-free, all descriptive: the deliverable is the field's chronicle.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

EXP8 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP8))

from flow import load_embeddings  # noqa: E402

KC = 40


def energy_distance(X, Y, rng, m=400):
    xi = rng.choice(len(X), min(m, len(X)), replace=False)
    yi = rng.choice(len(Y), min(m, len(Y)), replace=False)
    A, B = X[xi], Y[yi]
    dxy = 1 - A @ B.T
    dxx = 1 - A @ A.T
    dyy = 1 - B @ B.T
    return float(2 * dxy.mean() - dxx.mean() - dyy.mean())


def main():
    pe, pids, years, meta = load_embeddings()
    rng = np.random.default_rng(0)
    yr = sorted(y for y in set(years.tolist()) if (years == y).sum() >= 40)

    print("=== Field seismograph (year-over-year energy distance, x1000) ===")
    rows = []
    for a, b in zip(yr[:-1], yr[1:]):
        ed = energy_distance(pe[years == a], pe[years == b], rng) * 1000
        disp = float(np.linalg.norm(pe[years == b] - pe[years == b].mean(axis=0), axis=1).mean())
        rows.append({"year": b, "shift": ed, "dispersion": disp, "n": int((years == b).sum())})
    sm = pd.DataFrame(rows)
    smax = sm["shift"].max()
    for _, r in sm.iterrows():
        bar = "#" * int(40 * r["shift"] / smax)
        print(f"  {int(r['year'])}  shift={r['shift']:6.2f} disp={r['dispersion']:.3f} n={int(r['n']):4d}  {bar}")

    top = sm.nlargest(4, "shift")
    print("\n  Largest quakes:", ", ".join(f"{int(r.year)} ({r.shift:.1f})" for r in top.itertuples()))

    # ---------------- cluster births and spurts ----------------
    cl = KMeans(n_clusters=KC, random_state=0, n_init=4).fit_predict(pe)
    print("\n=== Cluster births (year a topic first sustains >=8 papers/yr) and spurts ===")
    births = []
    for c in range(KC):
        cy = pd.Series(years[cl == c]).value_counts().sort_index()
        sustained = cy[cy >= 8]
        if len(sustained) == 0:
            continue
        birth = int(sustained.index[0])
        total = int(cy.sum())
        peak = int(cy.idxmax())
        # representative recent high-growth label: 3 most-central titles
        idx = np.where(cl == c)[0]
        cen = pe[idx].mean(axis=0)
        sims = pe[idx] @ cen
        titles = meta.iloc[idx[np.argsort(-sims)[:2]]]["title"].tolist()
        births.append({"cluster": c, "birth": birth, "peak": peak, "n": total,
                       "label": titles[0][:58]})
    bd = pd.DataFrame(births).sort_values("birth")
    for _, r in bd.iterrows():
        print(f"  born {int(r['birth'])}  peak {int(r['peak'])}  n={int(r['n']):4d}  {r['label']}")

    by_year = bd.groupby("birth").size()
    print("\n  Births per year:", dict(by_year))

    sm.to_parquet(EXP8 / "seismograph.parquet")
    bd.to_parquet(EXP8 / "cluster_births.parquet")
    print(f"\nsaved {EXP8/'seismograph.parquet'}, {EXP8/'cluster_births.parquet'}")


if __name__ == "__main__":
    main()
