#!/usr/bin/env python3
"""exp008 — EPICENTER ATTRIBUTION: which papers caused the earthquakes?

The seismograph found quakes (2013-14, 2023). A quake = a mass of papers occupying NEW
semantic territory. Attribution logic, fully geometric:

  1. QUAKE PAPERS: papers in the quake window whose distance to ALL PRIOR work is in the
     top quartile of their year (they carry the displaced mass — the "new territory").
  2. ANCESTRY: for each quake paper, its top-3 most similar PREDECESSORS (any year before).
  3. EPICENTER SCORE of predecessor P = number of quake papers whose ancestry contains P
     ("aftershock count"), i.e., how much of the new mass traces back to P.

A true epicenter is an EARLY paper that a large share of the quake's new territory
descends from. Multi-epicenter quakes are revealed by clustering quake papers first.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

EXP7 = Path(__file__).resolve().parent.parent / "exp007_interpretable"
EXP8 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP7))

from temporal_profiles import build_matrix, knn_dist_to_set  # noqa: E402

QUAKES = {"2013-14 (embedding revolution)": (2013, 2014),
          "2023 (LLM era)": (2023, 2023)}
TOPQ = 0.75      # quake papers = top quartile of new-territory score in their year
ANC = 3          # ancestry depth per quake paper


def main():
    sim, pids, years, meta = build_matrix()
    N = len(pids)
    titles = meta["title"].values
    cits = meta["citation_count"].values

    # new-territory score per paper (distance to all prior work)
    pre = np.full(N, np.nan)
    for i in range(N):
        m = years < years[i]
        if m.sum() >= 100:
            pre[i] = knn_dist_to_set(sim[i], m)

    for qname, (y0, y1) in QUAKES.items():
        qmask = (years >= y0) & (years <= y1)
        # top-quartile new-territory within each quake year
        qidx = []
        for y in range(y0, y1 + 1):
            ym = (years == y) & np.isfinite(pre)
            if ym.sum() < 20:
                continue
            thr = np.nanquantile(pre[ym], TOPQ)
            qidx.extend(np.where(ym & (pre >= thr))[0])
        qidx = np.array(qidx)
        print(f"\n{'='*86}\nQUAKE {qname}: {len(qidx)} new-territory papers")

        # sub-epicenters: cluster the quake mass
        from collections import Counter
        k = 4 if len(qidx) >= 60 else 2
        # cluster on similarity rows restricted to quake papers (cheap proxy for embeddings)
        sub = KMeans(n_clusters=k, random_state=0, n_init=4).fit_predict(sim[np.ix_(qidx, qidx)])

        for c in range(k):
            members = qidx[sub == c]
            if len(members) < 8:
                continue
            cen = members[np.argmax([sim[np.ix_([m], members)].mean() for m in members])]
            print(f"\n  --- sub-quake {c} (n={len(members)}): around \"{titles[cen][:55]}\" ---")

            # EPICENTER = earliest + most central occupant of the new territory:
            # rank papers from [y0-3 .. y1] by mean similarity to the sub-quake mass,
            # then within the top candidates show them oldest-first.
            window = (years >= y0 - 3) & (years <= y1)
            cent = sim[:, members].mean(axis=1)
            cand = np.where(window)[0]
            cand = cand[np.argsort(-cent[cand])[:8]]
            for j in sorted(cand, key=lambda j: (years[j], -cent[j])):
                tag = "QUAKE" if j in set(members.tolist()) else ("early" if years[j] < y0 else "     ")
                print(f"    {tag:5s} cen={cent[j]:.3f} [{years[j]}] {titles[j][:62]} "
                      f"({int(cits[j])}cit)")


if __name__ == "__main__":
    main()
