#!/usr/bin/env python3
"""exp008 — epicenter attribution v2: the displacement-vector method.

A quake (seismograph spike) means the field's center of mass MOVED between
years. The epicenter is the paper that stood, earliest and farthest, in the
direction the field was about to move:

    d        = centroid(quake years) - centroid(3 pre-quake years)
    score(p) = cos(e_p - c_old, d)     for papers in [y0-2 .. y1]

High score = the paper sits out along the displacement direction. Early year +
high score = the field moved toward where it already stood -> epicenter candidate.
(v1's "weird papers' ancestors" failed instructively: breakthroughs have no
ancestors — they ARE the displaced mass. The right frame is direction, not oddity.)
"""
import sys
from pathlib import Path

import numpy as np

EXP8 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP8))

from flow import load_embeddings  # noqa: E402

QUAKES = {"2013-14 (embedding revolution)": (2013, 2014),
          "2023 (LLM era)": (2023, 2023)}


def main():
    pe, pids, years, meta = load_embeddings()
    titles = meta["title"].values
    cits = meta["citation_count"].values

    for qname, (y0, y1) in QUAKES.items():
        old = (years >= y0 - 3) & (years <= y0 - 1)
        new = (years >= y0) & (years <= y1)
        c_old = pe[old].mean(axis=0)
        d = pe[new].mean(axis=0) - c_old
        d = d / (np.linalg.norm(d) + 1e-10)

        window = (years >= y0 - 2) & (years <= y1)
        off = pe[window] - c_old
        score = (off @ d) / (np.linalg.norm(off, axis=1) + 1e-10)
        idx = np.where(window)[0]
        top = idx[np.argsort(-score)[:14]]
        smap = dict(zip(idx, score[np.argsort(idx).argsort()]))  # not needed; recompute below
        sc = dict(zip(idx.tolist(), ((pe[idx] - c_old) @ d / (np.linalg.norm(pe[idx] - c_old, axis=1) + 1e-10)).tolist()))

        print(f"\n{'='*88}\nQUAKE {qname}: displacement |d| over {old.sum()} -> {new.sum()} papers")
        print("  papers most aligned with the field's displacement direction (early years first):")
        for j in sorted(top, key=lambda j: (years[j], -sc[j])):
            tag = "PRE  " if years[j] < y0 else "quake"
            print(f"    {tag} cos={sc[j]:.3f} [{years[j]}] {titles[j][:64]} ({int(cits[j])}cit)")


if __name__ == "__main__":
    main()
