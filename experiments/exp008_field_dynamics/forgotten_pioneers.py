#!/usr/bin/env python3
"""exp008 — FORGOTTEN PIONEERS: uncredited anticipation, found geometrically.

A forgotten pioneer is a paper that:
  1. occupied its semantic region EARLY (pioneer_pct >= 85 — most of its all-time
     nearest neighbors were published after it),
  2. the field genuinely ARRIVED there (convergence > 0: post-distance < pre-distance),
  3. but the credit went elsewhere: the paper stayed at/below its cohort's median
     citations, while much-better-cited papers sit in its immediate neighborhood,
     published >= 2 years later.

For each pioneer we print WHO GOT THE CREDIT: the closest later papers with >= 10x
its citations. Citation counts are used only to define "forgotten" and "credited" —
the anticipation signal itself is purely geometric.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP7 = Path(__file__).resolve().parent.parent / "exp007_interpretable"
EXP8 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP7))

from temporal_profiles import build_matrix  # noqa: E402


def main():
    sim, pids, years, meta = build_matrix()
    pio = pd.read_parquet(EXP7 / "pioneer_scores.parquet")
    cards = pd.read_parquet(EXP7 / "facet_cards.parquet")[
        ["paper_id", "problem", "mechanism", "contribution_type"]]
    df = pio.merge(cards, on="paper_id", how="left")
    df = df.set_index("paper_id").loc[pids].reset_index()   # align to sim rows
    cit = df["citation_count"].values
    N = len(df)

    # cohort median citations (+-1y)
    med = np.array([np.nanmedian(cit[np.abs(years - years[i]) <= 1]) for i in range(N)])

    cand = (df["pioneer_pct"].values >= 85) & (df["convergence"].values > 0) & \
           (years <= 2020) & (years >= 2006) & (cit <= np.maximum(med, 10))
    print(f"candidates: {cand.sum()}")

    rows = []
    for i in np.where(cand)[0]:
        later = (years >= years[i] + 2) & (cit >= max(10 * max(cit[i], 1), 100))
        if not later.any():
            continue
        sims = sim[i].copy()
        sims[~later] = -1
        top = np.argsort(-sims)[:3]
        top = [j for j in top if sims[j] > 0.55]
        if not top:
            continue
        rows.append({
            "paper_id": df.loc[i, "paper_id"], "title": df.loc[i, "title"],
            "year": int(years[i]), "citations": int(cit[i]),
            "pioneer_pct": float(df.loc[i, "pioneer_pct"]),
            "conv_pct": float(df.loc[i, "conv_pct"]),
            "problem": df.loc[i, "problem"], "mechanism": df.loc[i, "mechanism"],
            "credit": [(df.loc[j, "title"], int(years[j]), int(cit[j]), float(sims[j])) for j in top],
            "best_sim": float(sims[top[0]]),
        })

    out = pd.DataFrame(rows).sort_values(["best_sim", "pioneer_pct"], ascending=False)
    print(f"forgotten pioneers with credit-takers: {len(out)}\n")
    print("=" * 100)
    for _, r in out.head(15).iterrows():
        print(f"\n[{r['year']}] {r['title'][:72]}  ({r['citations']} cit, "
              f"pioneer={r['pioneer_pct']:.0f}pct, conv={r['conv_pct']:.0f}pct)")
        if isinstance(r["problem"], str):
            print(f"   anticipated: {r['problem'][:92]}")
            print(f"   mechanism:   {r['mechanism'][:92]}")
        print("   credit went to:")
        for t, y, c, s in r["credit"]:
            print(f"     sim={s:.2f}  [{y}] {t[:68]} ({c} cit)")

    out.to_parquet(EXP8 / "forgotten_pioneers.parquet")
    print(f"\nsaved {EXP8/'forgotten_pioneers.parquet'}")


if __name__ == "__main__":
    main()
