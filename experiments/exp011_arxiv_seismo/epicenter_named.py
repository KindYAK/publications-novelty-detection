#!/usr/bin/env python3
"""exp011 — concrete, human-checkable epicenter candidates for the clearest waves.

For a chosen (category, wave-month): displacement direction d = c(wave..+1m) - c(prior 3m).
Epicenter score combines THREE things a true origin paper has:
   alignment   cos(e - c_old, d)           (points where the field moved)
   earliness   published before/at wave    (was there first)
   adoption    log citations               (the field actually used it)
Rank = alignment_rank + earliness_bonus, then show titles + citations. Citations are
shown for context only; the rank is alignment+timing (so it can surface under-cited origins).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP11 = Path(__file__).resolve().parent
ROOT = EXP11.parent.parent
EXP5 = EXP11.parent / "exp005_summary_anomaly"

WAVES = [("cs_CL", "2023-05", "LLM / instruction era"),
         ("cs_CV", "2021-02", "CLIP / vision-language"),
         ("cs_CL", "2018-10", "BERT / pretraining"),
         ("cs_LG", "2020-10", "ViT / foundation models")]


def main():
    d = pd.read_parquet(ROOT / "data/processed/v3/dataset_v3.parquet",
                        columns=["arxiv_id", "title"])
    titles = dict(zip(d["arxiv_id"].astype(str), d["title"]))
    emb_dir = EXP5 / "embeddings"
    EW = {}
    for cat in {c for c, _, _ in WAVES}:
        npy = list(emb_dir.glob(f"exp011_{cat}_n*.npy"))
        meta = pd.read_parquet(EXP11 / f"meta_{cat}.parquet")
        E = np.load(npy[0]).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        mo = pd.to_datetime(meta["published"], errors="coerce", utc=True).dt.tz_localize(None).dt.to_period("M")
        ok = mo.notna().values
        EW[cat] = (E[ok], mo[ok].values, meta[ok].reset_index(drop=True))

    for cat, wm, label in WAVES:
        E, mo, meta = EW[cat]
        wave = pd.Period(wm, "M")
        cur = np.isin(mo, [wave, wave + 1])
        prior = np.isin(mo, [wave - 3, wave - 2, wave - 1])
        if cur.sum() < 50 or prior.sum() < 100:
            print(f"\n{cat} {wm}: insufficient data")
            continue
        c_old = E[prior].mean(0)
        dvec = E[cur].mean(0) - c_old
        dvec /= np.linalg.norm(dvec) + 1e-9
        win = np.isin(mo, [wave - i for i in range(7)] + [wave + 1])  # -6m..+1m
        idx = np.where(win)[0]
        al = (E[idx] - c_old) @ dvec / (np.linalg.norm(E[idx] - c_old, axis=1) + 1e-9)
        # earliness bonus: papers before the wave month get +0.05 per month early (capped)
        early = np.array([max(0, (wave - mo[j]).n) for j in idx])
        score = al + 0.015 * np.minimum(early, 6)
        order = idx[np.argsort(-score)][:8]
        print(f"\n{'='*88}\n{cat} {wm} — {label}: epicenter candidates (alignment+earliness)")
        for j in order:
            aid = str(meta.loc[j, "arxiv_id"])
            a = al[list(idx).index(j)]
            print(f"  score-rank  cos={a:.2f}  [{mo[j]}]  {int(meta.loc[j,'citation_count'] or 0):5d}cit  "
                  f"{titles.get(aid, '?')[:60]}")


if __name__ == "__main__":
    main()
