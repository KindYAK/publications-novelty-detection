#!/usr/bin/env python3
"""Prepare a stratified, method-BLIND candidate set for multi-agent adjudication of the ORIGINATOR axis.

Agents will judge each paper «originator (new paradigm) vs derivative (tool/benchmark/incremental)» from
title+abstract only — independent of our geometry and of citations. Stratify across the geometric-originator
× impact quadrants (so labels aren't confounded with one stratum) + a slice of existing gold for cross-check.
Output candidates.json (no geometry/label leaked into it)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from explore import load_corpus, load_gold

DATA = Path(__file__).resolve().parent.parent.parent / "data/processed/v3/dataset_v3.parquet"
HERE = Path(__file__).resolve().parent
PER = 55
HI, THR = 0.90, 0.77


def main():
    df = load_corpus().drop_duplicates("aidn")
    earth, popd, under = load_gold()
    gold = set(earth) | set(popd) | set(under)
    ab = pd.read_parquet(DATA, columns=["arxiv_id", "abstract"])
    amap = dict(zip(ab["arxiv_id"].astype(str), ab["abstract"]))
    tt = pd.read_parquet(DATA, columns=["arxiv_id", "title"])
    tmap = dict(zip(tt["arxiv_id"].astype(str), tt["title"]))
    df["o"] = df["r_after_density"]; df["i"] = df["cit"]
    df = df.dropna(subset=["o", "i"])
    rng = np.random.RandomState(7)

    strata = {
        "hi_orig_hi_imp": df[(df.o >= THR) & (df.i >= HI) & (~df.aidn.isin(gold))],
        "hi_orig_lo_imp": df[(df.o >= THR) & (df.i <= 0.50) & (~df.aidn.isin(gold))],
        "lo_orig_hi_imp": df[(df.o < THR) & (df.i >= HI) & (~df.aidn.isin(gold))],
        "lo_orig_lo_imp": df[(df.o < THR) & (df.i <= 0.50) & (~df.aidn.isin(gold))],
        "existing_gold":  df[df.aidn.isin(gold)],
    }
    rows = []
    for name, sub in strata.items():
        take = sub.sample(min(PER, len(sub)), random_state=rng)
        for _, r in take.iterrows():
            abs = str(amap.get(r["aidn"], ""))[:700]
            ttl = str(tmap.get(r["aidn"], ""))
            if len(abs) < 60 or len(ttl) < 8:
                continue
            rows.append({"id": r["aidn"], "title": ttl, "abstract": abs, "year": int(r["yr"]),
                         "_stratum": name})   # _stratum kept only for our post-hoc analysis, NOT shown to agents
    rng.shuffle(rows)
    (HERE / "candidates.json").write_text(json.dumps(rows, ensure_ascii=False))
    print(f"wrote candidates.json: {len(rows)} papers")
    for name in strata:
        print(f"  {name:16s}: {sum(r['_stratum']==name for r in rows)}")


if __name__ == "__main__":
    main()
