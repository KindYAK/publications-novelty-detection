#!/usr/bin/env python3
"""exp011 — embed all 442K arXiv abstracts (cs.CL/LG/CV/AI, 2010-2025). ~$2.

Caches one npy per source_category to keep files manageable and analyses per-field.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP11 = Path(__file__).resolve().parent
EXP5 = EXP11.parent / "exp005_summary_anomaly"
sys.path.insert(0, str(EXP5))
import run_exp  # noqa: E402


def main():
    d = pd.read_parquet(EXP11.parent.parent / "data/processed/v3/dataset_v3.parquet",
                        columns=["arxiv_id", "title", "abstract", "published",
                                 "source_category", "citation_count"])
    print(d["source_category"].value_counts().to_string(), flush=True)
    for cat, g in d.groupby("source_category"):
        g = g.reset_index(drop=True)
        texts = (g["title"].fillna("") + ". " + g["abstract"].fillna("")).str[:1200].tolist()
        tag = f"exp011_{cat.replace('.', '_')}_n{len(g)}"
        print(f"{cat}: {len(g)} papers -> {tag}", flush=True)
        run_exp.embed_texts(texts, tag, batch=500)
        g[["arxiv_id", "published", "citation_count"]].to_parquet(EXP11 / f"meta_{cat.replace('.','_')}.parquet")
    print("done")


if __name__ == "__main__":
    main()
