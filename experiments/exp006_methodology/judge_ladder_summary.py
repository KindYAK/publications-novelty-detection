#!/usr/bin/env python3
"""exp006 — final judge-ladder summary: every judge arm + tournament + fusions.

Within-year Spearman on mature years (2019-2022). For fair model comparison, also
reports each pair of arms on their COMMON papers.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXP6 = Path(__file__).resolve().parent


def wy(df, col, years=range(2019, 2023), min_n=50):
    rows = []
    for y in years:
        sub = df[df["year"] == y].dropna(subset=[col, "citation_count"])
        if len(sub) < min_n:
            continue
        r, _ = spearmanr(sub[col], np.log1p(sub["citation_count"]))
        rows.append((r, len(sub)))
    if not rows:
        return np.nan, 0
    rs, ns = zip(*rows)
    return float(np.average(rs, weights=ns)), int(sum(ns))


def load_judge(tag):
    d = EXP6 / f"rag_judgments_{tag}"
    if not d.exists():
        return None
    rows = [{"paper_id": json.loads(f.read_text())["paper_id"],
             f"j_{tag}": json.loads(f.read_text())["novelty"]} for f in d.glob("*.json")]
    return pd.DataFrame(rows) if rows else None


def main():
    df = pd.read_parquet(EXP6 / "scores.parquet")
    # nano = original run (no tag dir)
    rows = [{"paper_id": json.loads(f.read_text())["paper_id"],
             "j_nano": json.loads(f.read_text())["novelty"]}
            for f in (EXP6 / "rag_judgments").glob("*.json")]
    df = df.merge(pd.DataFrame(rows), on="paper_id", how="left")
    arms = ["j_nano"]
    for tag in ["mini", "full54", "qwen35_08b", "qwen35_9b", "gemma4_e4b"]:
        j = load_judge(tag)
        if j is not None:
            df = df.merge(j, on="paper_id", how="left")
            arms.append(f"j_{tag}")
    # tournament BT scores
    for tag in ["mini"]:
        f = EXP6 / f"bt_{tag}.parquet"
        if f.exists():
            bt = pd.read_parquet(f).rename(columns={"bt": f"bt_{tag}"})
            df = df.merge(bt[["paper_id", f"bt_{tag}"]], on="paper_id", how="left")
            arms.append(f"bt_{tag}")

    print("=== Judge ladder (within-year r, mature 2019-2022; n = papers scored) ===")
    print(f"  {'geometry ref_pipeline':24s} r={wy(df, 'ref_pipeline')[0]:+.3f} (n={wy(df, 'ref_pipeline')[1]})")
    for a in arms:
        r, n = wy(df, a)
        print(f"  {a:24s} r={r:+.3f} (n={n})")

    # pairwise on common papers
    print("\n=== Head-to-head on common papers ===")
    for a in arms:
        for b in arms:
            if a >= b:
                continue
            common = df.dropna(subset=[a, b])
            if len(common) < 200:
                continue
            ra, _ = wy(common, a)
            rb, _ = wy(common, b)
            agree, _ = spearmanr(common[a], common[b])
            print(f"  {a} vs {b}: n={len(common)}  {ra:+.3f} vs {rb:+.3f}  (agreement {agree:+.2f})")

    # fusions
    print("\n=== Fusions (within-year rank-normalized mean) ===")
    fuse_candidates = ["ref_pipeline", "ideas6_mean"] + arms
    for c in fuse_candidates:
        df[f"z_{c}"] = df.groupby("year")[c].transform(lambda s: s.rank(pct=True) - 0.5)
    combos = [
        ["ref_pipeline", "j_mini"],
        ["ref_pipeline", "j_qwen35_9b"],
        ["j_mini", "j_qwen35_9b"],
        ["ref_pipeline", "j_mini", "j_qwen35_9b"],
        ["ref_pipeline", "j_mini", "j_qwen35_9b", "bt_mini"],
        ["ref_pipeline", "ideas6_mean", "j_mini", "j_qwen35_9b"],
    ]
    for combo in combos:
        cols = [f"z_{c}" for c in combo if f"z_{c}" in df.columns]
        if len(cols) < len(combo):
            continue
        df["_f"] = df[cols].mean(axis=1)
        r, n = wy(df, "_f")
        print(f"  {'+'.join(combo):50s} r={r:+.3f} (n={n})")


if __name__ == "__main__":
    main()
