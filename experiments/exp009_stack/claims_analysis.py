#!/usr/bin/env python3
"""exp009 — claimed vs measured novelty: humble pioneers and overclaimers."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXP9 = Path(__file__).resolve().parent
CACHE = EXP9 / "claims"
sys.path.insert(0, str(EXP9))

from stack import build_table, loyo_eval  # noqa: E402


def within_year(df, col, lo=2010, hi=2021, min_n=60):
    val = df[(df["year"] >= lo) & (df["year"] <= hi)].dropna(subset=[col, "citation_count"])
    wy = []
    for y in sorted(val["year"].unique()):
        sub = val[val["year"] == y]
        if len(sub) < min_n:
            continue
        r, _ = spearmanr(sub[col], np.log1p(sub["citation_count"]))
        wy.append((r, len(sub)))
    rs, ns = zip(*wy)
    return float(np.average(rs, weights=ns)), int(sum(ns))


def main():
    rows = [json.loads(f.read_text()) for f in CACHE.glob("*.json")]
    cl = pd.DataFrame(rows)
    df = build_table().merge(cl, on="paper_id", how="left")
    has = df["claim_strength"].notna()
    print(f"claim cards: {has.sum()}")

    # percentiles within year
    for src, dst in [("pre_novelty", "measured_pct"), ("claim_strength", "claim_pct")]:
        df[dst] = df.groupby("year")[src].transform(
            lambda s: s.rank(pct=True) * 100 if s.notna().sum() > 10 else np.nan)

    print("\n=== Does claiming track measuring? ===")
    sub = df.dropna(subset=["claim_strength", "pre_novelty"])
    rho, _ = spearmanr(sub["claim_strength"], sub["pre_novelty"])
    print(f"  r(claim_strength, measured pre-novelty) = {rho:+.3f}  (n={len(sub)})")

    print("\n=== Do claims/hedging pay? (within-year vs log-citations) ===")
    for c in ["claim_strength", "hedging"]:
        r, n = within_year(df, c)
        print(f"  {c:16s} r={r:+.3f} (n={n})")

    print("\n=== Quadrants (2010-2021) ===")
    q = df[(df["year"] >= 2010) & (df["year"] <= 2021)].dropna(subset=["measured_pct", "claim_pct"])
    quads = {
        "HUMBLE PIONEER (measured>=70, claim<=30)": q[(q.measured_pct >= 70) & (q.claim_pct <= 30)],
        "LOUD PIONEER   (measured>=70, claim>=70)": q[(q.measured_pct >= 70) & (q.claim_pct >= 70)],
        "OVERCLAIMER    (measured<=30, claim>=70)": q[(q.measured_pct <= 30) & (q.claim_pct >= 70)],
        "QUIET INCREMENT(measured<=30, claim<=30)": q[(q.measured_pct <= 30) & (q.claim_pct <= 30)],
    }
    for name, g in quads.items():
        print(f"  {name:42s} n={len(g):4d}  median cit={g['citation_count'].median():4.0f}  "
              f"p90={g['citation_count'].quantile(0.9):5.0f}")

    print("\n  Sample HUMBLE PIONEERS (highest measured, lowest claim):")
    hp = quads["HUMBLE PIONEER (measured>=70, claim<=30)"].nlargest(5, "citation_count")
    for _, r in hp.iterrows():
        print(f"    [{int(r['year'])}] {r['title'][:60]} ({int(r['citation_count'])}cit)")
        print(f"        claims: {str(r['claimed_contrib'])[:90]}")
    print("\n  Sample OVERCLAIMERS (highest claim, lowest measured):")
    oc = quads["OVERCLAIMER    (measured<=30, claim>=70)"].nlargest(5, "citation_count")
    for _, r in oc.iterrows():
        print(f"    [{int(r['year'])}] {r['title'][:60]} ({int(r['citation_count'])}cit)")
        print(f"        claims: {str(r['claimed_contrib'])[:90]}")

    print("\n=== Golden set claim strengths ===")
    for frag in ["GloVe: Global Vectors", "Linguistic Regularities", "Convolutional Neural Networks for Sentence"]:
        m = df["title"].str.contains(frag, case=False, na=False, regex=False)
        if m.any() and np.isfinite(df[m].iloc[0]["claim_strength"]):
            r = df[m].iloc[0]
            print(f"  claim={r['claim_strength']:3.0f} hedge={r['hedging']:3.0f}  {r['title'][:50]}")

    print("\n=== claim_strength as a stack feature ===")
    base = ["ref_pipeline", "rag_mini", "rag_qwen35_9b", "rag_gemma4_e4b", "lead_years", "flow_speed"]
    for feats, name in [(base, "best causal (ref)"),
                        (base + ["claim_strength", "hedging"], "+ claims")]:
        r, _, _ = loyo_eval(df, feats, "ridge")
        print(f"  {name:20s} ridge={r:+.3f}")

    df[has][["paper_id", "title", "year", "citation_count", "claim_strength", "hedging",
             "claimed_contrib", "measured_pct", "claim_pct"]].to_parquet(EXP9 / "claims.parquet")
    print(f"\nsaved {EXP9/'claims.parquet'}")


if __name__ == "__main__":
    main()
