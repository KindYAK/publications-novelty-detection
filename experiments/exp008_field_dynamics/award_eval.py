#!/usr/bin/env python3
"""exp008 — ACL Test-of-Time awards as CITATION-FREE ground truth.

Award winners (10-year ToT, awarded 2019-2025, i.e. papers 2009-2015) that fall
inside our embedding-topic corpus. For each, report the within-cohort percentile
of every citation-free score we built; then test whether award papers rank above
the corpus median (Mann-Whitney).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

EXP6 = Path(__file__).resolve().parent.parent / "exp006_methodology"
EXP7 = Path(__file__).resolve().parent.parent / "exp007_interpretable"
EXP8 = Path(__file__).resolve().parent

# title fragments, unique enough for exact substring match
AWARDS = [
    ("Recognizing Contextual Polarity", 2009),
    ("Distributional Memory", 2010),
    ("Word Representations: A Simple and General Method", 2010),
    ("Lexicon-Based Methods for Sentiment Analysis", 2011),
    ("Finding Deceptive Opinion Spam", 2011),
    ("Baselines and Bigrams", 2012),
    ("Universal Dependency Annotation for Multilingual Parsing", 2013),
    ("Recursive Deep Models for Semantic Compositionality", 2013),
    ("GloVe: Global Vectors", 2014),
    ("Effective Approaches to Attention-based Neural Machine Translation", 2015),
]

SCORES = [
    ("pre_pct", "pre-novelty"),          # kNN novelty vs prior (exp007)
    ("conv_pct", "convergence"),         # field moved toward it
    ("pioneer_pct", "pioneer"),          # neighbors mostly after it
    ("lead_pct", "flow lead"),           # ahead of cluster trajectory (exp008)
    ("pct_mechanism", "mech novelty"),   # facet novelty (exp007)
    ("pct_recomb", "recombination"),
]


def main():
    pio = pd.read_parquet(EXP7 / "pioneer_scores.parquet")
    lead = pd.read_parquet(EXP8 / "flow2_lead.parquet")[["paper_id", "lead_years", "lead_pct"]]
    df = pio.merge(lead, on="paper_id", how="left")
    fc = EXP7 / "facet_cards.parquet"
    if fc.exists():
        df = df.merge(pd.read_parquet(fc)[["paper_id", "pct_mechanism", "pct_problem",
                                           "pct_method", "pct_recomb"]], on="paper_id", how="left")
    else:
        for c in ["pct_mechanism", "pct_problem", "pct_method", "pct_recomb"]:
            df[c] = np.nan

    print("=== ACL Test-of-Time winners inside the corpus ===\n")
    found = []
    cols_avail = [c for c, _ in SCORES if c in df.columns]
    for frag, yr in AWARDS:
        m = df["title"].str.contains(frag, case=False, na=False, regex=False)
        if not m.any():
            print(f"  [not in corpus] {frag} ({yr})")
            continue
        r = df[m].iloc[0]
        found.append(r)
        vals = "  ".join(f"{lab}={r[c]:5.1f}" if np.isfinite(r.get(c, np.nan)) else f"{lab}=  n/a"
                         for c, lab in SCORES if c in df.columns)
        print(f"  [TOT ] {r['title'][:58]} ({int(r['year'])}, {int(r['citation_count'])}cit)")
        print(f"         {vals}")

    if len(found) < 3:
        print("\ntoo few matches for stats")
        return
    fd = pd.DataFrame(found)

    print(f"\n=== Do citation-free scores rank the {len(fd)} award papers high? ===")
    print("  (percentiles: 50 = corpus median under the null)\n")
    for c, lab in SCORES:
        if c not in df.columns:
            continue
        v = fd[c].dropna()
        if len(v) < 3:
            print(f"  {lab:14s} n/a (only {len(v)} award papers scored)")
            continue
        rest = df[c].dropna()
        u, p = mannwhitneyu(v, rest, alternative="greater")
        print(f"  {lab:14s} award median pct={v.median():5.1f}  (n={len(v)}, MW one-sided p={p:.3f})")

    comp = fd[[c for c in ["pre_pct", "conv_pct", "pioneer_pct"] if c in fd.columns]].mean(axis=1)
    print(f"\n  composite (pre+conv+pioneer) award median: {comp.median():.1f} pct")
    fd.to_parquet(EXP8 / "award_papers.parquet")
    print(f"saved {EXP8/'award_papers.parquet'}")


if __name__ == "__main__":
    main()
