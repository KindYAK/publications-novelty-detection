#!/usr/bin/env python3
"""exp007 — queryable interpretable index over facet cards.

Supports queries of the form:
    "about X and Y, with a very novel angle"   -> include=[X, Y], novel_in="mechanism"
    "about X but not Y"                        -> include=[X], exclude=[Y]
    "novel METHOD applied to a standard problem" -> facet-specific novelty filters

Matching: each include/exclude phrase is embedded and compared against the paper's
topical facets (domain, problem, method). Novelty filters use the per-facet kNN
novelty percentiles (vs PRIOR papers, within +-2y cohort) from facet_novelty.py.
Everything shown to the user is interpretable: the card itself explains WHY a paper
matched and WHERE its novelty lives.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EXP7 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP5))

import run_exp  # noqa: E402

TOPICAL = ["domain", "problem", "method"]


class FacetIndex:
    def __init__(self):
        self.df = pd.read_parquet(EXP7 / "facet_cards.parquet").reset_index(drop=True)
        self.emb = {}
        for f in TOPICAL:
            E = np.load(EXP7 / f"facet_emb_{f}.npy")
            self.emb[f] = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-10)

    def _phrase_sim(self, phrase):
        q = run_exp.embed_texts([phrase], f"exp007_query_{abs(hash(phrase)) % 10**10}")[0]
        q = q / (np.linalg.norm(q) + 1e-10)
        # best match across topical facets — "about X" can live in domain OR problem OR method
        return np.max(np.stack([self.emb[f] @ q for f in TOPICAL]), axis=0)

    def search(self, include, exclude=(), novel_in=None, min_pct=80, standard_in=None,
               max_pct=40, top=8, years=None):
        df = self.df
        score = np.ones(len(df))
        for ph in include:
            score = np.minimum(score, self._phrase_sim(ph))   # weakest include link governs
        for ph in exclude:
            s = self._phrase_sim(ph)
            tm = self.df["title"].str.contains(ph.split()[0], case=False, na=False, regex=False)
            score = np.where((s > 0.40) | tm.values, -1.0, score)   # hard veto on excluded topic
        mask = score > 0
        if years:
            mask &= df["year"].between(*years).values
        if novel_in:
            mask &= (df[f"pct_{novel_in}"] >= min_pct).values
        if standard_in:
            mask &= (df[f"pct_{standard_in}"] <= max_pct).values
        idx = np.where(mask)[0]
        idx = idx[np.argsort(-score[idx])][:top]
        return df.iloc[idx].assign(match=score[idx])

    def show(self, res, novel_in=None):
        for _, r in res.iterrows():
            nov = "  ".join([f"{f}:{r[f'pct_{f}']:.0f}" for f in ["problem", "method", "mechanism"]
                             if not np.isnan(r[f"pct_{f}"])])
            print(f"  [{r['match']:.2f}] {r['title'][:64]} ({int(r['year'])}, {int(r['citation_count'])}cit)")
            print(f"        problem:   {r['problem'][:88]}")
            print(f"        mechanism: {r['mechanism'][:88]}")
            print(f"        novelty-pct [{nov}]  recomb:{r['pct_recomb']:.0f}")
        print()


def main():
    ix = FacetIndex()
    print(f"index: {len(ix.df)} cards\n")

    print("=" * 90)
    print("Q1: 'about word embeddings AND sentiment, with a very novel angle' (mechanism >= 80pct)")
    print("=" * 90)
    ix.show(ix.search(["word embeddings", "sentiment analysis"], novel_in="mechanism", min_pct=80))

    print("=" * 90)
    print("Q2: 'about machine translation but NOT neural networks'")
    print("=" * 90)
    ix.show(ix.search(["machine translation"], exclude=["neural network deep learning"]))

    print("=" * 90)
    print("Q3: 'novel METHOD on a standard, well-known problem' (method >= 85, problem <= 40)")
    print("=" * 90)
    ix.show(ix.search(["word representation learning"], novel_in="method", min_pct=85,
                      standard_in="problem", max_pct=40))

    print("=" * 90)
    print("Q4: 'atypical recombination: cross-lingual + evaluation' (recomb >= 85pct)")
    print("=" * 90)
    ix.show(ix.search(["cross-lingual transfer", "evaluation methodology"],
                      novel_in="recomb", min_pct=85))


if __name__ == "__main__":
    main()
