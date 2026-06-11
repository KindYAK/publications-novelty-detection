#!/usr/bin/env python3
"""exp007 — per-facet novelty + recombination (atypical problem x method pairs).

From the facet cards:
  1. Embed each facet text separately (problem / method / mechanism).
  2. PER-FACET novelty: kNN distance to PRIOR papers' same facet. A paper can be
     "novel in mechanism, standard in problem" — decomposed, interpretable novelty.
  3. RECOMBINATION (Uzzi-style, conceptual version): cluster problems (K=40) and
     methods (K=40); atypicality of the (problem-cluster, method-cluster) pair
     = -log P(pair) / (P(problem) * P(method)) on PRIOR papers (PMI < 0 = atypical).
     "Known method transplanted to a new problem" without needing citation graphs.
  4. Validate: golden set patterns + within-year citation sanity + taxonomy overlays.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EXP7 = Path(__file__).resolve().parent
CACHE = EXP7 / "facets"
sys.path.insert(0, str(EXP5))

import run_exp  # noqa: E402

FACETS = ["problem", "method", "mechanism"]
GOLDEN_HIGH = ["GloVe: Global Vectors", "Linguistic Regularities in Continuous Space",
               "Learning Word Vectors for Sentiment Analysis",
               "Convolutional Neural Networks for Sentence Classification",
               "Learning Phrase Representations using", "Word Representations: A Simple and General Method"]
GOLDEN_LOW = ["Named Entity Recognition with Bidirectional", "Relation Classification via Convolutional Deep",
              "Knowledge Graph Embedding via Dynamic Mapping Matrix"]


def load_cards():
    rows = []
    for f in CACHE.glob("*.json"):
        rows.append(json.loads(f.read_text()))
    return pd.DataFrame(rows)


def knn_prior_novelty(emb, years, k=10, min_prior=50):
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)
    nov = np.full(len(emb), np.nan)
    for y in sorted(set(years.tolist())):
        cur = years == y
        prior = years < y
        if prior.sum() < min_prior or cur.sum() == 0:
            continue
        nn = NearestNeighbors(n_neighbors=min(k, int(prior.sum())), metric="cosine").fit(emb[prior])
        d, _ = nn.kneighbors(emb[cur])
        nov[cur] = d.mean(axis=1)
    return nov


def main():
    cards = load_cards()
    base = run_exp.build_base_df()
    df = cards.merge(base[["paper_id", "title", "year", "citation_count"]], on="paper_id")
    df = df.dropna(subset=["year"]).reset_index(drop=True)
    print(f"cards: {len(df)}")
    years = df["year"].values.astype(int)

    # ---------------- per-facet embeddings + novelty ----------------
    embs = {}
    for facet in FACETS:
        texts = df[facet].fillna("").tolist()
        embs[facet] = run_exp.embed_texts(texts, f"exp007_facet_{facet}_n{len(texts)}")
        df[f"nov_{facet}"] = knn_prior_novelty(embs[facet], years)
        np.save(EXP7 / f"facet_emb_{facet}.npy", embs[facet])  # row-aligned with facet_cards.parquet
        print(f"  embedded + scored facet: {facet}")

    # domain embedding for the query demo (topical matching; no novelty score for it)
    dom = run_exp.embed_texts(df["domain"].fillna("").tolist(), f"exp007_facet_domain_n{len(df)}")
    np.save(EXP7 / "facet_emb_domain.npy", dom)

    # ---------------- recombination ----------------
    # cluster on full corpus (clusters are descriptive vocab, not a temporal leak;
    # pair PROBABILITIES are computed on prior years only)
    km = {}
    for facet in ["problem", "method"]:
        E = embs[facet] / (np.linalg.norm(embs[facet], axis=1, keepdims=True) + 1e-10)
        km[facet] = KMeans(n_clusters=40, random_state=0, n_init=4).fit_predict(E)
        df[f"c_{facet}"] = km[facet]

    pmi = np.full(len(df), np.nan)
    for y in sorted(set(years.tolist())):
        cur = np.where(years == y)[0]
        prior = years < y
        if prior.sum() < 300 or len(cur) == 0:
            continue
        cp = df.loc[prior, "c_problem"].values
        cm = df.loc[prior, "c_method"].values
        n = len(cp)
        p_prob = pd.Series(cp).value_counts(normalize=True)
        p_meth = pd.Series(cm).value_counts(normalize=True)
        pair_counts = pd.crosstab(cp, cm)
        for i in cur:
            a, b = df.loc[i, "c_problem"], df.loc[i, "c_method"]
            joint = (pair_counts.loc[a, b] if (a in pair_counts.index and b in pair_counts.columns) else 0)
            p_joint = (joint + 0.5) / (n + 0.5 * 1600)   # smoothed
            denom = p_prob.get(a, 1 / n) * p_meth.get(b, 1 / n)
            pmi[i] = float(np.log(p_joint / denom))
    df["recomb_atypicality"] = -pmi   # higher = more atypical pair

    # ---------------- validation ----------------
    print("\n=== Golden set: per-facet novelty percentiles (within +-2y cohort) ===")
    for facet in FACETS + ["recomb"]:
        col = f"nov_{facet}" if facet != "recomb" else "recomb_atypicality"
        df[f"pct_{facet}"] = np.nan
        arr = df[col].values
        for i in range(len(df)):
            coh = np.abs(years - years[i]) <= 2
            v = arr[coh]
            v = v[~np.isnan(v)]
            if np.isnan(arr[i]) or len(v) < 50:
                continue
            df.loc[i, f"pct_{facet}"] = float((v < arr[i]).mean() * 100)

    hdr = "  {:5s} " + "  ".join([f"{f[:7]:>8s}" for f in FACETS + ["recomb"]]) + "   paper"
    print(hdr.format("tier"))
    for tier, frags in [("HIGH", GOLDEN_HIGH), ("LOW", GOLDEN_LOW)]:
        for frag in frags:
            m = df["title"].str.contains(frag, case=False, na=False, regex=False)
            if not m.any():
                continue
            r = df[m].iloc[0]
            vals = "  ".join([f"{r[f'pct_{f}']:8.1f}" for f in FACETS + ["recomb"]])
            print(f"  {tier:5s} {vals}   {r['title'][:44]} ({int(r['year'])})")

    print("\n=== Within-year citation sanity (2010-2021) ===")
    val = df[(df["year"] >= 2010) & (df["year"] <= 2021)].dropna(subset=["citation_count"])
    for facet in FACETS + ["recomb"]:
        col = f"nov_{facet}" if facet != "recomb" else "recomb_atypicality"
        wy = []
        for y in sorted(val["year"].unique()):
            sub = val[val["year"] == y].dropna(subset=[col])
            if len(sub) < 60:
                continue
            r, _ = spearmanr(sub[col], np.log1p(sub["citation_count"]))
            wy.append((r, len(sub)))
        rs, ns = zip(*wy)
        print(f"  {facet:10s} r={np.average(rs, weights=ns):+.3f}")

    # facet-novelty divergence: papers novel in mechanism but standard in problem
    print("\n=== Sample: novel-MECHANISM + standard-PROBLEM (2014-2020, mech>=90pct, prob<=40pct) ===")
    pick = df[(df["pct_mechanism"] >= 90) & (df["pct_problem"] <= 40) &
              (df["year"].between(2014, 2020))].nlargest(6, "citation_count")
    for _, r in pick.iterrows():
        print(f"  {r['title'][:58]} ({int(r['year'])}, {int(r['citation_count'])}cit)")
        print(f"    mechanism: {r['mechanism'][:90]}")

    keep = ["paper_id", "title", "year", "citation_count", "problem", "method", "mechanism",
            "domain", "contribution_type", "c_problem", "c_method", "recomb_atypicality"] + \
           [f"nov_{f}" for f in FACETS] + [f"pct_{f}" for f in FACETS + ["recomb"]]
    df[keep].to_parquet(EXP7 / "facet_cards.parquet")
    print(f"\nsaved {EXP7/'facet_cards.parquet'}")


if __name__ == "__main__":
    main()
