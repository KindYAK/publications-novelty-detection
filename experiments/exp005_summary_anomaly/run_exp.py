#!/usr/bin/env python3
"""exp005 — Embed summaries, compute time-ordered kNN novelty, evaluate.

Compares paper representations, all fed through the SAME kNN-anomaly metric:
  - summary_<prompt>_<source>  : single LLM conceptual summary  (the proposed method)
  - abstract                   : raw abstract embedding         (clean baseline)
  - ideas_maxpool (existing)   : exp001 p_nn_novelty            (r=+0.487 reference)

kNN novelty (matches exp001 step4c): for each paper, find k nearest PRIOR papers
(by cosine), novelty = mean (or max) cosine distance to them. Time-ordered by year.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

PROJECT = Path(__file__).resolve().parent.parent.parent
EXP1 = PROJECT / "experiments" / "exp001_embeddings" / "data"
EXP5 = PROJECT / "experiments" / "exp005_summary_anomaly"
CACHE = EXP5 / "summaries"
EMB_CACHE = EXP5 / "embeddings"
EMB_CACHE.mkdir(parents=True, exist_ok=True)

_env = PROJECT / ".env"
if _env.exists():
    for line in _env.read_text(encoding="utf-8").strip().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

EMB_MODEL = "text-embedding-3-small"

GOLDEN_HIGH = [
    "GloVe: Global Vectors", "Linguistic Regularities in Continuous Space Word Representations",
    "Learning Word Vectors for Sentiment Analysis",
    "Convolutional Neural Networks for Sentence Classification",
    "Learning Phrase Representations using", "Word Representations: A Simple and General Method",
]
GOLDEN_LOW = [
    "Named Entity Recognition with Bidirectional", "Relation Classification via Convolutional Deep",
    "Knowledge Graph Embedding via Dynamic Mapping Matrix",
]


# ---------------------------------------------------------------------------
# Load summaries
# ---------------------------------------------------------------------------
def load_summaries(prompt, source):
    """Return dict paper_id -> summary text."""
    out = {}
    for f in CACHE.glob(f"{prompt}__{source}__*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        out[d["paper_id"]] = d["summary"]
    return out


# ---------------------------------------------------------------------------
# Embedding (cached per prompt/source)
# ---------------------------------------------------------------------------
def embed_texts(texts, tag, batch=2048):
    """Embed a list of texts SEQUENTIALLY in large batches, caching to <tag>.npy.
    Sequential (not concurrent) because concurrent connections hang in this environment;
    a single 2048-batch returns in ~5s, so ~68 batches ≈ 6 min for 140K ideas."""
    cache_f = EMB_CACHE / f"{tag}.npy"
    if cache_f.exists():
        return np.load(cache_f)
    from openai import OpenAI
    client = OpenAI(timeout=60.0, max_retries=2)
    embs = []
    t0 = time.time()
    for i in range(0, len(texts), batch):
        b = [t[:8000] for t in texts[i:i + batch]]
        for attempt in range(6):
            try:
                resp = client.embeddings.create(model=EMB_MODEL, input=b)
                embs.extend([d.embedding for d in resp.data])
                break
            except Exception as e:
                if attempt < 5:
                    time.sleep(1.5 * (attempt + 1))
                else:
                    raise RuntimeError(f"batch {i} failed: {e}")
        n = min(i + batch, len(texts))
        print(f"    embed [{n}/{len(texts)}] {n/(time.time()-t0):.0f}/s", flush=True)
    arr = np.array(embs, dtype=np.float32)
    np.save(cache_f, arr)
    return arr


# ---------------------------------------------------------------------------
# Time-ordered kNN novelty
# ---------------------------------------------------------------------------
def knn_novelty(emb, years, k=10, window=None, pool="mean", min_prior=30):
    """emb: (N,D) float32. Returns novelty array (N,), NaN where insufficient prior."""
    # normalize for cosine
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)
    years = np.asarray(years)
    nov = np.full(len(emb), np.nan, dtype=np.float64)
    for year in sorted(set(years.tolist())):
        if window:
            prior_mask = (years >= year - window) & (years < year)
        else:
            prior_mask = years < year
        cur_mask = years == year
        if prior_mask.sum() < min_prior or cur_mask.sum() == 0:
            continue
        prior = emb[prior_mask]
        kk = min(k, len(prior))
        nn = NearestNeighbors(n_neighbors=kk, metric="cosine").fit(prior)
        dists, _ = nn.kneighbors(emb[cur_mask])  # (n_cur, kk) cosine distances
        if pool == "mean":
            vals = dists.mean(axis=1)
        elif pool == "max":
            vals = dists.max(axis=1)
        elif pool == "min":
            vals = dists.min(axis=1)  # distance to NEAREST neighbor
        else:
            raise ValueError(pool)
        nov[cur_mask] = vals
    return nov


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(df, col, split_year=2019):
    """Spearman vs log(cit) on test set + golden percentiles + trash precision."""
    valid = df.dropna(subset=[col, "citation_count"]).copy()
    test = valid[valid["year"] >= split_year]
    if len(test) < 50:
        return None
    r, p = spearmanr(test[col], np.log1p(test["citation_count"]))

    # golden percentiles (computed over the WHOLE valid set, like exp001)
    valid["_pct"] = valid[col].rank(pct=True) * 100
    hi = []
    for frag in GOLDEN_HIGH:
        m = valid["title"].str.contains(frag, case=False, na=False, regex=False)
        if m.any():
            hi.append(float(valid.loc[m, "_pct"].iloc[0]))
    lo = []
    for frag in GOLDEN_LOW:
        m = valid["title"].str.contains(frag, case=False, na=False, regex=False)
        if m.any():
            lo.append(float(valid.loc[m, "_pct"].iloc[0]))

    # trash detection: bottom 20% by novelty -> precision of <=19 cit (on full valid set)
    thresh = valid[col].quantile(0.20)
    flagged = valid[valid[col] <= thresh]
    prec19 = float((flagged["citation_count"] <= 19).mean()) if len(flagged) else np.nan
    prec9 = float((flagged["citation_count"] <= 9).mean()) if len(flagged) else np.nan
    max_cit_flagged = int(flagged["citation_count"].max()) if len(flagged) else 0

    return {
        "metric": col,
        "n_test": len(test),
        "spearman_r": round(float(r), 4),
        "p_value": f"{p:.1e}",
        "golden_high_mean_pct": round(float(np.mean(hi)), 1) if hi else None,
        "golden_high_min_pct": round(float(np.min(hi)), 1) if hi else None,
        "golden_low_mean_pct": round(float(np.mean(lo)), 1) if lo else None,
        "trash_n_flagged": len(flagged),
        "trash_prec_le19": round(prec19 * 100, 1),
        "trash_prec_le9": round(prec9 * 100, 1),
        "trash_max_cit": max_cit_flagged,
    }


def build_base_df():
    subset = pd.read_parquet(EXP1 / "subset.parquet")
    metrics = pd.read_parquet(EXP1 / "metrics_v3.parquet")
    df = subset[["acl_id", "title", "year", "citation_count", "abstract"]].copy()
    df = df.rename(columns={"acl_id": "paper_id"})
    # bring in existing ideas-based p_nn_novelty (the r=0.487 reference)
    df = df.merge(metrics[["paper_id", "p_nn_novelty", "D_M", "BPI_original"]], on="paper_id", how="left")
    return df


def add_summary_metric(df, prompt, source, k=10, pool="mean", window=None):
    """Embed summaries for (prompt,source), compute kNN novelty, add column. Returns col name."""
    sums = load_summaries(prompt, source)
    if not sums:
        print(f"  WARNING: no summaries for {prompt}/{source}")
        return None
    tag = f"{prompt}__{source}"
    # Align to df order, only papers that have a summary
    have = df[df["paper_id"].isin(sums.keys())].copy()
    texts = [sums[pid] for pid in have["paper_id"]]
    emb = embed_texts(texts, tag)
    assert len(emb) == len(have), f"emb {len(emb)} != have {len(have)}"
    nov = knn_novelty(emb, have["year"].values, k=k, window=window, pool=pool)
    col = f"sum_{prompt}_{source}_k{k}_{pool}" + (f"_w{window}" if window else "")
    have[col] = nov
    df = df.merge(have[["paper_id", col]], on="paper_id", how="left")
    return df, col


def add_abstract_metric(df, k=10, pool="mean", window=None):
    have = df.dropna(subset=["abstract"]).copy()
    have = have[have["abstract"].str.len() >= 40]
    texts = have["abstract"].tolist()
    emb = embed_texts(texts, "abstract_raw")
    assert len(emb) == len(have)
    nov = knn_novelty(emb, have["year"].values, k=k, window=window, pool=pool)
    col = f"abstract_k{k}_{pool}" + (f"_w{window}" if window else "")
    have[col] = nov
    df = df.merge(have[["paper_id", col]], on="paper_id", how="left")
    return df, col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", nargs="+", default=["novelty"])
    ap.add_argument("--sources", nargs="+", default=["fulltext"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--pool", default="mean")
    ap.add_argument("--split_year", type=int, default=2019)
    args = ap.parse_args()

    df = build_base_df()
    print(f"Base df: {len(df)} papers")
    results = []

    # Reference: existing ideas-based novelty
    res = evaluate(df, "p_nn_novelty", args.split_year)
    if res:
        res["metric"] = "ideas full-pipeline mean-pool (exp001 ref)"
        results.append(res)
    for refcol, name in [("D_M", "ideas_D_M (ref)"), ("BPI_original", "ideas_BPI_orig (ref)")]:
        r = evaluate(df, refcol, args.split_year)
        if r:
            r["metric"] = name
            results.append(r)

    # Abstract baseline
    df, acol = add_abstract_metric(df, k=args.k, pool=args.pool)
    res = evaluate(df, acol, args.split_year)
    if res:
        res["metric"] = f"abstract (k={args.k},{args.pool})"
        results.append(res)

    # Summary variants
    for prompt in args.prompts:
        for source in args.sources:
            out = add_summary_metric(df, prompt, source, k=args.k, pool=args.pool)
            if out is None:
                continue
            df, col = out
            res = evaluate(df, col, args.split_year)
            if res:
                res["metric"] = f"summary[{prompt}/{source}] (k={args.k},{args.pool})"
                results.append(res)

    rdf = pd.DataFrame(results)
    cols = ["metric", "n_test", "spearman_r", "golden_high_mean_pct", "golden_high_min_pct",
            "golden_low_mean_pct", "trash_prec_le19", "trash_max_cit"]
    print("\n" + "=" * 110)
    print(rdf[cols].to_string(index=False))
    print("=" * 110)
    out_f = EXP5 / "results_main.csv"
    rdf.to_csv(out_f, index=False)
    print(f"saved: {out_f}")


if __name__ == "__main__":
    main()
