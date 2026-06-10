#!/usr/bin/env python3
"""exp006 — is embedding quality the bottleneck? Re-embed with text-embedding-3-large.

Re-embeds the two best-value representations (summary texts, ideas6 idea texts) with
3-large (3072 dims) and re-runs within-year evaluation. Cost ~$0.25.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EXP6 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP5))

import run_exp        # noqa: E402
import build_ladder   # noqa: E402


def embed_large(texts, tag, batch=512):
    cache_f = EXP6 / f"emb_large_{tag}.npy"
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
                resp = client.embeddings.create(model="text-embedding-3-large", input=b)
                embs.extend([d.embedding for d in resp.data])
                break
            except Exception as e:
                if attempt < 5:
                    time.sleep(1.5 * (attempt + 1))
                else:
                    raise RuntimeError(f"batch {i}: {e}")
        n = min(i + batch, len(texts))
        print(f"    embed3L [{n}/{len(texts)}] {n/(time.time()-t0):.0f}/s", flush=True)
    arr = np.array(embs, dtype=np.float32)
    np.save(cache_f, arr)
    return arr


def within_year_r(df, col, years=range(2019, 2026), min_n=80):
    rows = []
    for y in years:
        sub = df[df["year"] == y].dropna(subset=[col, "citation_count"])
        if len(sub) < min_n:
            continue
        r, _ = spearmanr(sub[col], np.log1p(sub["citation_count"]))
        rows.append((r, len(sub)))
    rs, ns = zip(*rows)
    return float(np.average(rs, weights=ns))


def main():
    df = pd.read_parquet(EXP6 / "scores.parquet")
    base = run_exp.build_base_df()
    pid_to_year = dict(zip(base["paper_id"], base["year"]))

    print("=== summary texts, 3-large ===")
    sums = run_exp.load_summaries("novelty", "fulltext")
    have = base[base["paper_id"].isin(sums.keys())].reset_index(drop=True)
    texts = [sums[p] for p in have["paper_id"]]
    emb = embed_large(texts, "summary")
    for k in [10, 100]:
        nov = run_exp.knn_novelty(emb, have["year"].values, k=k, pool="mean")
        df["_t"] = df["paper_id"].map(dict(zip(have["paper_id"], nov)))
        small = within_year_r(df, "summary") if k == 10 else None
        print(f"  k={k:3d}: 3-large within-year r={within_year_r(df, '_t'):+.3f}"
              + (f"   (3-small k=10 was {small:+.3f})" if small else ""))

    print("=== ideas6 idea texts, 3-large, mean-pool ===")
    idea_map = build_ladder.load_idealists(build_ladder.IDEA_SOURCES["novelty"])
    order = [p for p in base["paper_id"] if p in idea_map]
    flat_texts, flat_pid = [], []
    for pid in order:
        for idea in idea_map[pid]:
            flat_texts.append(idea)
            flat_pid.append(pid)
    emb = embed_large(flat_texts, "ideas6")
    flat_pid = np.array(flat_pid)
    rows, pids = [], []
    for pid in order:
        m = flat_pid == pid
        v = emb[m].mean(axis=0)
        rows.append(v / (np.linalg.norm(v) + 1e-10))
        pids.append(pid)
    pe = np.array(rows, dtype=np.float32)
    years = np.array([pid_to_year[p] for p in pids])
    for k in [10, 100]:
        nov = run_exp.knn_novelty(pe, years, k=k, pool="mean")
        df["_t"] = df["paper_id"].map(dict(zip(pids, nov)))
        print(f"  k={k:3d}: 3-large within-year r={within_year_r(df, '_t'):+.3f}")
    print(f"  (3-small reference: ideas6_mean k=10 {within_year_r(df, 'ideas6_mean'):+.3f}, k=100 ~+0.104)")


if __name__ == "__main__":
    main()
