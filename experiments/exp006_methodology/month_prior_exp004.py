#!/usr/bin/env python3
"""exp006 — month-granular prior pools on exp004's arXiv corpora (user's suggestion).

exp004 paper_ids are arXiv ids (YYMM.NNNNN) -> month-level publication dates for ~94%
of papers. For each topic: mean-pool cached idea embeddings per paper, then score
novelty as kNN distance against papers >= G months older (G = 1), vs the coarse
year-prior used so far. Validation: within-year Spearman (mature years for each topic).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

EXP4 = Path(__file__).resolve().parent.parent / "exp004_multi_topic"
TOPICS = ["transformers", "diffusion_models", "federated_learning", "few_shot_meta_learning"]


def parse_month(pid):
    if isinstance(pid, str) and len(pid) >= 5 and pid[:4].isdigit() and pid[4] == ".":
        yy, mm = int(pid[:2]), int(pid[2:4])
        if 1 <= mm <= 12:
            return (2000 + yy) * 12 + mm
    return None


def knn_gap(emb, t, k=10, gap=1, min_prior=100):
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)
    t = np.asarray(t)
    nov = np.full(len(emb), np.nan)
    for v in sorted(set(t.tolist())):
        cur = t == v
        prior = t < (v - gap + 1)  # gap=1: strictly earlier period; gap=2: skip 1 period
        if prior.sum() < min_prior or cur.sum() == 0:
            continue
        nn = NearestNeighbors(n_neighbors=min(k, int(prior.sum())), metric="cosine").fit(emb[prior])
        d, _ = nn.kneighbors(emb[cur])
        nov[cur] = d.mean(axis=1)
    return nov


def within_year_r(df, col, min_n=60):
    rows = []
    for y in sorted(df["year"].dropna().unique()):
        sub = df[df["year"] == y].dropna(subset=[col, "citation_count"])
        if len(sub) < min_n:
            continue
        r, _ = spearmanr(sub[col], np.log1p(sub["citation_count"]))
        rows.append((r, len(sub)))
    if not rows:
        return np.nan
    rs, ns = zip(*rows)
    return float(np.average(rs, weights=ns))


def main():
    print(f"{'topic':26s} {'n(dated)':>9s} {'year-prior':>11s} {'month gap=1':>12s} {'month gap=3':>12s} {'month gap=6':>12s}")
    for topic in TOPICS:
        papers = pd.read_parquet(EXP4 / topic / "papers.parquet")
        ideas = json.loads((EXP4 / topic / "ideas.json").read_text())
        embs = np.load(EXP4 / topic / "idea_embeddings.npy")
        flat_pid = []
        for it in ideas:
            flat_pid.extend([it["paper_id"]] * len(it["ideas"]))
        if len(flat_pid) != len(embs):
            print(f"{topic:26s} idea/emb count mismatch ({len(flat_pid)} vs {len(embs)}), skipping")
            continue
        flat_pid = np.array(flat_pid)
        # mean-pool per paper
        order = [it["paper_id"] for it in ideas]
        rows, pids = [], []
        for pid in order:
            m = flat_pid == pid
            if m.sum() == 0:
                continue
            v = embs[m].mean(axis=0)
            rows.append(v / (np.linalg.norm(v) + 1e-10))
            pids.append(pid)
        pe = np.array(rows, dtype=np.float32)

        meta = papers.set_index("paper_id")
        months = np.array([parse_month(p) or -1 for p in pids])
        years = np.array([meta["year"].get(p, np.nan) for p in pids])
        keep = (months > 0) & ~pd.isna(years)
        pe, pids_k = pe[keep], [p for p, k in zip(pids, keep) if k]
        months_k, years_k = months[keep], years[keep].astype(int)

        df = pd.DataFrame({"paper_id": pids_k, "year": years_k})
        df["citation_count"] = [meta["citation_count"].get(p, np.nan) for p in pids_k]

        # year-prior baseline (same dated subset)
        df["nov_year"] = knn_gap(pe, years_k, gap=1, min_prior=100)
        out = [within_year_r(df, "nov_year")]
        for g in [1, 3, 6]:
            df[f"nov_m{g}"] = knn_gap(pe, months_k, gap=g, min_prior=100)
            out.append(within_year_r(df, f"nov_m{g}"))
        print(f"{topic:26s} {len(df):>9d} {out[0]:+11.3f} {out[1]:+12.3f} {out[2]:+12.3f} {out[3]:+12.3f}")


if __name__ == "__main__":
    main()
