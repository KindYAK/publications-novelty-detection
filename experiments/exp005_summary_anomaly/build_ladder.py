#!/usr/bin/env python3
"""exp005 — the ablation LADDER: how much pipeline structure does novelty detection need?

Rungs (all -> time-ordered kNN novelty, k=10, all prior):
  1. abstract            : raw abstract embedding (1 vec/paper)
  2. summary             : 1 holistic LLM conceptual summary (1 vec/paper)   [user's proposal]
  3. ideas_meanpool      : N idea vecs -> mean -> 1 vec/paper -> kNN
  4. ideas_maxpool       : N idea vecs -> elementwise max -> 1 vec/paper -> kNN
  5. ideas_peridea_max   : each idea gets its own kNN-to-prior-ideas; paper = MAX over ideas
  6. ideas_peridea_mean  : same, paper = MEAN over ideas
  ref. exp001 full pipeline (chunk+extract+cluster+spectrum): p_nn_novelty

Isolates which step actually carries the signal.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

import run_exp  # reuse build_base_df, evaluate, knn_novelty, embed_texts, load_summaries

PROJECT = Path(__file__).resolve().parent.parent.parent
EXP5 = PROJECT / "experiments" / "exp005_summary_anomaly"
EMB_CACHE = EXP5 / "embeddings"
EMB_CACHE.mkdir(parents=True, exist_ok=True)

IDEA_SOURCES = {
    "novelty": EXP5 / "idealists",
    "comprehensive": EXP5 / "idealists_comprehensive",
    "chunked": EXP5 / "chunked",  # reproduces exp001 chunked extraction
}


def load_idealists(dirpath):
    """Return dict paper_id -> [ideas]."""
    out = {}
    for f in Path(dirpath).glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("ideas"):
            out[d["paper_id"]] = d["ideas"]
    return out


def embed_all_ideas(idea_map, paper_order, source):
    """Embed every idea. Returns (idea_embs (M,D), idea_pid (M,))."""
    cache_e = EMB_CACHE / f"idealist_{source}_embs.npy"
    cache_m = EMB_CACHE / f"idealist_{source}_meta.json"
    flat_texts, flat_pid = [], []
    for pid in paper_order:
        for idea in idea_map.get(pid, []):
            flat_texts.append(idea)
            flat_pid.append(pid)
    if cache_e.exists() and cache_m.exists():
        meta = json.loads(cache_m.read_text())
        if meta["pids"] == flat_pid:
            return np.load(cache_e), np.array(flat_pid)
    # tag keyed on source+count so a partial run can't return stale embeddings
    embs = run_exp.embed_texts(flat_texts, f"idealist_{source}_n{len(flat_texts)}")
    np.save(cache_e, embs)
    cache_m.write_text(json.dumps({"pids": flat_pid}))
    return embs, np.array(flat_pid)


def pool_paper_embeddings(idea_embs, idea_pid, paper_order, how="mean"):
    """Aggregate idea embeddings into one vector per paper."""
    out = []
    pids = []
    for pid in paper_order:
        mask = idea_pid == pid
        if mask.sum() == 0:
            continue
        E = idea_embs[mask]
        if how == "mean":
            v = E.mean(axis=0)
        elif how == "max":
            v = E.max(axis=0)  # elementwise max
        v = v / (np.linalg.norm(v) + 1e-10)
        out.append(v)
        pids.append(pid)
    return np.array(out, dtype=np.float32), pids


def peridea_idea_novelty(idea_embs, idea_pid, pid_to_year, k=10, min_prior=200, max_prior=20000):
    """Each idea -> mean cosine dist to k nearest PRIOR ideas. Returns idea_nov array (M,).
    Computed ONCE; aggregate to paper-level separately. Prior pool subsampled to max_prior
    (fixed deterministic stride) so brute-force kNN stays tractable on ~130K ideas."""
    E = idea_embs / (np.linalg.norm(idea_embs, axis=1, keepdims=True) + 1e-10)
    years = np.array([pid_to_year[p] for p in idea_pid])
    idea_nov = np.full(len(E), np.nan)
    for y in sorted(set(years.tolist())):
        prior_idx = np.where(years < y)[0]
        cur = years == y
        if len(prior_idx) < min_prior or cur.sum() == 0:
            continue
        if len(prior_idx) > max_prior:
            # deterministic uniform stride subsample (no RNG -> reproducible)
            stride = len(prior_idx) / max_prior
            sel = (np.arange(max_prior) * stride).astype(int)
            prior_idx = prior_idx[sel]
        kk = min(k, len(prior_idx))
        nn = NearestNeighbors(n_neighbors=kk, metric="cosine").fit(E[prior_idx])
        d, _ = nn.kneighbors(E[cur])
        idea_nov[cur] = d.mean(axis=1)
    return idea_nov


def aggregate_peridea(idea_nov, idea_pid, agg="max"):
    """Aggregate per-idea novelty to paper level (max or mean over a paper's ideas)."""
    out = {}
    for pid in set(idea_pid.tolist()):
        m = idea_pid == pid
        vals = idea_nov[m]
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            continue
        out[pid] = float(np.max(vals) if agg == "max" else np.mean(vals))
    return out


def run_idea_rungs(df, pid_to_year, source, results):
    """Run the 4 idea-based rungs for one idea source (novelty / comprehensive)."""
    dirpath = IDEA_SOURCES[source]
    if not dirpath.exists() or not any(dirpath.glob("*.json")):
        print(f"  [{source}] no idea-lists found, skipping")
        return
    idea_map = load_idealists(dirpath)
    paper_order = [p for p in df["paper_id"] if p in idea_map]
    idea_embs, idea_pid = embed_all_ideas(idea_map, paper_order, source)
    avg = len(idea_embs) / max(len(paper_order), 1)
    print(f"  [{source}] {len(idea_map)} papers, {len(idea_embs)} ideas ({avg:.1f}/paper)")

    def add(col, nov_map, label):
        df[col] = df["paper_id"].map(nov_map)
        res = run_exp.evaluate(df, col)
        if res:
            res["metric"] = label
            results.append(res)

    pe, pids = pool_paper_embeddings(idea_embs, idea_pid, paper_order, how="mean")
    nov = run_exp.knn_novelty(pe, np.array([pid_to_year[p] for p in pids]), k=10, pool="mean")
    add(f"{source}_meanpool", dict(zip(pids, nov)), f"ideas[{source}] mean-pool (1 call, {avg:.0f} ideas)")

    pe, pids = pool_paper_embeddings(idea_embs, idea_pid, paper_order, how="max")
    nov = run_exp.knn_novelty(pe, np.array([pid_to_year[p] for p in pids]), k=10, pool="mean")
    add(f"{source}_maxpool", dict(zip(pids, nov)), f"ideas[{source}] max-pool (1 call, {avg:.0f} ideas)")

    idea_nov = peridea_idea_novelty(idea_embs, idea_pid, pid_to_year, k=10)  # compute ONCE
    add(f"{source}_peridea_max", aggregate_peridea(idea_nov, idea_pid, "max"),
        f"ideas[{source}] per-idea kNN, MAX over ideas")
    add(f"{source}_peridea_mean", aggregate_peridea(idea_nov, idea_pid, "mean"),
        f"ideas[{source}] per-idea kNN, MEAN over ideas")


def main():
    df = run_exp.build_base_df()
    pid_to_year = dict(zip(df["paper_id"], df["year"]))
    results = []

    # REF: original chunked+clustered full pipeline (mean-pool of ~12 chunked ideas)
    r = run_exp.evaluate(df, "p_nn_novelty"); r["metric"] = "REF chunked full-pipeline (~12 ideas, mean-pool)"; results.append(r)

    # 1 abstract
    df2, acol = run_exp.add_abstract_metric(df.copy(), k=10, pool="mean")
    df[acol] = df["paper_id"].map(dict(zip(df2["paper_id"], df2[acol])))
    r = run_exp.evaluate(df, acol); r["metric"] = "1 vec: abstract"; results.append(r)

    # 2 summary
    out = run_exp.add_summary_metric(df.copy(), "novelty", "fulltext", k=10, pool="mean")
    if out:
        df2, scol = out
        df[scol] = df["paper_id"].map(dict(zip(df2["paper_id"], df2[scol])))
        r = run_exp.evaluate(df, scol); r["metric"] = "1 vec: holistic summary [PROPOSAL]"; results.append(r)

    # idea-based rungs for each source
    for source in ["novelty", "comprehensive", "chunked"]:
        run_idea_rungs(df, pid_to_year, source, results)

    rdf = pd.DataFrame(results)
    cols = ["metric", "n_test", "spearman_r", "golden_high_mean_pct", "golden_high_min_pct",
            "golden_low_mean_pct", "trash_prec_le19", "trash_max_cit"]
    print("\n" + "=" * 120)
    print(rdf[cols].to_string(index=False))
    print("=" * 120)
    rdf.to_csv(EXP5 / "results_ladder.csv", index=False)
    print(f"saved: {EXP5/'results_ladder.csv'}")


if __name__ == "__main__":
    main()
