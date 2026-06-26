#!/usr/bin/env python3
"""Can the demo run on ALL 442K papers instead of ~5200? Measure (1) query SPEED over the full corpus and
(2) whether the originator/impact/class data joins cleanly to the embeddings. Decides: is the bottleneck
speed (no) or facet data (yes)?  Prints a worked 'earth-quakers / forgotten about X' query as proof."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from explore import load_corpus

EMB = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly/embeddings"
META = Path(__file__).resolve().parent.parent / "exp011_arxiv_seismo"
DATA = Path(__file__).resolve().parent.parent.parent / "data/processed/v3/dataset_v3.parquet"
FILES = {"cs.CL": "cs_CL", "cs.CV": "cs_CV", "cs.LG": "cs_LG", "cs.AI": "cs_AI"}
HI, THR = 0.90, 0.77


def cls(o, i):
    return ("EARTH" if i >= HI and o >= THR else "POPULAR" if i >= HI
            else "FORGOTTEN" if o >= THR else "ordinary")


def main():
    t0 = time.time()
    tt = pd.read_parquet(DATA, columns=["arxiv_id", "title"])
    tmap = dict(zip(tt["arxiv_id"].astype(str), tt["title"]))
    E, ids = [], []
    for topic, cat in FILES.items():
        e = np.load(sorted(EMB.glob(f"exp011_{cat}_n*.npy"))[0]).astype(np.float32)
        e /= (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
        m = pd.read_parquet(META / f"meta_{cat}.parquet", columns=["arxiv_id"])
        E.append(e); ids.append(m["arxiv_id"].astype(str).values)
    E = np.vstack(E); ids = np.concatenate(ids)
    titles = np.array([str(tmap.get(a, "")) for a in ids], dtype=object)
    print(f"loaded {E.shape[0]:,} embeddings dim={E.shape[1]} in {time.time()-t0:.1f}s, RAM≈{E.nbytes/1e9:.1f}GB")

    # join originator + impact from the corpus (citation-free originator axis already computed for all)
    corp = load_corpus().drop_duplicates("aidn").set_index("aidn")
    o = pd.Series(ids).map(corp["r_after_density"]).values
    i = pd.Series(ids).map(corp["cit"]).values
    has = ~(np.isnan(o.astype(float)) | np.isnan(i.astype(float)))
    print(f"joined originator+impact for {has.sum():,}/{len(ids):,} ({has.mean()*100:.0f}%) of embedded papers")

    # SPEED: brute-force cosine of one query vs all 442K, averaged over 5 queries
    rng = np.random.default_rng(0)
    ts = []
    for k in range(5):
        q = E[rng.integers(len(E))]
        t = time.time(); sims = E @ q; np.argpartition(-sims, 50); ts.append(time.time() - t)
    print(f"QUERY SPEED over {len(E):,} papers: {np.mean(ts)*1000:.0f} ms/query  → {'NO lag' if np.mean(ts)<0.5 else 'LAGS'}")

    # worked proof: seed = a known landmark, show neighbours + their 4-class label
    for seed_title in ["BERT", "Denoising Diffusion Probabilistic"]:
        hit = np.where(pd.Series(titles).str.contains(seed_title, case=False, na=False).values)[0]
        if not len(hit):
            continue
        s = hit[0]; sims = E @ E[s]; top = np.argsort(-sims)[1:400]
        rows = [(ids[j], titles[j], o[j], i[j]) for j in top if has[j]]
        print(f"\n  near «{str(titles[s])[:40]}» — classes among 400 neighbours:")
        from collections import Counter
        c = Counter(cls(r[2], r[3]) for r in rows)
        print("   ", dict(c))
        eq = [r for r in rows if cls(r[2], r[3]) == "EARTH"][:3]
        fg = [r for r in rows if cls(r[2], r[3]) == "FORGOTTEN"][:3]
        for tag, lst in [("EARTH-QUAKER", eq), ("FORGOTTEN-PIONEER", fg)]:
            for aid, tt, oo, ii in lst:
                print(f"      {tag:18s} orig{oo:.2f} cit{ii:.2f}  {aid}  {str(tt)[:54]}")


if __name__ == "__main__":
    main()
