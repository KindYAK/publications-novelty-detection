#!/usr/bin/env python3
"""exp016 step 2b — try to BEAT after_density (AUC 0.758) on the eq-vs-pd headline by engineering
sharper citation-free 'wake' features directly from the FULL topic embedding matrix (after_density
in pioneer_v3 used only a 15k anchor sample). All features are pure embedding-cosine + dates."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from explore import load_gold

EMB = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly/embeddings"
META = Path(__file__).resolve().parent.parent / "exp011_arxiv_seismo"
FILES = {"cs.CL": "cs_CL", "cs.CV": "cs_CV", "cs.LG": "cs_LG", "cs.AI": "cs_AI"}
FEATS = ["wake20", "excess20", "logratio05", "foll2y", "growth2y", "max_after", "prior_gap"]


def main():
    earth, popd, _ = load_gold()
    rng = np.random.RandomState(0)
    allrows = []
    for topic, cat in FILES.items():
        npy = sorted(EMB.glob(f"exp011_{cat}_n*.npy"))[0]
        E = np.load(npy).astype(np.float32)
        E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
        meta = pd.read_parquet(META / f"meta_{cat}.parquet")
        yr = pd.to_datetime(meta["published"], errors="coerce", utc=True).dt.year.values.astype(float)
        cit = pd.to_numeric(meta["citation_count"], errors="coerce").fillna(0).values
        aid = meta["arxiv_id"].astype(str).map(lambda a: re.sub(r"v\d+$", "", a)).values
        idx_of = {a: i for i, a in enumerate(aid)}
        citpct = pd.Series(cit).groupby(pd.Series(yr)).rank(pct=True).values

        gold = {idx_of[a]: ("eq" if a in earth else "pd")
                for a in (set(earth) | set(popd)) if a in idx_of}
        bg = rng.choice(len(aid), size=min(1500, len(aid)), replace=False)
        qidx = sorted(set(gold) | set(bg.tolist()))
        lab = {i: gold.get(i, "bg") for i in qidx}

        for st in range(0, len(qidx), 256):
            chunk = qidx[st:st + 256]
            S = E[chunk] @ E.T                       # (c, N) cosine
            for j, qi in enumerate(chunk):
                sims = S[j].copy()
                sims[qi] = -1.0
                y0 = yr[qi]
                if not np.isfinite(y0):
                    continue
                after = yr > y0
                before = yr < y0
                sa, sb = sims[after], sims[before]
                top = lambda v, k: np.partition(v, -k)[-k:].mean() if v.size >= k else (v.mean() if v.size else 0.0)
                wake20 = top(sa, 20)
                wake20b = top(sb, 20)
                n_a = float((sa >= 0.5).sum()); n_b = float((sb >= 0.5).sum())
                foll2y = float(((yr > y0) & (yr <= y0 + 2) & (sims >= 0.5)).sum())
                pre2y = float(((yr < y0) & (yr >= y0 - 2) & (sims >= 0.5)).sum())
                allrows.append(dict(
                    topic=topic, lab=lab[qi], citpct=citpct[qi], year=y0,
                    wake20=wake20, excess20=wake20 - wake20b,
                    logratio05=np.log1p(n_a) - np.log1p(n_b),
                    foll2y=np.log1p(foll2y), growth2y=np.log1p(foll2y) - np.log1p(pre2y),
                    max_after=float(sa.max()) if sa.size else 0.0,
                    prior_gap=1.0 - (top(sb, 5) if sb.size else 0.0)))
        del E
        print(f"  {topic}: done")

    df = pd.DataFrame(allrows)
    # within (topic, year) rank-normalize each feature
    for f in FEATS:
        df[f"r_{f}"] = df.groupby(["topic", "year"])[f].rank(pct=True)
    g = df[df["lab"].isin(["eq", "pd"])].copy()
    g["y"] = (g["lab"] == "eq").astype(int)
    hi = g[g["citpct"] >= 0.90].copy()
    print(f"\n=== eq-vs-pd among top-10% impact (n={len(hi)}: {hi['y'].sum()}eq/{(hi['y']==0).sum()}pd) ===")
    print("  baseline to beat: after_density (pioneer_v3, 15k anchors) AUC=0.758\n")
    print("  single engineered features (full-corpus, citation-free):")
    for f in FEATS:
        v = hi[f"r_{f}"].fillna(0.5)
        print(f"    {f:12s} AUC={roc_auc_score(hi['y'], v):.3f}")
    # best small blends, leave-one-topic-out per-fold avg
    print("\n  blends (leave-one-topic-out, per-fold weighted AUC):")
    for name, fl in [("wake20+excess20", ["r_wake20", "r_excess20"]),
                     ("wake20+growth2y", ["r_wake20", "r_growth2y"]),
                     ("all7", [f"r_{f}" for f in FEATS])]:
        pf = []
        for t in hi["topic"].unique():
            tr, te = hi[hi["topic"] != t], hi[hi["topic"] == t]
            if tr["y"].nunique() < 2 or te["y"].nunique() < 2:
                continue
            med = tr[fl].median()
            m = LogisticRegression(C=1.0, max_iter=3000).fit(tr[fl].fillna(med), tr["y"])
            pf.append((roc_auc_score(te["y"], m.predict_proba(te[fl].fillna(med))[:, 1]), len(te)))
        print(f"    {name:18s} AUC={np.average([a for a,_ in pf], weights=[n for _,n in pf]):.3f}")
    print("\n  per-topic best single (wake20):")
    for t in sorted(hi["topic"].unique()):
        s = hi[hi["topic"] == t]
        if s["y"].nunique() < 2:
            continue
        print(f"    {t:7s} wake20 AUC={roc_auc_score(s['y'], s['r_wake20'].fillna(.5)):.3f} (n={len(s)})")
    df.to_parquet(Path(__file__).resolve().parent / "wake_features.parquet")


if __name__ == "__main__":
    main()
