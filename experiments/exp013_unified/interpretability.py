#!/usr/bin/env python3
"""exp013 — earn the "more interpretable than Vital" claim with evidence.

Vital & Thelwall predict from a 1536-d embedding (or a 300-d TF-IDF SVD) → the model's inputs
are anonymous latent dimensions; you cannot say WHY a paper scored high. Our stack predicts from
NAMED features. This script fits the same forward task with a standardized logistic model and
prints (a) the signed weight of every named feature, and (b) a per-paper decomposition of one
prediction into its named contributions — the thing an embedding model structurally cannot do.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

E = Path(__file__).resolve().parent
sys.path.insert(0, str(E))
import forward_benchmark as fb  # noqa: E402

PRETTY = {"claim_strength": "novelty-claim strength", "hedging": "hedging",
          "rag_mini": "LLM judge (mini)", "rag_qwen35_9b": "LLM judge (qwen)",
          "rag_gemma4_e4b": "LLM judge (gemma)", "nov_problem": "novel problem",
          "nov_method": "novel method", "nov_mechanism": "novel mechanism",
          "recomb_atypicality": "atypical recombination", "lead_years": "lead years (ahead of trend)",
          "flow_speed": "idea-flow speed", "is_workshop": "workshop venue", "is_sharedtask": "shared task",
          "n_refs": "# references", "n_authors": "# authors", "fulltext_chars": "paper length",
          "title_len": "title length", "ref_pipeline": "geom: ref-pipeline",
          "ideas6_mean": "geom: idea distance", "summary": "geom: summary distance",
          "abstract_knn": "geom: abstract kNN", "chunked_mean": "geom: chunk distance"}


def main():
    df = fb.build().reset_index(drop=True)
    df["cp"] = df.groupby("year")["citation_count"].rank(pct=True)
    df["top20"] = (df["cp"] >= 0.80).astype(int)
    sub = df[df["year"].isin(fb.YEARS)].copy()
    feats = list(fb.STACK)
    sub = fb.rank_norm(sub, [c for c in feats if c in fb.RANKABLE])
    X = sub[feats].astype(float).values
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    m = LogisticRegression(C=0.5, max_iter=3000).fit(Xs, sub["top20"].values)
    p = m.predict_proba(Xs)[:, 1]
    auc = roc_auc_score(sub["top20"].values, p)
    coef = m.coef_[0]

    print(f"Interpretable forward stack — standardized logistic, n={len(sub)}, in-sample AUC {auc:.3f}")
    print("Every input is a NAMED quantity; the model is a weighted sum of them:\n")
    print(f"  {'named feature':30s} {'weight':>8s}")
    for i in np.argsort(-np.abs(coef)):
        print(f"  {PRETTY.get(feats[i], feats[i]):30s} {coef[i]:>+8.3f}")

    print("\nPer-paper attribution (what an embedding model CANNOT produce) —")
    for j in [int(np.argmax(p)), int(np.argsort(-p)[5])]:
        contrib = coef * Xs[j]
        print(f"\n  '{str(sub.iloc[j]['title'])[:62]}'  (pred top-20% prob {p[j]:.2f})")
        for i in np.argsort(-np.abs(contrib))[:6]:
            arrow = "↑" if contrib[i] > 0 else "↓"
            print(f"     {arrow} {PRETTY.get(feats[i], feats[i]):28s} {contrib[i]:+.2f}")


if __name__ == "__main__":
    main()
