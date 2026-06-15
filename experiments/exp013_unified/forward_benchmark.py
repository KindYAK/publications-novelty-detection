#!/usr/bin/env python3
"""exp013 — FORWARD track benchmark: predict high citation impact from the paper at
PUBLICATION TIME (no future citations), vs faithful published baselines.

Task (standard, per Vital/Thelwall 2024): binary "top-20% most cited within publication-year
cohort"; metric = AUC-ROC (also top-10% AUC + within-year Spearman of the predicted score).
Corpus: ACL embedding-topic papers, mature years 2019-2022 (judge-covered), LOYO out-of-fold.

Baselines (reproduced on OUR data, since published absolute numbers are corpus-specific):
  B0 random                         -> AUC 0.5
  B1 metadata-GBM                   length, n_refs, n_authors, venue flags  (Ruan/Hu family)
  B2 embedding+clf (Vital 2024)     pooled idea embedding (1536-d) -> logistic + GBM
  B3 TF-IDF+SVD+clf (Vital 2024)    the "deceptively strong" baseline
Our methods (all publication-day, NO citations):
  M1 geometry only                  the exp001-style novelty scores
  M2 full stack (pub-day)           geometry + LLM judges + claims + facets + lead/flow + meta
Plus an upper-reference tier WITH early citations (t2) to show the value of time.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

E = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(E / "exp009_stack"))
sys.path.insert(0, str(E / "exp005_summary_anomaly"))
from detectors2 import build  # noqa: E402
from stack import rank_norm   # noqa: E402
import build_ladder           # noqa: E402

YEARS = [2019, 2020, 2021, 2022]
GEO = ["ref_pipeline", "ideas6_mean", "summary", "abstract_knn", "chunked_mean"]
JUDGE = ["rag_mini", "rag_qwen35_9b", "rag_gemma4_e4b"]
CLAIM = ["claim_strength", "hedging"]
FACET = ["nov_problem", "nov_method", "nov_mechanism", "recomb_atypicality"]
META = ["fulltext_chars", "title_len", "n_refs", "n_authors", "is_workshop", "is_sharedtask"]
FLOW = ["lead_years", "flow_speed"]
STACK = GEO + JUDGE + CLAIM + FACET + META + FLOW
RANKABLE = set(GEO + JUDGE + CLAIM + FACET + FLOW + ["fulltext_chars", "title_len", "n_refs", "n_authors"])


def loyo_auc(df, Xcols_or_mat, target, kind="lr", rank=True):
    sub = df[df["year"].isin(YEARS)].copy()
    if isinstance(Xcols_or_mat, list):
        if rank:
            sub = rank_norm(sub, [c for c in Xcols_or_mat if c in RANKABLE])
        getX = lambda d: d[Xcols_or_mat].values.astype(float)
    else:
        sub = sub.reset_index(drop=True)
        M = Xcols_or_mat
        getX = None
    pred = np.full(len(sub), np.nan)
    idx = sub.index.values if getX else np.arange(len(sub))
    yrs = sub["year"].values
    for hold in YEARS:
        tr_m, te_m = yrs != hold, yrs == hold
        if getX:
            Xtr, Xte = getX(sub[tr_m]), getX(sub[te_m])
        else:
            Xtr, Xte = M[tr_m], M[te_m]
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isnan(med), 0, med)
        Xtr = np.where(np.isnan(Xtr), med, Xtr)
        Xte = np.where(np.isnan(Xte), med, Xte)
        ytr = sub[target].values[tr_m]
        if kind == "gbm":
            m = HistGradientBoostingClassifier(max_depth=3, max_iter=300, learning_rate=0.05, random_state=0)
        else:
            m = LogisticRegression(C=0.5, max_iter=3000)
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        loc = np.where(te_m)[0]
        pred[loc] = p
    y = sub[target].values
    auc = roc_auc_score(y, pred)
    rho = spearmanr(pred, np.log1p(sub["citation_count"].values))[0]
    return auc, rho


def main():
    df = build().reset_index(drop=True)
    df["cp"] = df.groupby("year")["citation_count"].rank(pct=True)
    df["top20"] = (df["cp"] >= 0.80).astype(int)
    df["top10"] = (df["cp"] >= 0.90).astype(int)

    # pooled idea embedding (Vital-style raw-embedding baseline)
    im = build_ladder.load_idealists(build_ladder.IDEA_SOURCES["novelty"])
    order = [p for p in df["paper_id"] if p in im]
    ie, ip = build_ladder.embed_all_ideas(im, order, "novelty")
    pe, pids = build_ladder.pool_paper_embeddings(ie, ip, order, how="mean")
    emap = {p: pe[i] for i, p in enumerate(pids)}
    EMB = np.vstack([emap.get(p, np.full(pe.shape[1], np.nan)) for p in df["paper_id"]])

    # TF-IDF + SVD on title (+ abstract if available)
    acl = pd.read_parquet(E.parent / "data/processed/v3/acl_all.parquet")[["acl_id", "abstract"]]
    amap = dict(zip(acl["acl_id"].astype(str), acl["abstract"].fillna("")))
    txt = [(str(t) + ". " + amap.get(str(p), "")) for t, p in zip(df["title"], df["paper_id"])]
    tfidf = TfidfVectorizer(max_features=20000, stop_words="english", ngram_range=(1, 2))
    Xtf = tfidf.fit_transform(txt)
    TF = TruncatedSVD(n_components=300, random_state=0).fit_transform(Xtf)

    print(f"papers (2019-2022): {df['year'].isin(YEARS).sum()}; "
          f"top20 base={df[df.year.isin(YEARS)].top20.mean():.0%}\n")
    print(f"{'method':32s} {'AUC top20':>10s} {'AUC top10':>10s} {'Spearman':>9s}")
    print("-" * 64)

    def row(name, X, kind="lr", rank=True, tgt="top20"):
        a20, rho = loyo_auc(df, X, "top20", kind, rank)
        a10, _ = loyo_auc(df, X, "top10", kind, rank)
        print(f"{name:32s} {a20:>10.3f} {a10:>10.3f} {rho:>9.3f}")

    print("BASELINES (publication-day):")
    row("B1 metadata-GBM", META, "gbm")
    row("B2 embedding+logistic [Vital24]", EMB_sub(df, EMB), "lr", rank=False)
    row("B2 embedding+GBM   [Vital24]", EMB_sub(df, EMB), "gbm", rank=False)
    row("B3 tfidf+SVD+logistic [Vital24]", TF_sub(df, TF), "lr", rank=False)
    print("\nOUR METHODS (publication-day, NO citations):")
    row("M1 geometry only", GEO, "lr")
    row("M2a stack content-only (no meta)", GEO + JUDGE + CLAIM + FACET + FLOW, "gbm")
    row("M2b full stack + meta", STACK, "gbm")
    print("\nUPPER REFERENCE (adds early citations, not publication-day):")
    row("M3 full stack + early cit (t2)", STACK + ["c0", "c1", "c2"], "gbm")


def EMB_sub(df, EMB):
    return EMB[df["year"].isin(YEARS).values]


def TF_sub(df, TF):
    return TF[df["year"].isin(YEARS).values]


if __name__ == "__main__":
    main()
