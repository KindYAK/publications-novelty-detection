#!/usr/bin/env python3
"""exp013 — does the forward result hold at FULL SCALE and BY TOPIC (not just the 5,234
feature-complete ACL subset)?

Part A — arXiv 442K, BY CATEGORY (cs.CL/CV/LG/AI): publication-day baselines + the one
  publication-day-SAFE structural feature (prior_nov = novelty vs PRIOR papers only).
  (frac_after / after_* are retrospective — they peek at future neighbors — so they are
  EXCLUDED from a forward/pub-day test; they belong to the backward track.)
Part B — full ACL 71K vs the 5,234 subset: run the SAME cheap baselines on both to show the
  subset is REPRESENTATIVE (not a cherry-picked easy slice).

Target everywhere: top-20% most-cited within publication-year cohort. Metric: LOYO OOF AUC.
NOTE: TF-IDF/SVD vocabulary is fit unsupervised on the whole split — a mild leak that, if
anything, INFLATES the lexical baseline (conservative for our "we only tie it" claim).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

E = Path(__file__).resolve().parent.parent
EXP11 = E / "exp011_arxiv_seismo"
CATS = ["cs_CL", "cs_CV", "cs_LG", "cs_AI"]


def loyo_auc(sub, X, ycol):
    y = sub[ycol].values.astype(int)
    yrs = sub["yr"].values
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    pred = np.full(len(sub), np.nan)
    for h in np.unique(yrs):
        tr, te = yrs != h, yrs == h
        if y[tr].sum() < 20 or te.sum() < 50 or y[te].sum() < 5:
            continue
        m = LogisticRegression(C=0.5, max_iter=2000).fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
    ok = ~np.isnan(pred)
    return roc_auc_score(y[ok], pred[ok]) if ok.sum() > 50 else float("nan")


def tfidf_svd(texts, k=150, mf=20000):
    X = TfidfVectorizer(max_features=mf, stop_words="english", ngram_range=(1, 2)).fit_transform(texts)
    return TruncatedSVD(n_components=min(k, X.shape[1] - 1), random_state=0).fit_transform(X)


def part_a():
    print("=" * 72)
    print("PART A — arXiv 442K forward (top-20% cited within year), BY CATEGORY")
    print("=" * 72)
    arx = pd.read_parquet(E.parent / "data/processed/v3/dataset_v3.parquet")[["arxiv_id", "abstract"]]
    amap = dict(zip(arx["arxiv_id"].astype(str), arx["abstract"].fillna("")))
    print(f"{'category':10s} {'n':>7s} {'meta-lite':>10s} {'TF-IDF':>8s} {'prior_nov':>10s}")
    pooled = []
    for cat in CATS:
        f = EXP11 / f"pioneer_{cat}_v3.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f).copy()
        d["citation_count"] = pd.to_numeric(d["citation_count"], errors="coerce").fillna(0)
        d = d[(d["yr"] >= 2013) & (d["yr"] <= 2022)].copy()
        d["abs"] = d["arxiv_id"].astype(str).map(amap).fillna("")
        d = d[d["abs"].str.len() > 20].reset_index(drop=True)
        d["top20"] = (d.groupby("yr")["citation_count"].rank(pct=True) >= 0.80).astype(int)
        d["abs_len"] = d["abs"].str.len()
        meta = d[["abs_len"]].values.astype(float)
        a_meta = loyo_auc(d, meta, "top20")
        a_tf = loyo_auc(d, tfidf_svd(d["abs"].tolist()), "top20")
        a_pn = loyo_auc(d, d["prior_nov"].values.astype(float), "top20")
        print(f"{cat:10s} {len(d):>7d} {a_meta:>10.3f} {a_tf:>8.3f} {a_pn:>10.3f}")
        pooled.append(d[["yr", "citation_count", "top20", "abs", "abs_len", "prior_nov"]])
    dp = pd.concat(pooled, ignore_index=True)
    a_meta = loyo_auc(dp, dp[["abs_len"]].values.astype(float), "top20")
    a_tf = loyo_auc(dp, tfidf_svd(dp["abs"].tolist(), mf=30000), "top20")
    a_pn = loyo_auc(dp, dp["prior_nov"].values.astype(float), "top20")
    print(f"{'POOLED':10s} {len(dp):>7d} {a_meta:>10.3f} {a_tf:>8.3f} {a_pn:>10.3f}")
    print("\n  meta-lite = abstract length only (no venue/refs in arXiv dump).")
    print("  prior_nov = novelty vs prior papers (pub-day-safe). novelty ~chance for impact.\n")


def part_b():
    print("=" * 72)
    print("PART B — full ACL 71K vs 5,234 subset (same baselines → is the subset representative?)")
    print("=" * 72)
    acl = pd.read_parquet(E.parent / "data/processed/v3/acl_all.parquet")
    acl["citation_count"] = pd.to_numeric(acl["citation_count"], errors="coerce").fillna(0)
    acl = acl[(acl["year"] >= 2019) & (acl["year"] <= 2022)].copy()
    acl = acl[acl["abstract"].fillna("").str.len() > 20].rename(columns={"year": "yr"}).reset_index(drop=True)
    acl["top20"] = (acl.groupby("yr")["citation_count"].rank(pct=True) >= 0.80).astype(int)
    acl["abs_len"] = acl["abstract"].str.len()
    acl["title_len"] = acl["title"].fillna("").str.len()
    acl["has_venue"] = acl["venue"].notna().astype(int)
    txt = (acl["title"].fillna("") + ". " + acl["abstract"].fillna("")).tolist()

    # subset ids (papers with idea-lists = the feature-complete set used in forward_benchmark)
    sys.path.insert(0, str(E / "exp005_summary_anomaly"))
    import build_ladder  # noqa: E402
    im = build_ladder.load_idealists(build_ladder.IDEA_SOURCES["novelty"])
    sub_ids = set(map(str, im.keys()))
    acl["in_subset"] = acl["acl_id"].astype(str).isin(sub_ids)

    TF = tfidf_svd(txt, mf=20000)
    META = acl[["abs_len", "title_len", "has_venue"]].values.astype(float)
    print(f"{'slice':22s} {'n':>6s} {'meta-lite':>10s} {'TF-IDF':>8s}")
    for lbl, mask in [("FULL 71K (2019-22)", np.ones(len(acl), bool)),
                      ("feature-complete subset", acl["in_subset"].values)]:
        sub = acl[mask].reset_index(drop=True)
        am = loyo_auc(sub, META[mask], "top20")
        at = loyo_auc(sub, TF[mask], "top20")
        print(f"{lbl:22s} {len(sub):>6d} {am:>10.3f} {at:>8.3f}")
    print(f"\n  (reference: on the subset, forward_benchmark gave metadata-GBM 0.712, TF-IDF 0.713,")
    print(f"   our full stack 0.721. If FULL-71K baselines are similar, the subset is representative.)\n")


if __name__ == "__main__":
    part_a()
    part_b()
