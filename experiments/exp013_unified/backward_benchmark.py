#!/usr/bin/env python3
"""exp013 — BACKWARD track benchmark: retrospectively identify field-defining papers,
vs baselines, validated against the blind multi-agent expert buckets (exp012).

No standard benchmark exists for "find the seminal papers" (per scientometrics lit); the
de-facto method is recall@k against an expert/award list (Mariani et al., APS Milestones).
The CD/disruption index needs the citation GRAPH (who-cites-whom), which we do not have, so
our structural originator is a graph-free analogue.

Baselines (computable from counts + embeddings + dates):
  raw_cit        within-year citation percentile (age-controlled popularity)
  cit_per_year   citations / years-since-publication, then within-year pct
  pioneer        frac_after (fraction of kNN neighbors published after), within-year pct
Our methods:
  originator     LOYO structural blend (pioneer + region-citedness + opened-ground + tight-family); NO citations
  combined       LOYO [structural + own citation]

Metrics:
  (1) recall@top-k of the 114 blind expert earth-quakers under each score
  (2) DISRUPTION SEPARATION: within the top-5% most-cited papers, AUC of each score
      discriminating expert-nominated (field-definer) vs not (popular-but-not-nominated).
      Citations cannot separate here (all are high-cited); structure should.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

EXP11 = Path(__file__).resolve().parent.parent / "exp011_arxiv_seismo"
EXP12 = Path(__file__).resolve().parent.parent / "exp012_citation_allowed"
CATS = ["cs_CL", "cs_CV", "cs_LG", "cs_AI"]
# full structural blend: uses neighbor/follower CITEDNESS (nbr_*, after_cit) — i.e. no OWN
# citations, but not citation-free.
STRUCT = ["frac_after", "nbr_mean", "nbr_p90", "nbr_max", "prior_nov", "after_density", "after_cit", "n_before"]
# strictly citation-free: temporal + embedding-geometry only, ZERO citation counts anywhere.
STRUCT_PURE = ["frac_after", "prior_nov", "after_density", "n_before"]


def norm(a):
    return re.sub(r"v\d+$", "", str(a).strip())


def loyo(d, feats, target):
    rf = []
    for c in feats:
        d[f"r_{c}"] = d.groupby("yr")[c].rank(pct=True)
        rf.append(f"r_{c}")
    pred = pd.Series(np.nan, index=d.index)
    for h in sorted(d["yr"].unique()):
        tr, te = d[d["yr"] != h], d[d["yr"] == h]
        if tr[target].sum() < 10 or len(te) < 30:
            continue
        med = tr[rf].median()
        m = LogisticRegression(C=1.0, max_iter=3000).fit(tr[rf].fillna(med), tr[target])
        pred.loc[te.index] = m.predict_proba(te[rf].fillna(med))[:, 1]
    return pred


def loyo_mat_arr(y, yrs, M, target_min=20):
    """LOYO out-of-fold logistic on a dense feature MATRIX (for the content classifier)."""
    med = np.nanmedian(M, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    M = np.where(np.isnan(M), med, M)
    pred = np.full(len(y), np.nan)
    for h in np.unique(yrs):
        tr, te = yrs != h, yrs == h
        if y[tr].sum() < target_min or te.sum() < 50 or y[te].sum() < 3:
            continue
        m = LogisticRegression(C=0.5, max_iter=1000).fit(M[tr], y[tr])
        pred[te] = m.predict_proba(M[te])[:, 1]
    return pred


def tfidf_svd(texts, k=120, mf=15000):
    X = TfidfVectorizer(max_features=mf, stop_words="english", ngram_range=(1, 2)).fit_transform(texts)
    return TruncatedSVD(n_components=min(k, X.shape[1] - 1), random_state=0).fit_transform(X)


def build():
    # external fields for the dumb / standard baselines (abstract length, influential cites)
    arx = pd.read_parquet(EXP11.parent.parent / "data/processed/v3/dataset_v3.parquet")[
        ["arxiv_id", "abstract", "influential_citation_count"]]
    arx["arxiv_id"] = arx["arxiv_id"].astype(str)
    abs_len = dict(zip(arx["arxiv_id"], arx["abstract"].fillna("").str.len()))
    abs_text = dict(zip(arx["arxiv_id"], arx["abstract"].fillna("")))
    infl = dict(zip(arx["arxiv_id"], pd.to_numeric(arx["influential_citation_count"], errors="coerce").fillna(0)))
    rng = np.random.RandomState(0)
    frames = []
    for cat in CATS:
        f = EXP11 / f"pioneer_{cat}_v3.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f).dropna(subset=["frac_after"]).copy()
        d["citation_count"] = pd.to_numeric(d["citation_count"], errors="coerce").fillna(0)
        d["age"] = (2026 - d["yr"]).clip(lower=1)
        d["cit"] = d.groupby("yr")["citation_count"].rank(pct=True)
        d["cit_per_year_raw"] = d["citation_count"] / d["age"]
        d["cpy"] = d.groupby("yr")["cit_per_year_raw"].rank(pct=True)
        d["pioneer"] = d.groupby("yr")["frac_after"].rank(pct=True)
        # dumb / standard baselines that are NOT our structural family:
        d["random"] = rng.rand(len(d))                                   # chance floor
        d["al_raw"] = d["arxiv_id"].astype(str).map(abs_len)
        d["abs_len"] = d.groupby("yr")["al_raw"].rank(pct=True)           # abstract length pct (dumb)
        d["ic_raw"] = d["arxiv_id"].astype(str).map(infl)
        d["infl"] = d.groupby("yr")["ic_raw"].rank(pct=True)             # SS influential cites (standard)
        d["good"] = (d["cit"] >= 0.90).astype(int)
        d["giant"] = (d["cit"] >= 0.99).astype(int)
        # Vital-esque content classifier (NOT ours): TF-IDF+SVD(abstract) -> predict top-10%
        # cited, LOYO out-of-fold. Citation-free at INFERENCE (text only); learns from citations.
        d["abs"] = d["arxiv_id"].astype(str).map(abs_text).fillna("")
        m = d["abs"].str.len() > 20
        d["content"] = np.nan
        if m.sum() > 500:
            idx = d.index[m]
            sv = tfidf_svd(d.loc[idx, "abs"].tolist())
            d.loc[idx, "content"] = loyo_mat_arr(
                d.loc[idx, "good"].values.astype(int), d.loc[idx, "yr"].values, sv)
        d["content"] = d.groupby("yr")["content"].rank(pct=True)
        d["originator"] = loyo(d.copy(), STRUCT, "good")
        d["orig_pure"] = loyo(d.copy(), STRUCT_PURE, "good")
        d["combined"] = loyo(d.copy(), STRUCT + ["cit"], "giant")
        for s in ["originator", "orig_pure", "combined"]:
            d[s] = d.groupby("yr")[s].rank(pct=True)
        d["aidn"] = d["aid"].map(norm)
        frames.append(d[["aidn", "yr", "cit", "cpy", "pioneer", "random", "abs_len", "infl",
                          "content", "orig_pure", "originator", "combined", "citation_count"]])
    return pd.concat(frames, ignore_index=True).drop_duplicates("aidn")


def main():
    lut = build().set_index("aidn")
    buckets = json.loads((EXP12 / "expert_buckets.json").read_text())
    expert_ids = set()
    for cat, papers in buckets.items():
        if cat.startswith("_"):
            continue
        for aid, *_ in papers:
            if aid != "?":
                expert_ids.add(norm(aid))
    found = [a for a in expert_ids if a in lut.index]
    print(f"lookup {len(lut)} papers; expert earth-quakers found {len(found)}/{len(expert_ids)}\n")

    ROWS = [("random", "random [DUMB, not ours]"),
            ("abs_len", "abstract length [DUMB, not ours]"),
            ("content", "TF-IDF+clf content [Vital-esque, not ours]"),
            ("infl", "influential cites [STD citation BL]"),
            ("cit", "raw citations [STD citation BL]"),
            ("cpy", "citations/year [STD citation BL]"),
            ("pioneer", "pioneer frac_after [naive ablation of ours]"),
            ("orig_pure", "originator PURE, zero citations [OURS]"),
            ("originator", "originator, no OWN cit (uses nbr citedness) [OURS]"),
            ("combined", "combined [OURS]")]
    fr = lut.loc[found]
    print("(1) RECALL@k of the blind expert earth-quakers (within-year percentile of each score):")
    print(f"  {'score':50s} {'med pct':>8s} {'top-10%':>8s} {'top-5%':>7s} {'top-1%':>7s}")
    for s, lbl in ROWS:
        v = fr[s]
        print(f"  {lbl:50s} {v.median():>8.0%} {(v>=0.90).mean():>8.0%} {(v>=0.95).mean():>7.0%} {(v>=0.99).mean():>7.0%}")

    print("\n(2) DISRUPTION SEPARATION — within top-5% most-cited, AUC(score ranks expert-nominated > not):")
    top = lut[lut["cit"] >= 0.95].copy()
    top["lbl"] = top.index.isin(found).astype(int)
    print(f"  among {len(top)} top-5%-cited papers, {top['lbl'].sum()} are expert-nominated")
    for s, lbl in ROWS:
        try:
            auc = roc_auc_score(top["lbl"], top[s].fillna(top[s].median()))
        except ValueError:
            auc = float("nan")
        print(f"    {lbl:50s} AUC={auc:.3f}")

    print("\n(3) DOES originator+citations (combined) BEAT raw citations? (paired, on the 97 experts)")
    c, k = fr["combined"], fr["cit"]
    print(f"    raw citations:    median pct={k.median():.1%}  top-1% recall={(k>=0.99).mean():.0%}")
    print(f"    combined (ours):  median pct={c.median():.1%}  top-1% recall={(c>=0.99).mean():.0%}")
    print(f"    combined ranks the expert paper HIGHER than raw citations in "
          f"{(c>k).mean():.0%} of cases, LOWER in {(c<k).mean():.0%}")
    delta = c.mean() - k.mean()
    print(f"    mean within-year pct: combined {c.mean():.3f} vs citations {k.mean():.3f} "
          f"(Δ={delta:+.3f}) -> {'combined better' if delta>0.003 else 'citations better' if delta<-0.003 else 'TIE'}")
    print("    NOTE: experts nominated the mega-cited, so raw citations are near-saturated; the")
    print("    combined score TRADES recall for demoting popular-derivative tools (the 2x2 in exp012).")


if __name__ == "__main__":
    main()
