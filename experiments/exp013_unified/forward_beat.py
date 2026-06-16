#!/usr/bin/env python3
"""exp013 — can we actually BEAT TF-IDF on the forward (pub-day) task?

TF-IDF is hard to beat with content because pub-day impact ≈ topic-fashion + venue/team prestige +
time, and bag-of-words captures topic-fashion. So the way to beat it is to add signal TF-IDF lacks:
  (1) VENUE PRESTIGE — each venue's historical within-year citation percentile, computed from PRIOR
      years only (leakage-free). The strongest cheap pub-day signal that is not lexical.
  (2) our rhetoric/semantic STACK (claim_strength etc.).
  (3) the union: TF-IDF ⊕ stack ⊕ venue — a strict SUPERSET of Vital's feature, so it should win.
This is an honest "we beat the baseline because our model contains it plus more." It does NOT make
novelty predict impact — the gain is prestige + rhetoric, reported as such.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

E = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(E / "exp013_unified"))
import forward_benchmark as fb  # noqa: E402  (reuses build, STACK, RANKABLE, YEARS, loyo_auc)


def norm_venue(v):
    """ACL venue strings are year-stamped proceedings titles; strip year/volume/braces to a
    stable SERIES key (e.g. all 'EMNLP 20xx' collapse to one venue) so prior-year prestige works."""
    if not isinstance(v, str):
        return None
    s = re.sub(r"\{([^}]*)\}", r"\1", v)              # {EMNLP} -> EMNLP
    s = re.sub(r"\b(19|20)\d{2}\b", " ", s)            # drop years
    s = re.sub(r"\b\d+\s*(st|nd|rd|th)\b", " ", s, flags=re.I)
    s = re.sub(r"\bvolume\s*\w+\b", " ", s, flags=re.I)
    s = re.sub(r"\([^)]*\)", " ", s)                   # drop parentheticals
    s = re.sub(r"[^a-zA-Z ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s or None


def venue_prestige(df):
    """Prior-years-only mean within-year citation percentile of each paper's venue (leakage-free)."""
    acl = pd.read_parquet(E.parent / "data/processed/v3/acl_all.parquet")[["acl_id", "venue", "year", "citation_count"]]
    acl["citation_count"] = pd.to_numeric(acl["citation_count"], errors="coerce").fillna(0)
    acl["year"] = acl["year"].astype(int)
    acl["vkey"] = acl["venue"].map(norm_venue)
    acl["cp"] = acl.groupby("year")["citation_count"].rank(pct=True)
    vy = acl.dropna(subset=["vkey"]).groupby(["vkey", "year"]).agg(s=("cp", "sum"), n=("cp", "size")).reset_index()
    vy = vy.sort_values(["vkey", "year"])
    vy["cs"] = vy.groupby("vkey")["s"].cumsum() - vy["s"]
    vy["cn"] = vy.groupby("vkey")["n"].cumsum() - vy["n"]
    vy["prior_mean"] = vy["cs"] / vy["cn"].replace(0, np.nan)
    prest = {(r.vkey, int(r.year)): r.prior_mean for r in vy.itertuples()}
    vmap = dict(zip(acl["acl_id"].astype(str), acl["vkey"]))
    ven = df["paper_id"].astype(str).map(vmap)
    return np.array([prest.get((v, int(y)), np.nan) for v, y in zip(ven, df["year"])], dtype=float)


def main():
    df = fb.build().reset_index(drop=True)
    df["cp"] = df.groupby("year")["citation_count"].rank(pct=True)
    df["top20"] = (df["cp"] >= 0.80).astype(int)
    df["top10"] = (df["cp"] >= 0.90).astype(int)
    mask = df["year"].isin(fb.YEARS).values

    # TF-IDF + SVD (Vital baseline)
    acl = pd.read_parquet(E.parent / "data/processed/v3/acl_all.parquet")[["acl_id", "abstract"]]
    amap = dict(zip(acl["acl_id"].astype(str), acl["abstract"].fillna("")))
    txt = [str(t) + ". " + amap.get(str(p), "") for t, p in zip(df["title"], df["paper_id"])]
    Xtf = TfidfVectorizer(max_features=20000, stop_words="english", ngram_range=(1, 2)).fit_transform(txt)
    TF = TruncatedSVD(n_components=300, random_state=0).fit_transform(Xtf)

    # named stack matrix (rank-normed within year), venue prestige
    ds = fb.rank_norm(df.copy(), [c for c in fb.STACK if c in fb.RANKABLE])
    STACKM = ds[fb.STACK].astype(float).values
    VEN = venue_prestige(df)
    df["venue_prestige"] = VEN
    vp = np.where(np.isnan(VEN), np.nanmedian(VEN), VEN).reshape(-1, 1)

    # author track record (leakage-free prior citations) from fetch_authors.py
    ap_path = E / "exp013_unified/author_prestige.parquet"
    acols = ["auth_max_prior_cit", "auth_sum_prior_cit", "auth_mean_prior_cit"]
    AUTH = np.full((len(df), 3), np.nan)
    if ap_path.exists():
        apm = pd.read_parquet(ap_path).drop_duplicates("paper_id").set_index("paper_id")
        AUTH = np.array([[apm.loc[p, c] for c in acols] if p in apm.index else [np.nan] * 3
                         for p in df["paper_id"].astype(str)], dtype=float)
        AUTH = np.log1p(AUTH)
    acov = np.isfinite(AUTH[:, 0]).mean()
    amed = np.where(np.isnan(np.nanmedian(AUTH, axis=0)), 0.0, np.nanmedian(AUTH, axis=0))
    AUTH = np.where(np.isnan(AUTH), amed, AUTH)

    cov = np.isfinite(VEN).mean()
    print(f"n(2019-22)={mask.sum()}; venue cov {cov:.0%}; author cov {acov:.0%}; "
          f"corr(venue,top20)={spearmanr(vp[mask, 0], df['top20'].values[mask])[0]:+.3f}; "
          f"corr(auth_max,top20)={spearmanr(AUTH[mask, 0], df['top20'].values[mask])[0]:+.3f}\n")
    print(f"{'model':44s} {'AUC(lr)':>8s} {'AUC(gbm)':>9s} {'best':>6s}")
    print("-" * 70)

    def run(name, M):
        a_lr, _ = fb.loyo_auc(df, M[mask], "top20", "lr", rank=False)
        a_gb, _ = fb.loyo_auc(df, M[mask], "top20", "gbm", rank=False)
        print(f"{name:44s} {a_lr:>8.3f} {a_gb:>9.3f} {max(a_lr, a_gb):>6.3f}")

    print("BASELINE / components:")
    run("Vital TF-IDF+SVD (baseline)", TF)
    run("venue prestige alone", vp)
    run("author prior-cit alone", AUTH)
    run("our stack alone (M2b)", STACKM)
    print("\nCOMBINATIONS:")
    run("stack ⊕ venue (ours, no TF-IDF)", np.hstack([STACKM, vp]))
    run("stack ⊕ venue ⊕ author [OURS-ONLY]", np.hstack([STACKM, vp, AUTH]))
    run("TF-IDF ⊕ stack ⊕ venue", np.hstack([TF, STACKM, vp]))
    run("TF-IDF ⊕ stack ⊕ venue ⊕ author [MAX]", np.hstack([TF, STACKM, vp, AUTH]))


if __name__ == "__main__":
    main()
