#!/usr/bin/env python3
"""Can we reach P>=90% for GOLD (top-cited) at SUBMISSION (publication-day, no future citations)?

Uses the best pub-day model (TF-IDF + stack + venue prestige + author track record), strictly
causal expanding-window OOF, and reads off the precision-recall operating points: at what
top-k flag does precision hit 90%, and what recall remains. Also tests author-prestige alone
(the preferential-attachment tail — papers by already-famous authors almost always get cited).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

E = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(E / "exp013_unified"))
import forward_benchmark as fb       # noqa: E402
import forward_beat as fbe           # noqa: E402  (venue_prestige)

df = fb.build().reset_index(drop=True)
df["cp"] = df.groupby("year")["citation_count"].rank(pct=True)
df["top10"] = (df["cp"] >= 0.90).astype(int)
df["top20"] = (df["cp"] >= 0.80).astype(int)

ds = fb.rank_norm(df.copy(), [c for c in fb.STACK if c in fb.RANKABLE])
STACKM = ds[fb.STACK].astype(float).values
VEN = fbe.venue_prestige(df)
vp = np.where(np.isnan(VEN), np.nanmedian(VEN), VEN).reshape(-1, 1)
apm = pd.read_parquet(E / "exp013_unified/author_prestige.parquet").drop_duplicates("paper_id").set_index("paper_id")
acols = ["auth_max_prior_cit", "auth_sum_prior_cit", "auth_mean_prior_cit"]
AUTH = np.array([[apm.loc[p, c] for c in acols] if p in apm.index else [np.nan] * 3
                 for p in df["paper_id"].astype(str)], dtype=float)
AUTH = np.log1p(AUTH)
amed = np.where(np.isnan(np.nanmedian(AUTH, axis=0)), 0.0, np.nanmedian(AUTH, axis=0))
AUTH = np.where(np.isnan(AUTH), amed, AUTH)

acl = pd.read_parquet(E.parent / "data/processed/v3/acl_all.parquet")[["acl_id", "abstract"]]
amap = dict(zip(acl["acl_id"].astype(str), acl["abstract"].fillna("")))
txt = [str(t) + ". " + amap.get(str(p), "") for t, p in zip(df["title"], df["paper_id"])]
TF = TruncatedSVD(300, random_state=0).fit_transform(
    TfidfVectorizer(max_features=20000, stop_words="english", ngram_range=(1, 2)).fit_transform(txt))
FULL = np.hstack([TF, STACKM, vp, AUTH])


def oof(X, target):
    yrs, y = df["year"].values, df[target].values
    pred = np.full(len(df), np.nan)
    for Y in fb.YEARS:
        te, tr = yrs == Y, yrs < Y      # strictly causal expanding window
        if tr.sum() < 150 or te.sum() < 30 or y[tr].sum() < 15:
            continue
        med = np.where(np.isnan(np.nanmedian(X[tr], axis=0)), 0.0, np.nanmedian(X[tr], axis=0))
        Xtr, Xte = np.where(np.isnan(X[tr]), med, X[tr]), np.where(np.isnan(X[te]), med, X[te])
        m = HistGradientBoostingClassifier(max_depth=3, max_iter=400, learning_rate=0.05, random_state=0)
        m.fit(Xtr, y[tr])
        pred[te] = m.predict_proba(Xte)[:, 1]
    return pred


def pr_table(pred, target):
    m = ~np.isnan(pred)
    p, y = pred[m], df[target].values[m]
    order = np.argsort(-p)
    ys = y[order]
    print(f"  base rate={y.mean():.0%}  n={m.sum()}  GOLD={int(y.sum())}")
    print(f"  {'flag top':>9s} {'n':>5s} {'precision':>10s} {'recall':>7s}")
    for k in [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]:
        nn = max(1, int(k * len(p)))
        print(f"  {k:>8.1%} {nn:>5d} {ys[:nn].mean():>10.0%} {ys[:nn].sum() / y.sum():>7.0%}")
    cum = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ok = np.where(cum >= 0.90)[0]
    if len(ok):
        L = ok[-1] + 1
        print(f"  --> P>=90% deployable: flag top {L} ({L/len(p):.1%}), recall {ys[:L].sum()/y.sum():.0%}")
    else:
        print(f"  --> P>=90% NOT reachable (max cumulative precision {cum.max():.0%})")


for tgt in ["top10", "top20"]:
    print(f"\n=== CONTENDER (TF-IDF+stack+venue+author) — GOLD={tgt} ===")
    pr_table(oof(FULL, tgt), tgt)
print("\n=== AUTHOR-PRESTIGE ALONE — GOLD=top20 (preferential-attachment tail) ===")
pr_table(oof(AUTH, "top20"), "top20")
