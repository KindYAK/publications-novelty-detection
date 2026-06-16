#!/usr/bin/env python3
"""Does it matter whether we train LEAVE-ONE-YEAR-OUT (uses future years) vs strictly
EXPANDING-WINDOW (train only on papers published BEFORE the test year)? Same within-year target
(age-controlled). If the story is unchanged, the strictly-causal expanding window is preferable.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

E = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(E / "exp013_unified"))
import forward_benchmark as fb  # noqa: E402

df = fb.build().reset_index(drop=True)
df["cp"] = df.groupby("year")["citation_count"].rank(pct=True)
df["top20"] = (df["cp"] >= 0.80).astype(int)
sub = fb.rank_norm(df.copy(), [c for c in fb.STACK if c in fb.RANKABLE])
X = sub[fb.STACK].astype(float).values
yrs = df["year"].values
y = df["top20"].values
logc = np.log1p(df["citation_count"].values)


def evalp(mode):
    pred = np.full(len(df), np.nan)
    for Y in fb.YEARS:
        te = yrs == Y
        tr = (yrs != Y) if mode == "loyo" else (yrs < Y)
        if tr.sum() < 150 or te.sum() < 30 or y[tr].sum() < 20:
            continue
        med = np.nanmedian(X[tr], axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        Xtr = np.where(np.isnan(X[tr]), med, X[tr])
        Xte = np.where(np.isnan(X[te]), med, X[te])
        m = HistGradientBoostingClassifier(max_depth=3, max_iter=300, learning_rate=0.05, random_state=0)
        m.fit(Xtr, y[tr])
        pred[te] = m.predict_proba(Xte)[:, 1]
    mask = ~np.isnan(pred)
    return roc_auc_score(y[mask], pred[mask]), spearmanr(pred[mask], logc[mask])[0], int(mask.sum())


for mode in ["loyo", "expanding"]:
    auc, rho, n = evalp(mode)
    lbl = "LOYO (uses future yrs)" if mode == "loyo" else "EXPANDING (train<Y, causal)"
    print(f"{lbl:32s} n={n}  AUC top20={auc:.3f}  Spearman={rho:+.3f}")
print("\ntrain sizes per test year (expanding): "
      + ", ".join(f"{Y}:{(yrs<Y).sum()}" for Y in fb.YEARS))
