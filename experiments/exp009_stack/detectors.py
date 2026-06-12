#!/usr/bin/env python3
"""exp009 — specialized GOLD and TRASH detectors (not one regression for both).

Separate classifiers per target, each with its own feature pool:
  GOLD  = top-10% cited within year
  TRASH = bottom-20% cited within year

Feature pools:
  CORE      the 8 stack features (geometry, judges, lead, flow_speed, claims, hedging)
  FACETS    per-facet novelty + recombination + contribution_type one-hots
  META      cheap publication-day metadata: venue type from the ACL id (workshop /
            shared task / main conf / journal), title length & colon, fulltext length,
            n_ideas. Reported separately — meta features are legitimate (known on
            day 1) but boring; we show what they add.

Protocol: LOYO 2019-2022, HistGradientBoosting classifier (handles NaN), AUC +
precision@flag-rate vs base rate.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

EXP9 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP9))
from stack import build_table, rank_norm  # noqa: E402

E = EXP9.parent
CORE = ["ref_pipeline", "rag_mini", "rag_qwen35_9b", "rag_gemma4_e4b",
        "lead_years", "flow_speed", "claim_strength", "hedging"]
FACETS = ["nov_problem", "nov_method", "nov_mechanism", "recomb_atypicality",
          "ct_new-method", "ct_analysis", "ct_application", "ct_resource", "ct_survey"]
META = ["is_workshop", "is_sharedtask", "is_journal", "title_len", "title_colon",
        "fulltext_chars", "ideas6_n_ideas"]
YEARS = [2019, 2020, 2021, 2022]


def venue_flags(pid):
    s = str(pid)
    ws = bool(re.match(r"W\d", s)) or bool(re.search(r"\.(ws|wmt|wnut|semeval|conll|alta|ranlp|paclic)", s, re.I))
    st = bool(re.search(r"semeval|shared.?task|wmt", s, re.I))
    jr = bool(re.match(r"[JQ]\d", s)) or ".cl-" in s or ".tacl-" in s
    return ws, st, jr


def build():
    df = build_table()
    rows = [json.loads(f.read_text()) for f in (EXP9 / "claims").glob("*.json")]
    df = df.merge(pd.DataFrame(rows), on="paper_id", how="left")
    fc = pd.read_parquet(E / "exp007_interpretable/facet_cards.parquet")[["paper_id", "contribution_type"]]
    df = df.merge(fc, on="paper_id", how="left")
    for t in ["new-method", "analysis", "application", "resource", "survey"]:
        df[f"ct_{t}"] = (df["contribution_type"] == t).astype(float)
    vf = df["paper_id"].map(venue_flags)
    df["is_workshop"] = [v[0] for v in vf]
    df["is_sharedtask"] = [v[1] for v in vf]
    df["is_journal"] = [v[2] for v in vf]
    df["title_len"] = df["title"].str.len()
    df["title_colon"] = df["title"].str.contains(":").astype(float)
    df["cp"] = df.groupby("year")["citation_count"].rank(pct=True)
    df["gold"] = (df["cp"] >= 0.9).astype(int)
    df["trash"] = (df["cp"] <= 0.2).astype(int)
    return df


def loyo_clf(df, feats, target):
    sub = df[df["year"].isin(YEARS)].copy()
    sub = rank_norm(sub, [f for f in feats if f not in
                          ("is_workshop", "is_sharedtask", "is_journal", "title_colon") + tuple(f"ct_{t}" for t in ["new-method","analysis","application","resource","survey"])])
    preds = pd.Series(np.nan, index=sub.index)
    for hold in YEARS:
        tr, te = sub[sub["year"] != hold], sub[sub["year"] == hold]
        m = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.06,
                                           random_state=0)
        m.fit(tr[feats].values, tr[target].values)
        preds.loc[te.index] = m.predict_proba(te[feats].values)[:, 1]
    sub = sub.assign(p=preds)
    auc = roc_auc_score(sub[target], sub["p"])
    out = {"auc": auc}
    base = sub[target].mean()
    for k in [0.05, 0.10, 0.20]:
        flag = sub.groupby("year")["p"].rank(pct=True) >= 1 - k
        out[f"prec@{int(k*100)}"] = sub.loc[flag, target].mean()
        out[f"rec@{int(k*100)}"] = sub.loc[flag, target].sum() / sub[target].sum()
    out["base"] = base
    return out, sub


def show(name, r):
    print(f"  {name:34s} AUC={r['auc']:.3f}  "
          f"p@5={r['prec@5']:.1%} p@10={r['prec@10']:.1%} p@20={r['prec@20']:.1%} "
          f"(base {r['base']:.0%})  rec@10={r['rec@10']:.1%}")


def main():
    df = build()
    print(f"n(2019-22) = {df['year'].isin(YEARS).sum()}, judged subset = "
          f"{df[df['year'].isin(YEARS)]['rag_mini'].notna().sum()}")

    for target in ["gold", "trash"]:
        print(f"\n=== {target.upper()} detector (HGB classifier, LOYO OOF) ===")
        for name, feats in [
            ("CORE", CORE),
            ("CORE+FACETS", CORE + FACETS),
            ("CORE+META", CORE + META),
            ("ALL", CORE + FACETS + META),
        ]:
            r, sub = loyo_clf(df, feats, target)
            show(name, r)

        # permutation importance of the ALL model on the last fold, for interpretability
        feats = CORE + FACETS + META
        sub = df[df["year"].isin(YEARS)].copy()
        sub = rank_norm(sub, CORE + ["nov_problem", "nov_method", "nov_mechanism",
                                     "recomb_atypicality", "title_len", "fulltext_chars",
                                     "ideas6_n_ideas"])
        tr, te = sub[sub["year"] != 2021], sub[sub["year"] == 2021]
        m = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.06,
                                           random_state=0).fit(tr[feats].values, tr[target].values)
        imp = permutation_importance(m, te[feats].values, te[target].values,
                                     n_repeats=5, random_state=0, scoring="roc_auc")
        top = sorted(zip(feats, imp.importances_mean), key=lambda t: -t[1])[:8]
        print("    top features:", ", ".join(f"{f}({v:+.3f})" for f, v in top))


if __name__ == "__main__":
    main()
