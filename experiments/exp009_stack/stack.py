#!/usr/bin/env python3
"""exp009 — THE TOTAL METHOD: stack every signal from exp001-008, honestly.

Feature families:
  CAUSAL (computable for a brand-new paper):
    geometry      ref_pipeline, ideas6_mean, summary, abstract_knn, chunked_mean
    judges        rag_mini, rag_qwen35_9b, rag_gemma4_e4b (RAG LLM judges, 0-100)
    flow/trend    lead_years, cross_flow_dist, flow_speed, dmd_future_pull, subspace_novelty
    cluster trend cluster_momentum (growth of the paper's topic in the 2y before publication),
                  cluster_age (years since topic birth)  <- "trend prediction as feature"
    facets        nov_problem, nov_method, nov_mechanism, recomb_atypicality
    regime        field_shift_prev (seismograph energy distance of the preceding year)
  HINDSIGHT (need years of future literature; explanatory ceiling only):
    pre_novelty, convergence, frac_after (pioneer)

Protocol: target = citation percentile within year; leave-one-year-out (2019-2022 where
judges exist); features rank-normalized within year; report weighted within-year Spearman
of out-of-fold predictions. Models: ridge + HistGradientBoosting (handles NaN).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

E = Path(__file__).resolve().parent.parent
EXP9 = Path(__file__).resolve().parent
EXP9.mkdir(exist_ok=True)

GEO = ["ref_pipeline", "ideas6_mean", "summary", "abstract_knn", "chunked_mean"]
JUDGES = ["rag_mini", "rag_qwen35_9b", "rag_gemma4_e4b"]
FLOW = ["lead_years", "cross_flow_dist", "flow_speed", "dmd_future_pull", "subspace_novelty"]
TREND = ["cluster_momentum", "cluster_age"]
FACET = ["nov_problem", "nov_method", "nov_mechanism", "recomb_atypicality"]
REGIME = ["field_shift_prev"]
HIND = ["pre_novelty", "convergence", "frac_after"]

SETS = {
    "A geometry only": ["ref_pipeline"],
    "B geo+judges (exp006 fusion)": ["ref_pipeline"] + JUDGES,
    "C causal: geo+judges+trend": GEO + JUDGES + FLOW + TREND + REGIME,
    "D causal full (+facets)": GEO + JUDGES + FLOW + TREND + REGIME + FACET,
    "E hindsight ceiling": GEO + JUDGES + FLOW + TREND + REGIME + FACET + HIND,
}


def build_table():
    df = pd.read_parquet(E / "exp006_methodology/scores.parquet")
    for f in ["rag_mini", "rag_qwen35_9b", "rag_gemma4_e4b"]:
        df = df.merge(pd.read_parquet(E / f"exp006_methodology/{f}.parquet"), on="paper_id", how="left")
    pio = pd.read_parquet(E / "exp007_interpretable/pioneer_scores.parquet")
    df = df.merge(pio[["paper_id", "pre_novelty", "convergence", "frac_after"]], on="paper_id", how="left")
    fl = pd.read_parquet(E / "exp008_field_dynamics/flow_scores.parquet")
    df = df.merge(fl[["paper_id", "flow_align", "nov_mag", "flow_speed", "dmd_future_pull",
                      "subspace_novelty"]], on="paper_id", how="left")
    f2 = pd.read_parquet(E / "exp008_field_dynamics/flow2_lead.parquet")
    cols = [c for c in ["paper_id", "lead_years", "cross_flow_dist", "cluster"] if c in f2.columns]
    df = df.merge(f2[cols], on="paper_id", how="left")
    fc = pd.read_parquet(E / "exp007_interpretable/facet_cards.parquet")
    df = df.merge(fc[["paper_id", "nov_problem", "nov_method", "nov_mechanism",
                      "recomb_atypicality"]], on="paper_id", how="left")

    # cluster trend features (causal: growth BEFORE publication year)
    if "cluster" in df.columns:
        cy = df.dropna(subset=["cluster"]).groupby(["cluster", "year"]).size().unstack(fill_value=0)
        mom, age = [], []
        for _, r in df.iterrows():
            c, y = r["cluster"], r["year"]
            if pd.isna(c) or c not in cy.index:
                mom.append(np.nan); age.append(np.nan); continue
            row = cy.loc[c]
            recent = row.reindex([y - 2, y - 1], fill_value=0).sum()
            older = row.reindex([y - 4, y - 3], fill_value=0).sum()
            mom.append((recent + 1) / (older + 1))
            yrs = row[row >= 5]
            age.append(y - yrs.index[0] if len(yrs) and yrs.index[0] < y else 0)
        df["cluster_momentum"] = mom
        df["cluster_age"] = age
    else:
        df["cluster_momentum"] = np.nan
        df["cluster_age"] = np.nan

    seis = pd.read_parquet(E / "exp008_field_dynamics/seismograph.parquet")
    shift_map = dict(zip(seis["year"], seis["shift"]))
    df["field_shift_prev"] = df["year"].map(lambda y: shift_map.get(y - 1, np.nan))

    df["target"] = df.groupby("year")["citation_count"].transform(
        lambda s: np.log1p(s).rank(pct=True))
    return df


def rank_norm(df, cols):
    out = df.copy()
    for c in cols:
        out[c] = out.groupby("year")[c].transform(
            lambda s: s.rank(pct=True) - 0.5 if s.notna().sum() > 1 else s)
    return out


def loyo_eval(df, feats, model_kind):
    years = [2019, 2020, 2021, 2022]
    sub = df[df["year"].isin(years)].copy()
    sub = rank_norm(sub, feats)
    preds = pd.Series(np.nan, index=sub.index)
    for hold in years:
        tr, te = sub[sub["year"] != hold], sub[sub["year"] == hold]
        Xtr, Xte = tr[feats].values, te[feats].values
        if model_kind == "ridge":
            with np.errstate(all="ignore"):
                med = np.nanmedian(Xtr, axis=0)
            med = np.where(np.isnan(med), 0.0, med)
            Xtr = np.where(np.isnan(Xtr), med, Xtr)
            Xte = np.where(np.isnan(Xte), med, Xte)
            m = Ridge(alpha=1.0)
        else:
            m = HistGradientBoostingRegressor(max_depth=3, max_iter=150,
                                              learning_rate=0.06, random_state=0)
        m.fit(Xtr, tr["target"].values)
        preds.loc[te.index] = m.predict(Xte)
    wy = []
    for y in years:
        t = sub[sub["year"] == y]
        r, _ = spearmanr(preds.loc[t.index], np.log1p(t["citation_count"]))
        wy.append((r, len(t)))
    rs, ns = zip(*wy)
    return float(np.average(rs, weights=ns)), preds, sub


def main():
    df = build_table()
    print(f"table: {len(df)} papers; judges cover {df['rag_mini'].notna().sum()}")
    print(f"feature coverage (2019-22): ", end="")
    m1922 = df["year"].isin([2019, 2020, 2021, 2022])
    for c in ["lead_years", "cluster_momentum", "nov_mechanism", "frac_after"]:
        print(f"{c}={df.loc[m1922, c].notna().mean():.0%}", end="  ")
    print("\n")

    results = {}
    for name, feats in SETS.items():
        feats = [f for f in feats if f in df.columns]
        for kind in ["ridge", "hgb"]:
            r, preds, sub = loyo_eval(df, feats, kind)
            results[(name, kind)] = r
        print(f"  {name:34s} ridge={results[(name,'ridge')]:+.3f}  hgb={results[(name,'hgb')]:+.3f}")

    # ridge coefficients of the best causal set, for interpretability
    name = "D causal full (+facets)"
    feats = [f for f in SETS[name] if f in df.columns]
    sub = rank_norm(df[df["year"].isin([2019, 2020, 2021, 2022])].copy(), feats)
    X = sub[feats].values
    med = np.nanmedian(X, axis=0)
    X = np.where(np.isnan(X), med, X)
    m = Ridge(alpha=1.0).fit(X, sub["target"].values)
    print("\n  Ridge weights (causal full, within-year-ranked features):")
    for f, c in sorted(zip(feats, m.coef_), key=lambda t: -abs(t[1])):
        print(f"    {c:+.3f}  {f}")

    # practical detectors with best causal model
    best_kind = "hgb" if results[(name, "hgb")] >= results[(name, "ridge")] else "ridge"
    _, preds, sub = loyo_eval(df, feats, best_kind)
    sub = sub.assign(pred=preds)
    print(f"\n  Detectors (causal full, {best_kind}, OOF):")
    hits, tots = [], []
    for y in [2019, 2020, 2021, 2022]:
        t = sub[sub["year"] == y].dropna(subset=["pred"])
        top = t.nlargest(max(1, len(t) // 10), "pred")
        thr = t["citation_count"].quantile(0.9)
        hits.append((top["citation_count"] >= thr).sum()); tots.append(len(top))
    print(f"    top-decile hit rate: {sum(hits)/sum(tots):.1%} (random=10%)")
    prec, rec_n, rec_d = [], 0, 0
    for y in [2019, 2020, 2021, 2022]:
        t = sub[sub["year"] == y].dropna(subset=["pred"])
        bot = t.nsmallest(max(1, len(t) // 5), "pred")
        thr = t["citation_count"].quantile(0.2)
        trash = t[t["citation_count"] <= thr]
        prec.append((bot["citation_count"] <= thr).mean())
        rec_n += (bot["citation_count"] <= thr).sum(); rec_d += len(trash)
    print(f"    bottom-20% trash: precision={np.mean(prec):.1%}, recall={rec_n/rec_d:.1%}")

    df.to_parquet(EXP9 / "stack_table.parquet")
    print(f"\nsaved {EXP9/'stack_table.parquet'}")


if __name__ == "__main__":
    main()
