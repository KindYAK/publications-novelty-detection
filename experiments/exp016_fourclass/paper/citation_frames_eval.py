#!/usr/bin/env python3
"""Robustness of the LLM-free citation-frame standard, and the agreement check on the gold set.

citation_frames_open.py builds the standard and reports the headline AUCs. This script asks the
questions a referee would ask next:

  A. Is the contrast an artefact of age or field? The tercile cut there is global, so a cohort that is
     framed as an origin more often simply because it is older would show up as signal. We repeat the
     split WITHIN field-year, which removes both by construction.
  B. Is it a threshold effect? We drop the tercile split and report the axis across quintiles of the
     framing rate, which shows whether the relationship is monotone or a tail artefact.
  C. Does it hold field by field, and year by year?
  D. How much of the modest level is label noise? The AUC rises as the minimum number of framed
     mentions rises, which is the signature of an attenuated signal, so we plot it against the
     estimated precision of the framing rate.
  E. Do the citation frames agree with the language-model labels on the nominated set at all?

Writes citation_frames_eval.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
sys.path.insert(0, str(EXP16))
from explore import load_corpus, load_gold  # noqa: E402

B = 4000
HI = 0.90


def boot(y, s, seed=0, b=B):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s, float)
    d = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], s[i]))
    return {"auc": round(float(roc_auc_score(y, s)), 3),
            "ci": [round(float(np.percentile(d, 2.5)), 3),
                   round(float(np.percentile(d, 97.5)), 3)], "n": int(len(y))}


def paired(y, a, b_, seed=1, b=B):
    rng = np.random.default_rng(seed)
    y, a, b_ = np.asarray(y), np.asarray(a, float), np.asarray(b_, float)
    d = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b_[i]))
    d = np.array(d)
    return {"delta": round(float(roc_auc_score(y, a) - roc_auc_score(y, b_)), 3),
            "ci": [round(float(np.percentile(d, 2.5)), 3),
                   round(float(np.percentile(d, 97.5)), 3)],
            "p_one_sided": round(float((d <= 0).mean()), 4), "n": int(len(y))}


def main():
    O = pd.read_csv(HERE / "citation_frames_open_papers.csv", dtype={"aidn": str})
    earth0, popd0, under0 = load_gold()
    gold0 = set(earth0) | set(popd0) | set(under0)
    O = O[~O["aidn"].isin(gold0)].reset_index(drop=True)   # same exclusion as the standard itself
    out = {"_what": "robustness of the citation-frame reference standard",
           "n_scored_papers_after_excluding_nominations": int(len(O))}

    # ---------------------------------------------------------------- A. within field-year split
    E = O[(O["citers_framed"] >= 10) & (O["framed"] >= 12) & O["r_after_density"].notna()].copy()
    E["fy"] = E["topic"] + "-" + E["yr"].astype(str)
    keep = E.groupby("fy")["aidn"].transform("size") >= 60
    E = E[keep].copy()
    q = E.groupby("fy")["citer_orig_rate"]
    E["lo"], E["up"] = q.transform(lambda s: s.quantile(1 / 3)), q.transform(
        lambda s: s.quantile(2 / 3))
    C = E[(E["citer_orig_rate"] >= E["up"]) | (E["citer_orig_rate"] <= E["lo"])].copy()
    C["y"] = (C["citer_orig_rate"] >= C["up"]).astype(int)
    out["A_within_field_year"] = {
        "n_cells": int(E["fy"].nunique()), "n": int(len(C)), "n_pos": int(C["y"].sum()),
        "after_density": boot(C["y"].values, C["r_after_density"].values),
        "citation_count": boot(C["y"].values, C["cit"].values),
        "delta": paired(C["y"].values, C["r_after_density"].values, C["cit"].values),
        "median_citation_pct": {"origin_framed": round(float(C[C.y == 1]["cit"].median()), 3),
                                "use_framed": round(float(C[C.y == 0]["cit"].median()), 3)},
        "median_year": {"origin_framed": int(C[C.y == 1]["yr"].median()),
                        "use_framed": int(C[C.y == 0]["yr"].median())}}

    # ---------------------------------------------------------------- B. quintile trend, no cut
    E5 = E.copy()
    E5["bin"] = pd.qcut(E5["citer_orig_rate"], 5, labels=False, duplicates="drop")
    out["B_quintiles"] = {
        "n": int(len(E5)),
        "spearman_axis_vs_framing_rate": round(float(
            E5[["r_after_density", "citer_orig_rate"]].corr(method="spearman").iloc[0, 1]), 3),
        "spearman_citations_vs_framing_rate": round(float(
            E5[["cit", "citer_orig_rate"]].corr(method="spearman").iloc[0, 1]), 3),
        "spearman_n_citers_vs_framing_rate": round(float(
            E5[["citers", "citer_orig_rate"]].corr(method="spearman").iloc[0, 1]), 3),
        "by_quintile": [{"quintile": int(b) + 1,
                         "n": int((E5["bin"] == b).sum()),
                         "framing_rate_median": round(float(
                             E5.loc[E5["bin"] == b, "citer_orig_rate"].median()), 3),
                         "after_density_median": round(float(
                             E5.loc[E5["bin"] == b, "r_after_density"].median()), 3),
                         "after_density_mean": round(float(
                             E5.loc[E5["bin"] == b, "r_after_density"].mean()), 3),
                         "after_density_q25": round(float(
                             E5.loc[E5["bin"] == b, "r_after_density"].quantile(0.25)), 3),
                         "citation_pct_median": round(float(
                             E5.loc[E5["bin"] == b, "cit"].median()), 3)}
                        for b in sorted(E5["bin"].dropna().unique())]}

    # ---------------------------------------------------------------- C. by field and by year
    G = E[(E["citer_orig_rate"] >= E["up"]) | (E["citer_orig_rate"] <= E["lo"])].copy()
    G["y"] = (G["citer_orig_rate"] >= G["up"]).astype(int)
    by = {}
    for col in ["topic", "yr"]:
        by[col] = {}
        for k, g in G.groupby(col):
            if len(g) >= 100 and g["y"].nunique() == 2:
                by[col][str(k)] = {**boot(g["y"].values, g["r_after_density"].values),
                                   "citations": boot(g["y"].values, g["cit"].values)["auc"]}
    out["C_subgroups"] = by

    # ---------------------------------------------------------------- D. label-noise attenuation
    rows = []
    for mc, mf in [(5, 6), (10, 12), (20, 25), (30, 40), (50, 70), (80, 120)]:
        S = O[(O["citers_framed"] >= mc) & (O["framed"] >= mf) & O["r_after_density"].notna()]
        if len(S) < 300:
            continue
        lo, up = S["citer_orig_rate"].quantile([1 / 3, 2 / 3])
        c = S[(S["citer_orig_rate"] >= up) | (S["citer_orig_rate"] <= lo)].copy()
        c["y"] = (c["citer_orig_rate"] >= up).astype(int)
        rows.append({"min_citers": mc, "min_framed": mf, "n_eligible": int(len(S)),
                     "median_framed_mentions": int(S["framed"].median()),
                     **boot(c["y"].values, c["r_after_density"].values),
                     "citations": boot(c["y"].values, c["cit"].values)["auc"],
                     "delta_axis_minus_citations": paired(c["y"].values,
                                                          c["r_after_density"].values,
                                                          c["cit"].values)})
    out["D_attenuation"] = rows

    # ---------------------------------------------------------------- E. agreement on the gold set
    gp = HERE / "citation_frames_papers.csv"
    if gp.exists():
        F = pd.read_csv(gp, dtype={"aidn": str}).set_index("aidn")
        corp = load_corpus().drop_duplicates("aidn").set_index("aidn")
        earth, popd, _ = load_gold()
        rows = []
        for a, y in [(x, 1) for x in earth] + [(x, 0) for x in popd]:
            if a in F.index and a in corp.index and corp.loc[a, "cit"] >= HI:
                r = F.loc[a]
                rows.append({"aidn": a, "y": y, "citers": r.get("n_citers", np.nan),
                             "citers_framed": r.get("citers_framed", np.nan),
                             "framed": r.get("framed", np.nan),
                             "orig_share": r.get("orig_share", np.nan),
                             "citer_orig_rate": r.get("citer_orig_rate", np.nan),
                             "ad": corp.loc[a, "r_after_density"], "cit": corp.loc[a, "cit"]})
        D = pd.DataFrame(rows)
        res = {"n_matched": int(len(D)),
               "n_with_frames": int(D["framed"].fillna(0).gt(0).sum())}
        for name, col in [("citer_orig_rate", "citer_orig_rate"), ("orig_share", "orig_share")]:
            for lim in [5, 10, 20]:
                s = D[(D["citers_framed"].fillna(0) >= lim) & D[col].notna()]
                if len(s) >= 40 and s["y"].nunique() == 2:
                    res[f"{name}_citers>={lim}"] = {
                        **boot(s["y"].values, s[col].values),
                        "n_pos": int(s["y"].sum()),
                        "median_origin_nom": round(float(s[s.y == 1][col].median()), 3),
                        "median_deriv_nom": round(float(s[s.y == 0][col].median()), 3)}
        s = D[(D["citers_framed"].fillna(0) >= 10) & D["citer_orig_rate"].notna()]
        if len(s) >= 40:
            res["spearman_frames_vs_axis"] = round(float(
                s[["citer_orig_rate", "ad"]].corr(method="spearman").iloc[0, 1]), 3)
            res["axis_on_same_subset"] = boot(s["y"].values, s["ad"].values)
            res["citations_on_same_subset"] = boot(s["y"].values, s["cit"].values)
            res["delta_frames_minus_axis"] = paired(s["y"].values,
                                                    s["citer_orig_rate"].values, s["ad"].values)
            res["delta_frames_minus_citations"] = paired(s["y"].values,
                                                        s["citer_orig_rate"].values,
                                                        s["cit"].values)
        out["E_gold_agreement"] = res

    (HERE / "citation_frames_eval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
