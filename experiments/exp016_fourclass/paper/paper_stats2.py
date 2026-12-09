#!/usr/bin/env python3
"""Revision-round statistics demanded by the adversarial review.

Adds: paired ΔAUC with percentile intervals (not just win-frequencies); nested feature selection
(pick the best single feature inside each training fold); per-fold mean AUC as a calibration-free
alternative to pooled out-of-fold AUC; the genre split of the negative class; feature coverage;
intervals for the label-regime and normalisation tables; the typology evaluated with the gold
papers removed; where the 'underrated' papers actually land; and the citation count at the impact
threshold by year. Writes paper/paper_stats2.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
sys.path.insert(0, str(EXP16))
from explore import load_corpus, load_gold, norm  # noqa: E402

HI, B = 0.90, 4000
PURE4 = ["r_frac_after", "r_prior_nov", "r_after_density", "r_n_before"]
FULL9 = PURE4 + ["r_nbr_mean", "r_nbr_p90", "r_nbr_max", "r_after_cit", "lead_pct"]
CAND = FULL9 + ["r_wl", "r_fm"]
# genre of the negative class, keyed on title fragments (auditable: the list is printed on run)
RESOURCE = ["pytorch", "tensorflow", "xgboost", "scikit-learn", "sklearn", "gym", "albumentations",
            "huggingface", "transformers: state", "glue", "squad", "xnli", "mmlu", "bertscore",
            "sacrebleu", "fashion-mnist", "emnist", "foundation models", "dota", "benchmark",
            "dataset", "corpus", "library", "toolkit", "suite", "evaluation of", "a survey"]


def boot(y, s, seed, b=B):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s, float)
    d = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], s[i]))
    lo, up = np.percentile(d, [2.5, 97.5])
    return round(float(roc_auc_score(y, s)), 3), round(float(lo), 3), round(float(up), 3)


def delta(y, a, b_, seed=7, n=B):
    """Paired bootstrap ΔAUC = AUC(a) − AUC(b) with a percentile interval and a one-sided p."""
    rng = np.random.default_rng(seed)
    y, a, b_ = np.asarray(y), np.asarray(a, float), np.asarray(b_, float)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b_[i]))
    d = np.array(d)
    lo, up = np.percentile(d, [2.5, 97.5])
    return {"delta": round(float(roc_auc_score(y, a) - roc_auc_score(y, b_)), 3),
            "ci": [round(float(lo), 3), round(float(up), 3)],
            "p_one_sided": round(float((d <= 0).mean()), 3)}


def fold_models(frame, feats, y, grp, seed=0):
    """Per-fold predictions plus (a) pooled AUC and (b) n-weighted mean of per-fold AUCs."""
    pred = np.full(len(frame), np.nan)
    aucs, ws = [], []
    for g in pd.unique(grp):
        te, tr = grp == g, grp != g
        if len(np.unique(y[tr])) < 2 or te.sum() < 5 or len(np.unique(y[te])) < 2:
            continue
        med = frame.loc[tr, feats].median()
        m = LogisticRegression(C=1.0, max_iter=3000).fit(frame.loc[tr, feats].fillna(med), y[tr])
        p = m.predict_proba(frame.loc[te, feats].fillna(med))[:, 1]
        pred[te] = p
        aucs.append(roc_auc_score(y[te], p)); ws.append(te.sum())
    ok = ~np.isnan(pred)
    return pred, round(float(roc_auc_score(y[ok], pred[ok])), 3), round(float(np.average(aucs, weights=ws)), 3)


def per_fold_auc(y, s, grp):
    a, w = [], []
    for g in pd.unique(grp):
        m = grp == g
        if len(np.unique(y[m])) > 1 and m.sum() >= 5:
            a.append(roc_auc_score(y[m], s[m])); w.append(m.sum())
    return round(float(np.average(a, weights=w)), 3)


def main():
    out = {}
    df = load_corpus()
    for extra, col in [("clique_all.parquet", ["r_wl", "r_fm"]), ("lead_arxiv.parquet", ["lead_pct"])]:
        t = pd.read_parquet(EXP16 / extra)
        t["aidn"] = t["arxiv_id"].map(norm)
        t = t.drop_duplicates("aidn").set_index("aidn")
        for c in col:
            df[c] = df["aidn"].map(t[c])
    df = df.drop_duplicates("aidn").set_index("aidn")
    earth, popd, under = load_gold()
    inc = set(df.index)
    me = [a for a in earth if a in inc]
    mp = [a for a in popd if a in inc]
    mu = [a for a in under if a in inc]

    g = df.loc[me + mp].copy()
    g["y"] = np.r_[np.ones(len(me)), np.zeros(len(mp))].astype(int)
    hi = g[g["cit"] >= HI].copy()
    y = hi["y"].values
    grp = hi["topic"].values

    # ---- feature coverage BEFORE imputation ------------------------------------------------
    out["coverage_hi_impact"] = {c: round(float(hi[c].notna().mean()), 3) for c in CAND + ["cit"]}
    raw = hi.copy()
    for c in CAND + ["cit"]:
        hi[c] = hi[c].fillna(hi[c].median())
    hi["v2"] = (hi["r_after_density"] + hi["r_wl"]) / 2

    # ---- ΔAUC with paired intervals --------------------------------------------------------
    p_full, auc_full_pooled, auc_full_perfold = fold_models(hi, FULL9, y, grp)
    p_pure, auc_pure_pooled, auc_pure_perfold = fold_models(hi, PURE4, y, grp)
    ad = hi["r_after_density"].values
    out["delta_auc"] = {
        "after_density − own citations": delta(y, ad, hi["cit"].values),
        "after_density − FULL-9 (pooled OOF)": delta(y[~np.isnan(p_full)], ad[~np.isnan(p_full)],
                                                    p_full[~np.isnan(p_full)]),
        "after_density − PURE-4 (pooled OOF)": delta(y[~np.isnan(p_pure)], ad[~np.isnan(p_pure)],
                                                    p_pure[~np.isnan(p_pure)]),
        "O2 − after_density": delta(y, hi["v2"].values, ad),
    }

    # ---- pooling artefact: per-fold means, on the same folds --------------------------------
    out["pooled_vs_perfold"] = {
        "after_density": {"pooled": round(float(roc_auc_score(y, ad)), 3),
                          "mean_per_fold": per_fold_auc(y, ad, grp)},
        "own citations": {"pooled": round(float(roc_auc_score(y, hi["cit"].values)), 3),
                          "mean_per_fold": per_fold_auc(y, hi["cit"].values, grp)},
        "FULL-9": {"pooled": auc_full_pooled, "mean_per_fold": auc_full_perfold},
        "PURE-4": {"pooled": auc_pure_pooled, "mean_per_fold": auc_pure_perfold},
    }

    # ---- nested selection: choose the best single feature INSIDE each training fold ---------
    pred = np.full(len(hi), np.nan)
    picks = {}
    for gg in pd.unique(grp):
        te, tr = grp == gg, grp != gg
        if len(np.unique(y[tr])) < 2 or te.sum() < 5:
            continue
        best_c, best_a = None, -1
        for c in CAND:
            a = roc_auc_score(y[tr], hi.loc[tr, c].values)
            a = max(a, 1 - a)                      # orientation chosen on training data only
            if a > best_a:
                best_c, best_a = c, a
        s_tr = roc_auc_score(y[tr], hi.loc[tr, best_c].values)
        sign = 1.0 if s_tr >= 0.5 else -1.0
        pred[te] = sign * hi.loc[te, best_c].values
        picks[str(gg)] = best_c
    ok = ~np.isnan(pred)
    out["nested_single_feature"] = {"picked_per_fold": picks,
                                    "auc_pooled": round(float(roc_auc_score(y[ok], pred[ok])), 3),
                                    "auc_mean_per_fold": per_fold_auc(y[ok], pred[ok], grp[ok])}

    # ---- selection-adjusted interval for the max over candidates ---------------------------
    rng = np.random.default_rng(11)
    maxes = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        maxes.append(max(max(a, 1 - a) for a in
                         (roc_auc_score(y[i], hi[c].values[i]) for c in CAND)))
    out["max_statistic"] = {"observed_max": round(float(max(
        max(roc_auc_score(y, hi[c].values), 1 - roc_auc_score(y, hi[c].values)) for c in CAND)), 3),
        "null_free_max_ci": [round(float(np.percentile(maxes, 2.5)), 3),
                             round(float(np.percentile(maxes, 97.5)), 3)],
        "n_candidates": len(CAND)}

    # ---- genre split of the negative class -------------------------------------------------
    neg = hi[hi["y"] == 0]
    titles = pd.read_parquet(EXP16.parent.parent / "data/processed/v3/dataset_v3.parquet",
                             columns=["arxiv_id", "title"])
    titles["aidn"] = titles["arxiv_id"].astype(str).map(norm)
    tmap = dict(zip(titles["aidn"], titles["title"].astype(str)))
    genre = {}
    for a in neg.index:
        t = tmap.get(a, "").lower()
        genre[a] = "resource" if any(k in t for k in RESOURCE) else "method-variant"
    out["negative_genre_counts"] = pd.Series(genre).value_counts().to_dict()
    out["negative_genre_listing"] = {gname: sorted(tmap.get(a, a)[:60] for a in neg.index
                                                   if genre[a] == gname)
                                     for gname in sorted(set(genre.values()))}
    gsplit = {}
    for gname in sorted(set(genre.values())):
        keep = [a for a in hi.index if hi.loc[a, "y"] == 1 or genre.get(a) == gname]
        sub = hi.loc[keep]
        a, lo, up = boot(sub["y"].values, sub["r_after_density"].values, 3)
        ac, _, _ = boot(sub["y"].values, sub["cit"].values, 3)
        gsplit[gname] = {"n_neg": int((sub["y"] == 0).sum()), "after_density": a, "ci": [lo, up],
                         "own_citations": ac,
                         "median_orig_neg": round(float(sub.loc[sub.y == 0, "r_after_density"].median()), 3)}
    gsplit["all negatives"] = {"n_neg": int((hi["y"] == 0).sum()),
                               "after_density": round(float(roc_auc_score(y, ad)), 3),
                               "median_orig_neg": round(float(hi.loc[hi.y == 0, "r_after_density"].median()), 3)}
    gsplit["positives median_orig"] = round(float(hi.loc[hi.y == 1, "r_after_density"].median()), 3)
    out["genre_split"] = gsplit

    # ---- contested picks sensitivity -------------------------------------------------------
    eq_all = json.loads((EXP16.parent / "exp012_citation_allowed/expert_buckets.json").read_text())
    gd = json.loads((EXP16 / "gold_buckets.json").read_text())
    pd_raw = set()
    for cat, block in gd.items():
        if cat.startswith("_"):
            continue
        for aid, *_ in block.get("popular_derivative", []):
            if aid != "?":
                pd_raw.add(norm(aid))
    eq_raw = set()
    for cat, papers in eq_all.items():
        if cat.startswith("_"):
            continue
        for aid, *_ in papers:
            if aid != "?":
                eq_raw.add(norm(aid))
    contested = sorted((eq_raw & pd_raw) & set(hi.index))
    keep = [a for a in hi.index if a not in contested]
    sub = hi.loc[keep]
    a, lo, up = boot(sub["y"].values, sub["r_after_density"].values, 5)
    out["contested"] = {"n_contested_in_contrast": len(contested),
                        "titles": [tmap.get(a, a)[:60] for a in contested],
                        "auc_without_contested": a, "ci": [lo, up], "n": int(len(sub))}

    # ---- label-regime table with intervals, gold papers removed ---------------------------
    lab = {r["id"]: r for r in json.loads((EXP16 / "agent_labels.json").read_text())["papers"]}
    ids = [a for a in lab if a in inc]
    s = df.loc[ids].copy()
    s["yo"] = np.array([lab[a]["label"] == "originator" for a in ids])
    s["o1"] = s["r_after_density"].fillna(s["r_after_density"].median())
    gold_ids = set(me) | set(mp) | set(mu)
    regimes = {}
    for nm, frame in [("LLM labels, gold slice", s.loc[[a for a in ids if a in gold_ids]]),
                      ("LLM labels, open corpus", s.loc[[a for a in ids if a not in gold_ids]]),
                      ("LLM labels, open corpus, top decile",
                       s.loc[[a for a in ids if a not in gold_ids]].query("cit >= @HI"))]:
        yy = frame["yo"].values.astype(int)
        if len(np.unique(yy)) < 2:
            continue
        a, lo, up = boot(yy, frame["o1"].values, 13)
        ac, lc, uc = boot(yy, frame["cit"].values, 13)
        regimes[nm] = {"n": int(len(frame)), "pos": int(yy.sum()), "originator_axis": [a, lo, up],
                       "citations": [ac, lc, uc]}
    a, lo, up = boot(y, ad, 13)
    regimes["gold contrast (earthquake vs popular)"] = {"n": int(len(y)), "pos": int(y.sum()),
                                                        "originator_axis": [a, lo, up]}
    out["label_regimes_ci"] = regimes

    # ---- expert-vs-annotator AGREEMENT (not originator rate) -------------------------------
    agree = {}
    for nm, idl, expert_says_originator in [("earthquake", me, True), ("popular derivative", mp, False),
                                            ("underrated", mu, True)]:
        idl = [a for a in idl if a in lab]
        if not idl:
            continue
        r = np.mean([(lab[a]["label"] == "originator") == expert_says_originator for a in idl])
        agree[nm] = {"n": len(idl), "agreement": round(float(r), 3)}
    out["expert_annotator_agreement"] = agree

    # ---- where do the 'underrated' papers land? --------------------------------------------
    u = df.loc[mu]
    out["underrated_placement"] = {
        "n": len(mu),
        "median_impact_pct": round(float(u["cit"].median()), 3),
        "share_impact_below_0.90": round(float((u["cit"] < HI).mean()), 3),
        "share_orig_below_thr": round(float((u["r_after_density"] < 0.772).mean()), 3),
        "n_in_forgotten_cell": int(((u["cit"] < HI) & (u["r_after_density"] >= 0.772)).sum())}

    # ---- typology recomputed with gold papers removed --------------------------------------
    ng = s.loc[[a for a in ids if a not in gold_ids]]
    rows = []
    pred = np.where((ng["cit"] >= HI) & (ng["o1"] >= 0.772), "EARTH",
                    np.where(ng["cit"] >= HI, "POPULAR",
                             np.where(ng["o1"] >= 0.772, "FORGOTTEN", "ORDINARY")))
    true = np.where(ng["yo"] & (ng["cit"] >= HI), "EARTH",
                    np.where(ng["yo"], "FORGOTTEN",
                             np.where(ng["cit"] >= HI, "POPULAR", "ORDINARY")))
    for c in ["EARTH", "POPULAR", "FORGOTTEN", "ORDINARY"]:
        tp = int(((pred == c) & (true == c)).sum()); fp = int(((pred == c) & (true != c)).sum())
        fn = int(((pred != c) & (true == c)).sum())
        P = tp / (tp + fp) if tp + fp else 0.0
        R = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"cls": c, "P": round(P, 2), "R": round(R, 2),
                     "F1": round(2 * P * R / (P + R), 2) if P + R else 0.0,
                     "n_true": int((true == c).sum())})
    out["four_class_nongold"] = {"n": int(len(ng)), "rows": rows}

    # ---- impact axis: what does the 90th percentile mean, by year? -------------------------
    thr = df.groupby("yr").apply(lambda d: float(np.nanpercentile(d["citation_count"], 90)),
                                 include_groups=False)
    out["impact_threshold_citations_by_year"] = {int(k): int(v) for k, v in thr.items()}

    (HERE / "paper_stats2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "negative_genre_listing"},
                     ensure_ascii=False, indent=1))
    print("\nRESOURCE negatives:", out["negative_genre_listing"].get("resource", [])[:25])


if __name__ == "__main__":
    main()
