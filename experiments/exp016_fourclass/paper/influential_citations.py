#!/usr/bin/env python3
"""External, non-LLM validation via Semantic Scholar "highly influential citations".

Every label in this paper comes from a language model. Semantic Scholar publishes, for each paper, a
count of *highly influential* citations: citations that an independent supervised classifier
(Valenzuela, Ha & Etzioni 2015) judged to be places where the citing paper BUILDS ON the cited work
rather than mentioning it in passing. That is an external, algorithmic, non-LLM operationalisation of
"this work was built upon" -- the closest public proxy for what we call origination. This script asks
three questions of it.

1. LABEL VALIDATION. Among top-decile-cited papers, do the agent's ORIGINATOR nominations carry a
   higher influential-citation ratio -- influential / (1 + total) -- than its DERIVATIVE nominations?

2. AXIS VALIDATION. Build a label-free contrast that carries no total-citation signal: within each
   field-year, among top-decile-cited papers, top quartile vs bottom quartile of influential ratio,
   optimally 1:1 matched on the within-field-year citation percentile (caliper 0.002). The match is
   verified by checking that the citation percentile itself is at chance on the result. Then score the
   originator axis (r_after_density) on it, and take the partial Spearman of the axis with the
   influential ratio, controlling for the citation percentile, over all top-decile papers.

3. HEAD TO HEAD. Score the other structural features and the Kelly / Arts text baselines on the same
   contrast, with paired-bootstrap AUC deltas against after_density.

Ratios, not counts: influential_citation_count is bounded above by citation_count and correlates
strongly with it, so only the ratio is informative, and citation matching is essential.

Run:  .venv/bin/python experiments/exp016_fourclass/paper/influential_citations.py
Writes: paper/influential_citations.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
ROOT = EXP16.parent.parent
DATA = ROOT / "data/processed/v3/dataset_v3.parquet"
sys.path.insert(0, str(EXP16))
from explore import load_corpus, load_gold, norm  # noqa: E402

HI = 0.90          # impact threshold: top-10% of own field-year citations
CALIPER = 0.002    # primary matching caliper, in citation-percentile units
B = 4000           # bootstrap replicates
SEED = 0

BASE_COLS = ["r_arts_new_terms", "r_arts_reuse", "r_arts_reuse_per_term",
             "r_kelly_backward", "r_kelly_forward", "r_kelly_ratio"]
HEAD2HEAD = ["cit", "r_frac_after", "r_prior_nov", "r_n_before",
             "r_after_cit", "r_nbr_mean", "v2"] + BASE_COLS


# ------------------------------------------------------------------ statistics
def auc(y, s):
    """AUC via mid-ranks; correct under the exact ties that bootstrap resampling creates."""
    r = stats.rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_draws(y, S, b=B, seed=SEED, pairs=None):
    """(b, K) matrix of bootstrap AUCs for the K columns of S, all on the SAME resamples.

    pairs=(pos_idx, neg_idx) resamples matched PAIRS (both members move together), which is the right
    unit for the matched design; otherwise papers are resampled directly.
    """
    rng = np.random.default_rng(seed)
    S = np.asarray(S, float)
    out = np.full((b, S.shape[1]), np.nan)
    for k in range(b):
        if pairs is not None:
            pi = rng.integers(0, len(pairs[0]), len(pairs[0]))
            i = np.concatenate([pairs[0][pi], pairs[1][pi]])
        else:
            i = rng.integers(0, len(y), len(y))
            if y[i].min() == y[i].max():
                continue
        yi = y[i]
        for j in range(S.shape[1]):
            out[k, j] = auc(yi, S[i, j])
    return out


def ci(d):
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def score_block(y, frame, cols, pairs=None, b=B, ref="r_after_density"):
    """AUC + CI for each column, plus paired delta of `ref` against each, on shared resamples."""
    use = [ref] + [c for c in cols if c in frame.columns]
    S = frame[use].to_numpy(float)
    d = boot_draws(y, S, b=b, pairs=pairs)
    res = {}
    for j, c in enumerate(use):
        a = auc(y, S[:, j])
        row = {"auc": round(float(a), 3), "ci": ci(d[:, j]), "n": int(len(y))}
        if c != ref:
            delta = d[:, 0] - d[:, j]
            row["delta_after_density"] = round(float(auc(y, S[:, 0]) - a), 3)
            row["delta_ci"] = ci(delta)
            row["p_one_sided_after_density_worse_or_equal"] = round(float(np.mean(delta <= 0)), 4)
        res[c] = row
    return res


def partial_spearman(x, y, z):
    """Spearman partial correlation of x and y given z, with a t-approximate p-value."""
    R = np.corrcoef(np.vstack([stats.rankdata(x), stats.rankdata(y), stats.rankdata(z)]))
    rxy, rxz, ryz = R[0, 1], R[0, 2], R[1, 2]
    p = (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    n = len(x)
    t = p * np.sqrt((n - 3) / max(1e-12, 1 - p ** 2))
    return float(p), float(rxy), float(2 * stats.t.sf(abs(t), n - 3))


# ------------------------------------------------------------------ data
def build_frame():
    df = load_corpus()
    d3 = pd.read_parquet(DATA, columns=["arxiv_id", "citation_count", "influential_citation_count"])
    d3["aidn"] = d3["arxiv_id"].astype(str).map(norm)
    d3 = d3.sort_values("citation_count", ascending=False).drop_duplicates("aidn")
    d3 = d3.rename(columns={"citation_count": "cc_ss"})
    df = df.merge(d3[["aidn", "cc_ss", "influential_citation_count"]], on="aidn", how="left")
    df["ic"] = df["influential_citation_count"].fillna(0)
    df["ratio"] = df["ic"] / (1.0 + df["citation_count"])

    cl = pd.read_parquet(EXP16 / "clique_all.parquet")
    cl["aidn"] = cl["arxiv_id"].map(norm)
    cl = cl.drop_duplicates("aidn").set_index("aidn")
    df["r_wl"] = df["aidn"].map(cl["r_wl"])
    df["v2"] = (df["r_after_density"] + df["r_wl"]) / 2      # originator axis v2

    bt_path = HERE / "baselines_text.parquet"
    if bt_path.exists():
        bt = pd.read_parquet(bt_path).drop_duplicates("aidn").set_index("aidn")
        for c in BASE_COLS:
            if c in bt.columns:
                df[c] = df["aidn"].map(bt[c])
    meta = {
        "n_corpus": int(len(df)),
        "ss_join_rate": round(float(df["influential_citation_count"].notna().mean()), 4),
        "citation_count_agrees_with_dataset_v3": bool((df["citation_count"] == df["cc_ss"]).all()),
        "influential_never_exceeds_total": bool((df["ic"] <= df["citation_count"]).all()),
        "median_influential_ratio_all": round(float(df["ratio"].median()), 4),
        "spearman_ratio_vs_citation_pct_all": round(float(
            stats.spearmanr(df["ratio"], df["cit"]).statistic), 4),
    }
    return df, meta


def match_contrast(hi, caliper=CALIPER, key=("topic", "yr")):
    """Top vs bottom quartile of influential ratio inside each field-year, optimally 1:1 matched on
    the citation percentile; pairs beyond `caliper` are dropped."""
    pos, neg, gap = [], [], []
    hi = hi.copy()
    hi["rr"] = hi.groupby(list(key))["ratio"].rank(pct=True)
    for _, s in hi.groupby(list(key)):
        top = s[s["rr"] >= 0.75]
        bot = s[s["rr"] <= 0.25]
        if len(top) < 5 or len(bot) < 5:
            continue
        C = np.abs(top["cit"].values[:, None] - bot["cit"].values[None, :])
        ri, cj = linear_sum_assignment(C)
        keep = C[ri, cj] <= caliper
        pos += list(top.index[ri[keep]])
        neg += list(bot.index[cj[keep]])
        gap += list(C[ri[keep], cj[keep]])
    m = pd.concat([hi.loc[pos].assign(y=1), hi.loc[neg].assign(y=0)])
    pair_idx = (np.arange(len(pos)), np.arange(len(pos)) + len(pos))   # positions inside m
    return m.reset_index(), pair_idx, np.array(gap)


def contrast_report(m, pair_idx, gap):
    y = m["y"].values
    p1, p0 = m[m.y == 1], m[m.y == 0]
    smd = (p1["cit"].mean() - p0["cit"].mean()) / np.sqrt(
        (p1["cit"].var(ddof=1) + p0["cit"].var(ddof=1)) / 2)
    return {
        "n_pairs": int(len(pair_idx[0])), "n_papers": int(len(m)),
        "max_citation_pct_gap_within_pair": round(float(gap.max()), 5) if len(gap) else None,
        "mean_citation_pct_gap": round(float(gap.mean()), 6) if len(gap) else None,
        "MATCH_CHECK_auc_citation_pct": round(float(auc(y, m["cit"].values)), 4),
        "MATCH_CHECK_auc_log_citation_count": round(float(
            auc(y, np.log1p(m["citation_count"].values))), 4),
        "MATCH_CHECK_smd_citation_pct": round(float(smd), 4),
        "median_citations_hi_ratio_arm": float(p1["citation_count"].median()),
        "median_citations_lo_ratio_arm": float(p0["citation_count"].median()),
        "median_influential_ratio_hi_arm": round(float(p1["ratio"].median()), 4),
        "median_influential_ratio_lo_arm": round(float(p0["ratio"].median()), 4),
        "fields": {k: int(v) for k, v in m["topic"].value_counts().items()},
        "years": {int(k): int(v) for k, v in m["yr"].value_counts().sort_index().items()},
    }


def main():
    out = {"_what": "external non-LLM validation with Semantic Scholar highly-influential citations "
                    "(Valenzuela, Ha & Etzioni 2015)",
           "_ratio": "influential_citation_count / (1 + citation_count)",
           "_bootstrap": {"replicates": B, "ci": "percentile 2.5/97.5", "seed": SEED,
                          "unit": "papers for the gold contrast, matched PAIRS for the built contrast",
                          "p_one_sided": "fraction of paired replicates with "
                                         "AUC(after_density) - AUC(other) <= 0"}}

    df, meta = build_frame()
    out["data"] = meta
    print(json.dumps(meta, indent=1), flush=True)

    # ============================================================ 1. LABEL VALIDATION
    earth, popd, under = load_gold()
    idx = df.set_index("aidn")
    inc = set(df["aidn"])
    me = [a for a in earth if a in inc]
    mp = [a for a in popd if a in inc]
    mu = [a for a in under if a in inc]
    g = pd.concat([idx.loc[me].assign(y=1), idx.loc[mp].assign(y=0)])
    ghi = g[g["cit"] >= HI].copy()

    lab = {"n_originator_nominations": len(me), "n_derivative_nominations": len(mp),
           "n_top_decile": int(len(ghi)), "n_originator_top_decile": int(ghi["y"].sum()),
           "n_derivative_top_decile": int((1 - ghi["y"]).sum())}
    for name, frame in [("top_decile", ghi), ("all_nominations", g)]:
        f = frame.copy()
        f["neg_ratio"] = -f["ratio"]
        cols = ["ratio", "ic", "cit", "r_after_density", "v2"]
        for c in cols:
            f[c] = f[c].fillna(f[c].median())
        S = f[cols].to_numpy(float)
        yv = f["y"].values
        d = boot_draws(yv, S)
        blk = {}
        for j, c in enumerate(cols):
            blk[c] = {"auc": round(float(auc(yv, S[:, j])), 3), "ci": ci(d[:, j]), "n": int(len(yv))}
        # is the axis's separation of the agent labels better than S2's?
        delta = d[:, cols.index("r_after_density")] - d[:, cols.index("ratio")]
        blk["after_density_minus_ratio"] = {
            "delta": round(float(auc(yv, S[:, cols.index("r_after_density")])
                                 - auc(yv, S[:, cols.index("ratio")])), 3),
            "delta_ci": ci(delta),
            "p_one_sided_after_density_worse_or_equal": round(float(np.mean(delta <= 0)), 4)}
        lab[name] = blk
        print(f"\n[1] label validation / {name}: " +
              "  ".join(f"{c}={blk[c]['auc']}" for c in cols), flush=True)

    lab["influential_ratio_by_class_top_decile"] = {}
    ordinary = idx[~idx.index.isin(set(me) | set(mp) | set(mu))]
    for nm, ids in [("originator", idx.loc[me]), ("derivative", idx.loc[mp]),
                    ("underrated", idx.loc[mu]), ("unnominated", ordinary)]:
        s = ids[ids["cit"] >= HI]
        lab["influential_ratio_by_class_top_decile"][nm] = {
            "n": int(len(s)), "median_ratio": round(float(s["ratio"].median()), 4),
            "mean_ratio": round(float(s["ratio"].mean()), 4),
            "median_citations": float(s["citation_count"].median())}
    out["task1_label_validation"] = lab

    # ============================================================ 2. AXIS VALIDATION
    hi = df[df["cit"] >= HI].copy()
    out["top_decile_pool"] = {"n": int(len(hi)),
                              "median_citations": float(hi["citation_count"].median()),
                              "frac_ratio_zero": round(float((hi["ratio"] == 0).mean()), 4)}

    sweep = {}
    for cal in [0.05, 0.01, 0.005, 0.002, 0.001]:
        m_, pi_, gp_ = match_contrast(hi, cal)
        yv = m_["y"].values
        sweep[str(cal)] = {"n_pairs": int(len(pi_[0])),
                           "auc_citation_pct": round(float(auc(yv, m_["cit"].values)), 4),
                           "auc_after_density": round(float(
                               auc(yv, m_["r_after_density"].fillna(0.5).values)), 4)}
    out["caliper_sweep"] = sweep
    print("\n[2] caliper sweep:", json.dumps(sweep), flush=True)

    m, pair_idx, gap = match_contrast(hi, CALIPER)
    out["task2_contrast"] = contrast_report(m, pair_idx, gap)
    out["task2_contrast"]["caliper"] = CALIPER
    print("[2] contrast:", json.dumps(out["task2_contrast"], indent=1)[:700], flush=True)

    y = m["y"].values
    mf = m.copy()
    for c in ["r_after_density", "v2"] + [c for c in HEAD2HEAD if c in mf.columns]:
        if mf[c].isna().any() and c not in BASE_COLS:
            mf[c] = mf[c].fillna(mf[c].median())
    S = mf[["r_after_density", "v2", "cit"]].to_numpy(float)
    d = boot_draws(y, S, pairs=pair_idx)
    dp = boot_draws(y, S, pairs=None)      # papers instead of pairs, as a looser second opinion
    out["task2_axis"] = {
        "r_after_density": {"auc": round(float(auc(y, S[:, 0])), 3), "ci": ci(d[:, 0]),
                            "ci_paper_level_bootstrap": ci(dp[:, 0])},
        "originator_axis_v2": {"auc": round(float(auc(y, S[:, 1])), 3), "ci": ci(d[:, 1]),
                               "ci_paper_level_bootstrap": ci(dp[:, 1])},
        "citation_pct_MATCH_CHECK": {"auc": round(float(auc(y, S[:, 2])), 4), "ci": ci(d[:, 2]),
                                     "ci_paper_level_bootstrap": ci(dp[:, 2]),
                                     "_note": "the pair bootstrap holds the matched pairs together, "
                                              "so this CI is tight by construction; the residual "
                                              "citation advantage is 0.002 of AUC either way"},
        "_note": "AUC > 0.5 means the axis is HIGHER for papers with a high influential-citation "
                 "ratio, the direction the paper predicts.",
    }
    print("[2] axis on contrast:", json.dumps(out["task2_axis"]), flush=True)

    # per field-year direction, to show it is not one stratum driving things
    per = {}
    for (t, yr), s in m.groupby(["topic", "yr"]):
        if s["y"].nunique() == 2 and len(s) >= 40:
            per[f"{t} {yr}"] = {"n": int(len(s)),
                                "auc": round(float(auc(s["y"].values,
                                                       s["r_after_density"].fillna(0.5).values)), 3)}
    out["task2_axis"]["per_field_year"] = per
    out["task2_axis"]["per_field_year_frac_above_half"] = round(
        float(np.mean([v["auc"] > 0.5 for v in per.values()])), 3)

    # partial Spearman over ALL top-decile papers
    sub = hi.dropna(subset=["r_after_density"])
    pc, raw, pv = partial_spearman(sub["r_after_density"].values, sub["ratio"].values,
                                   sub["cit"].values)
    rng = np.random.default_rng(SEED)
    dr = []
    for _ in range(1000):
        i = rng.integers(0, len(sub), len(sub))
        dr.append(partial_spearman(sub["r_after_density"].values[i], sub["ratio"].values[i],
                                   sub["cit"].values[i])[0])
    subrr = sub.copy()
    subrr["rr"] = subrr.groupby(["topic", "yr"])["ratio"].rank(pct=True)
    pc2, raw2, pv2 = partial_spearman(subrr["r_after_density"].values, subrr["rr"].values,
                                      subrr["cit"].values)
    out["task2_partial_spearman"] = {
        "n": int(len(sub)),
        "raw_spearman_axis_vs_ratio": round(raw, 4),
        "partial_spearman_given_citation_pct": round(pc, 4),
        "ci_1000_boot": [round(float(v), 4) for v in np.percentile(dr, [2.5, 97.5])],
        "p_value": float(f"{pv:.3g}"),
        "within_field_year_ranked_ratio": {
            "raw": round(raw2, 4), "partial": round(pc2, 4), "p_value": float(f"{pv2:.3g}")},
        "spearman_ratio_vs_citation_pct": round(float(
            stats.spearmanr(sub["ratio"], sub["cit"]).statistic), 4),
    }
    print("[2] partial spearman:", json.dumps(out["task2_partial_spearman"])[:400], flush=True)

    # ============================================================ 3. HEAD TO HEAD
    full = [c for c in HEAD2HEAD if c in mf.columns and mf[c].notna().all()]
    out["task3_head_to_head"] = score_block(y, mf, full, pairs=pair_idx)
    beat = {k: v["auc"] for k, v in out["task3_head_to_head"].items()
            if k != "cit" and v["ci"][0] > 0.5}
    out["task3_head_to_head"]["_positive_control"] = {
        "features_whose_CI_clears_0.5": beat,
        "_why": "the contrast is not pure noise: some features do separate it above chance, so a "
                "near-chance or below-chance result for after_density is not a power problem"}
    print("\n[3] head-to-head (full coverage):",
          json.dumps({k: v["auc"] for k, v in out["task3_head_to_head"].items() if "auc" in v}),
          flush=True)

    # sparse-coverage competitors (the Kelly features were only ever computed for the nominated
    # papers plus a reference sample), evaluated on their own support, unit = paper
    sparse = {}
    for c in [x for x in HEAD2HEAD if x in mf.columns and mf[x].isna().any()]:
        s = mf[mf[c].notna()]
        if len(s) < 60 or s["y"].nunique() < 2:
            sparse[c] = {"n": int(len(s)), "note": "too little coverage to score"}
            continue
        blk = score_block(s["y"].values, s, [c])
        blk[c]["coverage_of_contrast"] = round(float(len(s) / len(mf)), 3)
        blk[c]["MATCH_CHECK_auc_citation_pct_on_this_subset"] = round(
            float(auc(s["y"].values, s["cit"].values)), 3)
        blk[c]["_caveat"] = ("scored on a small non-matched subset: pairs are broken by the missing "
                             "values, so the citation control is only approximate here")
        sparse[c] = {**blk[c], "after_density_on_same_subset": blk["r_after_density"]["auc"]}
    out["task3_sparse_coverage"] = sparse
    print("[3] sparse-coverage competitors:",
          json.dumps({k: v.get("auc") for k, v in sparse.items()}), flush=True)

    # ============================================================ sensitivity
    sens = {}
    for nm, pool in [("min_20_citations", hi[hi["citation_count"] >= 20]),
                     ("years_le_2023", hi[hi["yr"] <= 2023]),
                     ("min_50_citations_years_le_2022",
                      hi[(hi["citation_count"] >= 50) & (hi["yr"] <= 2022)])]:
        m2, pi2, gp2 = match_contrast(pool, CALIPER)
        y2 = m2["y"].values
        S2 = m2[["r_after_density", "v2"]].fillna(0.5).to_numpy(float)
        d2 = boot_draws(y2, S2, pairs=pi2)
        sens[nm] = {"n_pairs": int(len(pi2[0])),
                    "MATCH_CHECK_auc_citation_pct": round(float(auc(y2, m2["cit"].values)), 4),
                    "auc_after_density": round(float(auc(y2, S2[:, 0])), 3), "ci": ci(d2[:, 0]),
                    "auc_axis_v2": round(float(auc(y2, S2[:, 1])), 3),
                    "median_ratio_hi_arm": round(float(m2.loc[m2.y == 1, "ratio"].median()), 4),
                    "median_ratio_lo_arm": round(float(m2.loc[m2.y == 0, "ratio"].median()), 4)}
    # a harder split: top vs bottom DECILE of the ratio, still citation-matched
    hi_d = hi.copy()
    hi_d["rr"] = hi_d.groupby(["topic", "yr"])["ratio"].rank(pct=True)
    pos, neg, gp = [], [], []
    for _, s in hi_d.groupby(["topic", "yr"]):
        top, bot = s[s["rr"] >= 0.90], s[s["rr"] <= 0.10]
        if len(top) < 5 or len(bot) < 5:
            continue
        C = np.abs(top["cit"].values[:, None] - bot["cit"].values[None, :])
        ri, cj = linear_sum_assignment(C)
        k = C[ri, cj] <= CALIPER
        pos += list(top.index[ri[k]])
        neg += list(bot.index[cj[k]])
    md = pd.concat([hi_d.loc[pos].assign(y=1), hi_d.loc[neg].assign(y=0)]).reset_index()
    pid = (np.arange(len(pos)), np.arange(len(pos)) + len(pos))
    Sd = md[["r_after_density", "v2"]].fillna(0.5).to_numpy(float)
    dd = boot_draws(md["y"].values, Sd, pairs=pid)
    sens["decile_split"] = {"n_pairs": int(len(pos)),
                            "MATCH_CHECK_auc_citation_pct": round(float(
                                auc(md["y"].values, md["cit"].values)), 4),
                            "auc_after_density": round(float(auc(md["y"].values, Sd[:, 0])), 3),
                            "ci": ci(dd[:, 0]),
                            "auc_axis_v2": round(float(auc(md["y"].values, Sd[:, 1])), 3)}
    out["sensitivity"] = sens
    print("\n[sens]", json.dumps(sens, indent=1), flush=True)

    (HERE / "influential_citations.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("\nwrote", HERE / "influential_citations.json")


if __name__ == "__main__":
    main()
