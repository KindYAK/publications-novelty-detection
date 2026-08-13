#!/usr/bin/env python3
"""Evaluate the originator axis against an external human reference standard: best-paper awards.

Design. Positives are arXiv papers that won a best-paper award at AAAI, ACL, CVPR, ICCV, ICML,
IJCAI, KDD, NeurIPS, SIGIR or WWW between 2016 and 2023. Controls are non-award papers drawn from
the same field and the same publication year and matched on citation percentile, so the contrast
carries no citation signal by construction. The citation baseline is reported on the same pairs and
should sit at chance; if it does not, the matching failed and nothing else in the table is readable.

This is the one label source in the paper that is human, contemporaneous and independent of us.
It is also a different construct from the nominated set: a programme committee rewards the best
paper at a conference, which is not the same question as whether a paper opened a direction. We
report it as external convergent evidence, not as ground truth for the typology.

Writes awards_eval.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
DATA = EXP16.parent.parent / "data/processed/v3/dataset_v3.parquet"
sys.path.insert(0, str(EXP16))
from explore import load_corpus, norm  # noqa: E402

K_CONTROLS, MAX_YEAR, B, SEED = 5, 2023, 4000, 0


def boot(y, s, seed=0, b=B):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s, float)
    d = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], s[i]))
    lo, up = np.percentile(d, [2.5, 97.5])
    return round(float(roc_auc_score(y, s)), 3), round(float(lo), 3), round(float(up), 3)


def paired(y, a, b_, seed=1, b=B):
    rng = np.random.default_rng(seed)
    y, a, b_ = np.asarray(y), np.asarray(a, float), np.asarray(b_, float)
    d = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b_[i]))
    d = np.array(d)
    lo, up = np.percentile(d, [2.5, 97.5])
    return (round(float(roc_auc_score(y, a) - roc_auc_score(y, b_)), 3),
            round(float(lo), 3), round(float(up), 3), round(float((d <= 0).mean()), 3))


def main():
    aw = pd.read_parquet(HERE / "awards.parquet")
    aw = aw[aw["aidn"].notna() & (aw["year"] <= MAX_YEAR)]
    corp = load_corpus().drop_duplicates("aidn").set_index("aidn")

    meta = pd.read_parquet(DATA, columns=["arxiv_id", "published", "source_category"])
    meta["aidn"] = meta["arxiv_id"].astype(str).map(norm)
    meta = meta.drop_duplicates("aidn").set_index("aidn")
    meta["yr"] = pd.to_datetime(meta["published"], errors="coerce", utc=True).dt.year

    pool = corp.join(meta[["source_category"]], how="inner")   # corp already carries yr and cit
    pool = pool[pool["yr"].notna() & pool["cit"].notna() & pool["r_after_density"].notna()]
    win = [a for a in aw["aidn"].unique() if a in pool.index]
    print(f"award papers in scorable pool: {len(win)}", flush=True)

    rng = np.random.default_rng(SEED)
    wset = set(win)
    rows, unmatched = [], 0
    for a in win:
        p = pool.loc[a]
        cand = pool[(pool["yr"] == p["yr"]) & (pool["source_category"] == p["source_category"])]
        cand = cand[~cand.index.isin(wset)]
        if len(cand) < K_CONTROLS:
            unmatched += 1
            continue
        # nearest neighbours on citation percentile, so the contrast holds reception fixed
        order = (cand["cit"] - p["cit"]).abs().sort_values()
        take = order.index[:max(K_CONTROLS * 4, K_CONTROLS)]
        take = rng.choice(np.array(take), min(K_CONTROLS, len(take)), replace=False)
        rows.append({"aidn": a, "y": 1, "grp": a})
        for c in take:
            rows.append({"aidn": c, "y": 0, "grp": a})
    g = pd.DataFrame(rows).drop_duplicates("aidn")
    g = g.join(pool, on="aidn")
    print(f"contrast: {int((g['y'] == 1).sum())} winners vs {int((g['y'] == 0).sum())} controls "
          f"({unmatched} winners dropped for want of controls)", flush=True)

    out = {"n_award": int((g["y"] == 1).sum()), "n_control": int((g["y"] == 0).sum()),
           "k_controls": K_CONTROLS, "max_year": MAX_YEAR,
           "cit_pct_median_award": round(float(g.loc[g["y"] == 1, "cit"].median()), 3),
           "cit_pct_median_control": round(float(g.loc[g["y"] == 0, "cit"].median()), 3),
           "auc": {}, "delta_vs_after_density": {}}

    scores = {"after_density": "r_after_density", "citations": "cit"}
    for extra in ["r_wl", "r_frac_after", "r_fm", "r_prior_nov", "r_n_before"]:
        if extra in g.columns:
            scores[extra.replace("r_", "")] = extra
    try:
        bt = pd.read_parquet(HERE / "baselines_text.parquet").drop_duplicates("aidn").set_index("aidn")
        for c in ["r_arts_reuse_per_term", "r_kelly_forward", "r_kelly_ratio"]:
            if c in bt.columns:
                g[c] = bt.reindex(g["aidn"])[c].values
                scores[c.replace("r_", "")] = c
    except FileNotFoundError:
        pass

    y = g["y"].values
    for name, col in scores.items():
        ok = g[col].notna().values
        if ok.sum() < 40 or len(np.unique(y[ok])) < 2:
            continue
        a, lo, up = boot(y[ok], g[col].values[ok])
        out["auc"][name] = {"auc": a, "ci": [lo, up], "n": int(ok.sum())}
        if name != "after_density":
            m = ok & g["r_after_density"].notna().values
            d, dlo, dup, p = paired(y[m], g["r_after_density"].values[m], g[col].values[m])
            out["delta_vs_after_density"][name] = {"delta": d, "ci": [dlo, dup], "p_one_sided": p,
                                                   "n": int(m.sum())}
    out["median_originator_award"] = round(float(g.loc[g["y"] == 1, "r_after_density"].median()), 3)
    out["median_originator_control"] = round(float(g.loc[g["y"] == 0, "r_after_density"].median()), 3)
    (HERE / "awards_eval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
