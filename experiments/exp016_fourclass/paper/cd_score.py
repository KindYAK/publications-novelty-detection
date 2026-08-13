#!/usr/bin/env python3
"""Score the disruption index on the main contrast and compare it with the after-density axis.

Input is cd_index.parquet from fetch_cd.py, which resolved each nominated paper to OpenAlex and
counted, over its citers, how many cite none of its references (n_i) and how many cite at least L of
them (n_j). We report DI_nok = (n_i - n_j) / (n_i + n_j) for L = 1 and L = 5, i.e. the CD index with
the n_k term omitted.

Two coverage problems are measured rather than hidden, because both are documented failure modes of
this indicator and both are present here:

  ZERO-REFERENCE RECORDS. A focal paper whose OpenAlex record lists no references has n_j = 0 by
  construction, so DI = +1 regardless of what the paper did. Holst et al. (2026) show this drives a
  substantial part of the measured disruption decline. We report the full set and the subset with at
  least one indexed reference separately.

  TRUNCATED CITER LISTS. Citers are paged to a cap, so heavily cited papers are scored on a sample
  of their audience rather than all of it, and the cap correlates with fame.

Writes cd_score.json.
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

HI, B = 0.90, 4000


def boot_auc(y, s, seed=0, b=B):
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


def paired_delta(y, a, b_, seed=1, b=B):
    """Delta = AUC(a) - AUC(b_) on the same resampled papers; one-sided p that the delta is <= 0."""
    rng = np.random.default_rng(seed)
    y, a, b_ = np.asarray(y), np.asarray(a, float), np.asarray(b_, float)
    d = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b_[i]))
    d = np.array(d)
    lo, up = np.percentile(d, [2.5, 97.5])
    return (round(float(roc_auc_score(y, a) - roc_auc_score(y, b_)), 3),
            round(float(lo), 3), round(float(up), 3), round(float((d <= 0).mean()), 3))


def main():
    D = pd.read_parquet(HERE / "cd_index.parquet")
    D = D[D["ok"].fillna(False).astype(bool)].set_index("aidn")
    corp = load_corpus().drop_duplicates("aidn").set_index("aidn")
    earth, popd, _ = load_gold()

    rows = []
    for aid, y in [(a, 1) for a in earth] + [(a, 0) for a in popd]:
        if aid in D.index and aid in corp.index:
            r = D.loc[aid]
            rows.append({"aidn": aid, "y": y, "cit": corp.loc[aid, "cit"],
                         "ad": corp.loc[aid, "r_after_density"],
                         "n_refs": r["n_refs"], "trunc": bool(r["truncated"]),
                         "DI1": r["DI1_nok"], "DI5": r["DI5_nok"]})
    g = pd.DataFrame(rows).dropna(subset=["DI1"])
    hi = g[g["cit"] >= HI].reset_index(drop=True)

    out = {"n_resolved": int(len(D)), "n_in_contrast": int(len(hi)),
           "n_pos": int(hi["y"].sum()),
           "zero_reference_share": round(float((hi["n_refs"] == 0).mean()), 3),
           "truncated_share": round(float(hi["trunc"].mean()), 3), "auc": {}, "delta": {}}

    subsets = {"all": hi, "with_references": hi[hi["n_refs"] > 0].reset_index(drop=True)}
    for name, s in subsets.items():
        if len(s) < 30 or s["y"].nunique() < 2:
            continue
        out["auc"][name] = {"n": int(len(s)), "n_pos": int(s["y"].sum())}
        for col, key in [("DI1", "DI1_nok"), ("DI5", "DI5_nok"),
                         ("ad", "after_density"), ("cit", "citations")]:
            v = s[col]
            ok = v.notna().values
            if ok.sum() < 30:
                continue
            a, lo, up = boot_auc(s["y"].values[ok], v.values[ok])
            out["auc"][name][key] = {"auc": a, "ci": [lo, up], "n": int(ok.sum())}
        for col, key in [("DI1", "DI1_nok"), ("DI5", "DI5_nok")]:
            m = s[col].notna() & s["ad"].notna()
            if m.sum() >= 30:
                d, lo, up, p = paired_delta(s["y"].values[m], s["ad"].values[m], s[col].values[m])
                out["delta"].setdefault(name, {})[key] = {
                    "after_density_minus_this": d, "ci": [lo, up], "p_one_sided": p,
                    "n": int(m.sum())}

    (HERE / "cd_score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
