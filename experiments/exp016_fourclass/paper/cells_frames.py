#!/usr/bin/env python3
"""Per-cell evaluation of the four-way typology against the citation-frame standard.

The construction-style evaluation in Section 6 fixes the negative class by sampling, so its
"ordinary" row cannot fail. This script re-runs the same four-cell assignment against labels that
contain no language model: a paper is origin-framed or instrument-framed according to how the
sentences citing it describe it, and heavily cited or not according to its within-field-year
citation percentile. The predicted cell comes from the published thresholds.

Writes cells_frames.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from explore import load_gold  # noqa: E402

TH_O = float(__import__("os").environ.get("TH_O", 0.772))   # published originator threshold
TH_I = 0.90       # published impact threshold, top decile within field and year
MIN_CITERS, MIN_FRAMED = 10, 12
B = 4000

NAMES = {(1, 1): "conceptual earthquake", (0, 1): "popular derivative",
         (1, 0): "forgotten pioneer", (0, 0): "ordinary"}


def boot_auc(y, s, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s, float)
    d = [roc_auc_score(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B))
         if y[i].min() != y[i].max()] if len(set(y)) > 1 else []
    return {"auc": round(float(roc_auc_score(y, s)), 3),
            "ci": [round(float(np.percentile(d, 2.5)), 3),
                   round(float(np.percentile(d, 97.5)), 3)], "n": int(len(y))}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 3), round(r, 3), round(f, 3)


def main():
    d = pd.read_csv(HERE / "citation_frames_open_papers.csv", dtype={"aidn": str})
    earth, popd, under = load_gold()
    gold = set(earth) | set(popd) | set(under)
    E = d[(d["citers_framed"] >= MIN_CITERS) & (d["framed"] >= MIN_FRAMED)
          & ~d["aidn"].isin(gold) & d["r_after_density"].notna() & d["cit"].notna()].copy()

    lo, hi = E["citer_orig_rate"].quantile([1 / 3, 2 / 3])
    C = E[(E["citer_orig_rate"] >= hi) | (E["citer_orig_rate"] <= lo)].copy()
    C["y_orig"] = (C["citer_orig_rate"] >= hi).astype(int)
    C["y_imp"] = (C["cit"] >= TH_I).astype(int)
    C["p_orig"] = (C["r_after_density"] >= TH_O).astype(int)
    C["p_imp"] = C["y_imp"]                      # impact is observed, not predicted

    out = {"_what": "four-cell typology against the LLM-free citation-frame standard",
           "config": {"theta_O": TH_O, "theta_I": TH_I, "min_citers": MIN_CITERS,
                      "min_framed": MIN_FRAMED, "cut_low": round(float(lo), 3),
                      "cut_high": round(float(hi), 3)},
           "n_eligible": int(len(E)), "n": int(len(C)),
           "n_origin_framed": int(C["y_orig"].sum()),
           "n_top_decile": int(C["y_imp"].sum()), "cells": {}, "strata": {}}

    for key, name in NAMES.items():
        o, i = key
        yt = ((C["y_orig"] == o) & (C["y_imp"] == i)).values
        yp = ((C["p_orig"] == o) & (C["p_imp"] == i)).values
        tp, fp, fn = int((yt & yp).sum()), int((~yt & yp).sum()), int((yt & ~yp).sum())
        p, r, f = prf(tp, fp, fn)
        rec = {"support": int(yt.sum()), "predicted": int(yp.sum())}
        if yt.sum() == 0:
            rec.update({"precision": None, "recall": None, "f1": None,
                        "note": "not testable: the pool of this standard was restricted at the outset "
                                "to papers in the top citation decile of their field and year with at "
                                "least fifty citations, so no paper below the impact threshold was scored"})
        else:
            rec.update({"precision": p, "recall": r, "f1": f})
        out["cells"][name] = rec

    for i, label in [(1, "top decile"), (0, "below top decile")]:
        S = C[C["y_imp"] == i]
        if S["y_orig"].nunique() > 1:
            out["strata"][label] = {
                "n": int(len(S)), "n_origin_framed": int(S["y_orig"].sum()),
                "after_density": boot_auc(S["y_orig"].values, S["r_after_density"].values),
                "citation_count": boot_auc(S["y_orig"].values, S["cit"].values)}

    f1s = [v["f1"] for v in out["cells"].values() if v["f1"] is not None]
    out["macro_f1_testable_cells"] = round(float(np.mean(f1s)), 3)
    name = "cells_frames.json" if abs(TH_O - 0.772) < 1e-9 else f"cells_frames_th{TH_O}.json"
    (HERE / name).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
