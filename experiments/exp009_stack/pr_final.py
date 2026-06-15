#!/usr/bin/env python3
"""exp009 — FINAL operating points: pin precision>=90%, maximize recall.

Best feature set on expanded years (2015-2021): semantics + ref-age + OA meta + early
citation trajectory. Reports for GOLD and TRASH_abs at stages t1/t2/t3:
  (A) capability: max recall at OOF precision>=90% and the F1 there
  (B) deployable: threshold pinned to >=90% precision on TRAINING years, realized on test
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pr_expanded import build_exp, oof, YEARS, SEM, OAM, VEN, REFAGE  # noqa: E402


def capability(sub, target, floor=0.90):
    prec, rec, _ = precision_recall_curve(sub[target].values, sub["p"].values)
    ok = prec >= floor
    pairs = [(p, r) for p, r in zip(prec[ok], rec[ok])]
    if not pairs:
        return 0, 0
    r = max(rr for _, rr in pairs)
    f1 = max(2 * p * rr / (p + rr + 1e-12) for p, rr in pairs)
    return r, f1


def deployable(sub, target, floor=0.90):
    TP = FL = POS = 0
    for hold in YEARS:
        tr, te = sub[sub.year != hold], sub[sub.year == hold]
        prec, rec, thr = precision_recall_curve(tr[target].values, tr["p"].values)
        cand = [t for p, t in zip(prec[:-1], thr) if p >= floor]
        t_star = min(cand) if cand else thr[-1]
        flag = te["p"].values >= t_star
        TP += (flag & (te[target].values == 1)).sum()
        FL += flag.sum()
        POS += te[target].sum()
    P = TP / FL if FL else 0
    R = TP / POS if POS else 0
    return P, R, 2 * P * R / (P + R + 1e-12), FL


def main():
    df = build_exp()
    stages = {
        "t1": SEM + OAM + VEN + REFAGE + ["c0", "c1", "lcum1", "cpct1", "zero1"],
        "t2": SEM + OAM + VEN + REFAGE + ["c0", "c1", "c2", "lcum2", "cpct2", "zero2"],
        "t3": SEM + OAM + VEN + REFAGE + ["c0", "c1", "c2", "c3", "lcum3", "cpct3", "zero3"],
    }
    print("Target P>=90%. (F1>=0.75 needs R>=64.3% at P=90%.)\n")
    for target in ["gold", "trash_abs"]:
        print(f"=== {target.upper()} ===")
        for sname, feats in stages.items():
            sub = oof(df, [f for f in feats if f in df.columns], target)
            cr, cf1 = capability(sub, target)
            dp, dr, df1, fl = deployable(sub, target)
            print(f"  {sname}: [capability] maxR@P90={cr:.1%} (F1={cf1:.3f})   "
                  f"[deployable] P={dp:.1%} R={dr:.1%} F1={df1:.3f} (flag {fl})")
        print()


if __name__ == "__main__":
    main()
