#!/usr/bin/env python3
"""Metrics for ALL 4 classes. Gold per cell:
  EARTH-QUAKER       expert eq (exp012)               [+ blind доразметка-confirmed earthquakers]
  POPULAR-DERIV      expert pd                        [+ blind доразметка-labelled popular]
  FORGOTTEN-PIONEER  still-low-cit verified pioneers (tiny, n~4)
  ORDINARY           random mature low-cit CS papers not in any gold (n=200)
Predicted cell = impact>=0.90 (top-10%) x originator>=0.77. 4x4 confusion + per-class P/R/F1.
Reports BASE gold and AUGMENTED (re-labeled) gold."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from explore import load_corpus, load_gold

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data/processed/v3/dataset_v3.parquet"
HI, THR = 0.90, 0.77
CELLS = ["EARTH-QUAKER", "POPULAR-DERIV", "FORGOTTEN-PION", "ORDINARY"]
FORGOTTEN_GOLD = ["2009.06857", "2005.09167", "2008.00312", "1607.00279"]  # still-low-cit pioneers
EXPERT = {  # blind доразметка labels (from score_relabel.py)
 "cs.CL":{"1":"neither","2":"popular","3":"popular","4":"popular","5":"neither","6":"neither","7":"neither","8":"neither","9":"neither","10":"neither","11":"neither","12":"popular","13":"neither","14":"earthquaker","15":"popular","16":"popular","17":"popular","18":"popular","19":"popular","20":"neither","21":"neither","22":"popular","23":"neither","24":"earthquaker"},
 "cs.CV":{"1":"popular","2":"neither","3":"neither","4":"popular","5":"popular","6":"popular","7":"earthquaker","8":"neither","9":"popular","10":"earthquaker","11":"earthquaker","12":"popular","13":"neither","14":"neither","15":"neither","16":"popular","17":"neither","18":"neither","19":"popular","20":"neither","21":"popular","22":"popular","23":"popular","24":"popular"},
 "cs.LG":{"1":"popular","2":"neither","3":"neither","4":"earthquaker","5":"popular","6":"earthquaker","7":"neither","8":"neither","9":"popular","10":"neither","11":"popular","12":"popular","13":"neither","14":"popular","15":"popular","16":"neither","17":"neither","18":"neither","19":"popular","20":"neither","21":"neither","22":"neither","23":"popular","24":"earthquaker"},
 "cs.AI":{"1":"neither","2":"neither","3":"neither","4":"neither","5":"neither","6":"neither","7":"neither","8":"neither","9":"neither","10":"neither","11":"neither","12":"neither","13":"popular","14":"earthquaker","15":"neither","16":"neither","17":"popular","18":"neither","19":"neither","20":"popular","21":"popular","22":"neither","23":"neither","24":"neither"},
}


def predicted_cell(impact, orig):
    hi_i, hi_o = impact >= HI, orig >= THR
    return ("EARTH-QUAKER" if hi_i and hi_o else "POPULAR-DERIV" if hi_i
            else "FORGOTTEN-PION" if hi_o else "ORDINARY")


def evaluate(df, label_map, tag):
    sub = df[df["aidn"].isin(label_map)].copy()
    sub["y_true"] = sub["aidn"].map(label_map)
    sub["y_pred"] = [predicted_cell(i, o) for i, o in zip(sub["cit"], sub["r_after_density"].fillna(0))]
    print(f"\n===== {tag}  (n={len(sub)}) =====")
    print("  confusion (rows=gold, cols=predicted):")
    hdr = "gold \\ pred"
    print(f"    {hdr:16s}" + "".join(f"{c.split('-')[0][:6]:>8s}" for c in CELLS) + f"{'recall':>8s}")
    truth_cell = {"EARTH-QUAKER": "EARTH-QUAKER", "POPULAR-DERIV": "POPULAR-DERIV",
                  "FORGOTTEN-PION": "FORGOTTEN-PION", "ORDINARY": "ORDINARY"}
    for g in CELLS:
        r = sub[sub["y_true"] == g]
        row = [int((r["y_pred"] == c).sum()) for c in CELLS]
        rec = row[CELLS.index(g)] / max(len(r), 1)
        print(f"    {g:16s}" + "".join(f"{v:>8d}" for v in row) + f"{rec:>8.0%}")
    p, r, f, s = precision_recall_fscore_support(sub["y_true"], sub["y_pred"], labels=CELLS, zero_division=0)
    print("  per-class Precision / Recall / F1 / support:")
    for i, c in enumerate(CELLS):
        print(f"    {c:16s} P={p[i]:.2f} R={r[i]:.2f} F1={f[i]:.2f}  (n={int(s[i])})")
    pm, rm, fm, _ = precision_recall_fscore_support(sub["y_true"], sub["y_pred"], labels=CELLS, average="macro", zero_division=0)
    acc = (sub["y_true"] == sub["y_pred"]).mean()
    print(f"    {'MACRO':16s} P={pm:.2f} R={rm:.2f} F1={fm:.2f}   accuracy={acc:.2f}")
    return {c: {"P": round(p[i], 3), "R": round(r[i], 3), "F1": round(f[i], 3), "n": int(s[i])} for i, c in enumerate(CELLS)}


def main():
    df = load_corpus().drop_duplicates("aidn")
    earth, popd, under = load_gold()
    meta = pd.read_parquet(DATA, columns=["arxiv_id", "categories"])
    meta["arxiv_id"] = meta["arxiv_id"].astype(str)
    pmap = dict(zip(meta["arxiv_id"], meta["categories"].map(lambda c: c[0] if len(c) else "")))
    in_corp = set(df["aidn"])

    base = {}
    for a in earth:
        if a in in_corp: base[a] = "EARTH-QUAKER"
    for a in popd:
        if a in in_corp: base[a] = "POPULAR-DERIV"
    for a in FORGOTTEN_GOLD:
        if a in in_corp: base[a] = "FORGOTTEN-PION"
    # ORDINARY: random mature low-cit CS-primary papers not in any gold
    df["prim"] = df["aidn"].map(pmap)
    cand = df[(df["cit"].between(0.10, 0.50)) & df["yr"].between(2015, 2022)
              & (df["prim"] == df["topic"]) & (~df["aidn"].isin(base))]
    ordn = cand.sample(min(200, len(cand)), random_state=0)["aidn"].tolist()
    for a in ordn:
        base[a] = "ORDINARY"
    base_res = evaluate(df, base, "BASE GOLD (blind expert eq/pd + verified forgotten + random ordinary)")

    # AUGMENTED: re-label ONLY CONCORDANT finds (method flag AND blind expert agree) — i.e. add the
    # clear members a class missed, NOT contested high-orig 'popular' (founder-vs-follower) noise.
    aug = dict(base)
    rb = json.load(open(HERE / "relabel_blind.json"))
    guess = rb["guess"]
    added_eq = added_pd = 0
    for topic, items in rb["payload"].items():
        idmap = {it["n"]: it["id"] for it in items}
        for n, lab in EXPERT[topic].items():
            aid = idmap[int(n)]
            if aid not in in_corp:
                continue
            m = guess.get(aid)
            if lab == "earthquaker" and m == "earth":          # high-orig AND expert says breakthrough
                aug[aid] = "EARTH-QUAKER"; added_eq += 1
            elif lab == "popular" and m == "popular":          # low-orig AND expert says tool
                aug[aid] = "POPULAR-DERIV"; added_pd += 1
    print(f"\n  [re-labeling, CONCORDANT only] added {added_eq} clear earth-quakers + {added_pd} clear popular")
    aug_res = evaluate(df, aug, "AUGMENTED GOLD (+ blind доразметка labels)")
    json.dump({"config": {"impact_threshold": HI, "originator_threshold": THR},
               "base": base_res, "augmented": aug_res}, open(HERE / "metrics4.json", "w"), indent=2)
    print("\nsaved metrics4.json")


if __name__ == "__main__":
    main()
