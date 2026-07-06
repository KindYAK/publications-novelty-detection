#!/usr/bin/env python3
"""ORIGINATOR AXIS v2 = mean(r_after_density, r_wake_lag) — parameter-free blend of the two best
wake measurements (density of the after-wave + how far the clique's median lies in the future,
era-normalized). Tests: paired bootstrap vs after_density alone on gold, per-field stability,
Youden threshold, and honest 4-class before/after on the agent-labeled 275.
Saves axis2.json + fig/axis2_gold.png."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from explore import load_corpus, load_gold  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "fig"; FIG.mkdir(exist_ok=True)
HI = 0.90


def main():
    df = load_corpus().drop_duplicates("aidn").set_index("aidn")
    cl = pd.read_parquet(HERE / "clique_norm.parquet")
    df["r_wl"] = cl["r_wl"].reindex(df.index)
    earth, popd, under = load_gold()
    inc = set(df.index)
    me = [a for a in earth if a in inc]; mp = [a for a in popd if a in inc]
    g = df.loc[me + mp].copy(); g["y"] = [1] * len(me) + [0] * len(mp)
    ad = g["r_after_density"].fillna(g["r_after_density"].median()).values
    wl = g["r_wl"].fillna(g["r_wl"].median()).values
    v2 = (ad + wl) / 2
    y = g["y"].values

    a_ad = roc_auc_score(y, ad); a_v2 = roc_auc_score(y, v2)
    rng = np.random.default_rng(0)
    d, v2s = [], []
    for _ in range(4000):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], v2[i]) - roc_auc_score(y[i], ad[i]))
        v2s.append(roc_auc_score(y[i], v2[i]))
    p_v2 = float(np.mean(np.array(d) > 0))
    lo, hi_ = np.percentile(v2s, [2.5, 97.5])

    fields = []
    for fld in ["cs.CL", "cs.CV", "cs.LG", "cs.AI"]:
        m = g["topic"].values == fld
        if m.sum() >= 8 and len(np.unique(y[m])) > 1:
            fields.append({"field": fld, "v2": round(float(roc_auc_score(y[m], v2[m])), 3),
                           "ad": round(float(roc_auc_score(y[m], ad[m])), 3), "n": int(m.sum())})

    fpr, tpr, thr = roc_curve(y, v2)
    t2 = float(thr[np.argmax(tpr - fpr)])

    # honest 4-class before/after on agent-labeled 275
    lab = {r["id"]: r for r in json.loads((HERE / "agent_labels.json").read_text())["papers"]}
    ids = [a for a in lab if a in inc]
    s = df.loc[ids].copy()
    s["yo"] = [lab[a]["label"] == "originator" for a in ids]
    s["o1"] = s["r_after_density"].fillna(s["r_after_density"].median())
    s["o2"] = (s["o1"] + s["r_wl"].fillna(s["r_wl"].median())) / 2
    s["i"] = s["cit"]

    def four(pred_o, thr_o):
        pred = np.where((s.i >= HI) & (pred_o >= thr_o), "EARTH",
                np.where(s.i >= HI, "POPULAR", np.where(pred_o >= thr_o, "FORGOTTEN", "ordinary")))
        true = np.where(s.yo & (s.i >= HI), "EARTH",
                np.where(s.yo, "FORGOTTEN", np.where(s.i >= HI, "POPULAR", "ordinary")))
        out = []
        for c in ["EARTH", "FORGOTTEN", "POPULAR", "ordinary"]:
            tp = ((pred == c) & (true == c)).sum(); fp = ((pred == c) & (true != c)).sum()
            fn = ((pred != c) & (true == c)).sum()
            P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
            F = 2 * P * R / (P + R) if P + R else 0.0
            out.append({"cls": c, "P": round(P, 2), "R": round(R, 2), "F1": round(F, 2), "n_true": int((true == c).sum())})
        return out

    before = four(s["o1"].values, 0.77)
    after = four(s["o2"].values, t2)

    fig, ax = plt.subplots(figsize=(7.8, 4.4), constrained_layout=True)
    labels = ["after_density\n(axis v1)", "v2 = mean(after_density,\nwake_lag)"]
    vals = [a_ad, a_v2]
    ax.bar(labels, vals, color=["#8a8f9c", "#1d7a44"],
           yerr=[[0.083, a_v2 - lo], [0.081, hi_ - a_v2]], capsize=6)
    ax.text(0, a_ad + 0.09, f"{a_ad:.3f}", ha="center", fontsize=10)
    ax.text(1, hi_ + 0.012, f"{a_v2:.3f} [{lo:.2f}–{hi_:.2f}]\nP(v2>v1)={p_v2:.0%}", ha="center", fontsize=9.5)
    ax.axhline(0.5, color="#333", ls="--", lw=1)
    ax.set_ylim(0.4, 1.0); ax.set_ylabel("AUC gold: earth vs popular", fontsize=10)
    ax.set_title("Ось оригинатора v2: бленд двух wake-измерений (оба citation-free)", fontsize=10.5)
    plt.savefig(FIG / "axis2_gold.png", dpi=120, bbox_inches="tight"); plt.close()

    out = {"gold": {"ad": round(a_ad, 3), "v2": round(a_v2, 3), "v2_ci": [round(lo, 3), round(hi_, 3)],
                    "p_v2_beats_ad": round(p_v2, 3), "youden_thr_v2": round(t2, 3), "n": int(len(y))},
           "fields": fields, "four_before": before, "four_after": after}
    (HERE / "axis2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
