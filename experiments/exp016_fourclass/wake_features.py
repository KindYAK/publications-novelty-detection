#!/usr/bin/env python3
"""New-angle features: is a paper the FOUNDER of its neighborhood, or just a resident of a hot one?

Raw after_density (our lead feature) confounds the two: in a hot subfield EVERY paper has a dense wake.
Fix candidates, computed against each paper's own top-K semantic clique over the full 442K corpus:

  excess_wake   = own r_after_density − mean(r_after_density of top-K neighbors)   («веду ли Я свою округу»)
  wake_lag      = median(neighbor year) − own year        (founder came BEFORE his clique: positive lag)
  first_mover   = share of top-K clique published strictly AFTER the paper          (global, not per-topic)

Evaluate on (a) gold earth-vs-popular (baseline after_density 0.759) and (b) the open-corpus agent labels
(baseline 0.415) and (c) hi-impact agent subset (baseline 0.613). Saves wake.json + fig/wake_fix.png."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from explore import load_gold, norm  # noqa: E402
from allcorpus_index import AllCorpusIndex  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "fig"; FIG.mkdir(exist_ok=True)
K = 50


def boot_auc(y, s, n=3000, seed=0):
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan"), float("nan"), int(len(y))
    auc = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return auc, lo, hi, int(len(y))


def main():
    ix = AllCorpusIndex()
    row = {norm(a): j for j, a in enumerate(ix.ids)}
    yr = pd.to_numeric(pd.Series(ix.year), errors="coerce").values

    earth, popd, under = load_gold()
    lab = json.loads((HERE / "agent_labels.json").read_text())["papers"]
    cand = {c["id"]: c["_stratum"] for c in json.loads((HERE / "candidates.json").read_text())}
    targets = sorted({norm(a) for a in list(earth) + list(popd)} | {r["id"] for r in lab})
    targets = [a for a in targets if a in row]
    tr = np.array([row[a] for a in targets])
    print(f"targets: {len(targets)} papers; computing top-{K} cliques over {len(ix.ids):,} …")

    Q = ix.E[tr]                                   # (T,1536)
    S = Q @ ix.E.T                                 # (T,N) — ~700MB, fine
    feats = {}
    for t, (a, r) in enumerate(zip(targets, tr)):
        s = S[t]
        top = np.argpartition(-s, K + 1)[:K + 1]
        top = top[top != r][:K]
        nb_o = ix.orig[top]; nb_y = yr[top]
        own_o = ix.orig[r]; own_y = yr[r]
        feats[a] = {
            "excess_wake": own_o - np.nanmean(nb_o) if np.isfinite(own_o) else np.nan,
            "wake_lag": (np.nanmedian(nb_y) - own_y) if np.isfinite(own_y) else np.nan,
            "first_mover": np.nanmean(nb_y > own_y) if np.isfinite(own_y) else np.nan,
            "raw": own_o,
        }
    del S
    F = pd.DataFrame(feats).T

    # cohorts
    me = [norm(a) for a in earth if norm(a) in F.index]
    mp = [norm(a) for a in popd if norm(a) in F.index]
    gold_y = pd.Series([1] * len(me) + [0] * len(mp), index=me + mp)
    L = {r["id"]: r for r in lab}
    ng_ids = [r["id"] for r in lab if cand.get(r["id"]) != "existing_gold" and r["id"] in F.index]
    ng_y = pd.Series([1 if L[a]["label"] == "originator" else 0 for a in ng_ids], index=ng_ids)
    # hi-impact CORPUS-ONLY (no gold contamination) — the cleanest fame-controlled test
    hi_ids = [a for a in ng_ids if np.isfinite(ix.impact[row[a]]) and ix.impact[row[a]] >= 0.90]
    hi_y = pd.Series([1 if L[a]["label"] == "originator" else 0 for a in hi_ids], index=hi_ids)

    cohorts = [("gold: earth vs popular", gold_y), ("agent: открытый корпус", ng_y),
               ("agent: hi-impact\n(corpus-only)", hi_y)]
    cols = [("raw", "after_density (raw)"), ("excess_wake", "excess_wake"),
            ("wake_lag", "wake_lag"), ("first_mover", "first_mover")]
    res = {}
    for cname, yy in cohorts:
        res[cname] = {}
        sub = F.loc[[i for i in yy.index if i in F.index]]
        yv = yy.loc[sub.index].values
        for c, disp in cols:
            res[cname][disp] = [round(v, 3) if np.isfinite(v) else None for v in boot_auc(yv, sub[c].values)]

    fig, ax = plt.subplots(figsize=(9.6, 4.6), constrained_layout=True)
    w = 0.2
    colors = {"after_density (raw)": "#8a8f9c", "excess_wake": "#1d7a44", "wake_lag": "#2c6fb0", "first_mover": "#e0a020"}
    for k, (c, disp) in enumerate(cols):
        xs = [i + (k - 1.5) * w for i in range(len(cohorts))]
        vals = [res[cn][disp][0] or 0 for cn, _ in cohorts]
        los = [(res[cn][disp][0] or 0) - (res[cn][disp][1] or 0) for cn, _ in cohorts]
        his = [(res[cn][disp][2] or 0) - (res[cn][disp][0] or 0) for cn, _ in cohorts]
        ax.bar(xs, vals, w, yerr=[los, his], capsize=3, color=colors[disp], label=disp)
    ax.axhline(0.5, color="#333", ls="--", lw=1)
    ax.set_xticks(range(len(cohorts)))
    ax.set_xticklabels([f"{cn}\n(n={res[cn]['after_density (raw)'][3]})" for cn, _ in cohorts], fontsize=9)
    ax.set_ylim(0.2, 1.0); ax.set_ylabel("AUC → оригинатор (95% CI)", fontsize=9.5)
    ax.set_title("Чинит ли нормировка на окрестность провал на открытом корпусе?", fontsize=10.5)
    ax.legend(fontsize=8.5, ncol=4, loc="upper right")
    plt.savefig(FIG / "wake_fix.png", dpi=120, bbox_inches="tight"); plt.close()

    (HERE / "wake.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("saved wake.json + fig/wake_fix.png")


if __name__ == "__main__":
    main()
