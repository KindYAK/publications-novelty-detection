#!/usr/bin/env python3
"""Independent multi-agent validation of the backward method + honest (non-by-construction) 4-class.

Uses the 275 blind agent originator/derivative labels (agent_labels.json) to:
  (1) the GENERALIZATION GAP — after_density AUC vs agent-originator across regimes (gold → high-impact →
      open corpus). Shows the geometric signal is real on curated gold but collapses on the wild corpus.
  (2) agent-originator RATE by the method's 4 quadrants (the method's EARTH/FORGOTTEN cells are mostly
      agent-derivative).
  (3) HONEST 4-class: ground truth = agent-originator × impact (NOT by construction) → confusion vs the
      method's geometric 4-class. Fixes the 'ORDINARY precision 1.0 by construction' problem.
Also lists NEW gold originators the agents surfaced (expands the gold set)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from explore import load_corpus, load_gold  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "fig"; FIG.mkdir(exist_ok=True)
HI, THR = 0.90, 0.77
DATA = HERE.parent.parent / "data/processed/v3/dataset_v3.parquet"


def cls(o, i):
    return ("EARTH" if i >= HI and o >= THR else "POPULAR" if i >= HI
            else "FORGOTTEN" if o >= THR else "ordinary")


def main():
    df = load_corpus().drop_duplicates("aidn").set_index("aidn")
    lab = json.loads((HERE / "agent_labels.json").read_text())["papers"]
    L = {r["id"]: r for r in lab}
    cand = {c["id"]: c["_stratum"] for c in json.loads((HERE / "candidates.json").read_text())}
    ids = [a for a in L if a in df.index]
    s = df.loc[ids].copy()
    s["y"] = [1 if L[a]["label"] == "originator" else 0 for a in ids]
    s["strat"] = [cand[a] for a in ids]
    s["o"] = s["r_after_density"].fillna(s["r_after_density"].median())
    s["i"] = s["cit"]

    # (1) generalization gap
    def auc(sub):
        return roc_auc_score(sub.y, sub.o) if sub.y.nunique() > 1 else float("nan")
    earth, popd, under = load_gold()
    g = df.loc[[a for a in (list(earth) + list(popd)) if a in df.index]].copy()
    g["y"] = [1] * sum(a in df.index for a in earth) + [0] * sum(a in df.index for a in popd)
    regimes = [
        ("экспертный gold\n(earth vs popular)", roc_auc_score(g.y, g["r_after_density"].fillna(g["r_after_density"].median())), len(g)),
        ("agent на gold-срезе", auc(s[s.strat == "existing_gold"]), (s.strat == "existing_gold").sum()),
        ("agent, только\nhi-impact", auc(s[s.i >= HI]), (s.i >= HI).sum()),
        ("agent, открытый\nкорпус (non-gold)", auc(s[s.strat != "existing_gold"]), (s.strat != "existing_gold").sum()),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.2), constrained_layout=True)
    cols = ["#2c7a4b", "#2c7a4b", "#e0a020", "#c0392b"]
    bars = ax.bar(range(len(regimes)), [r[1] for r in regimes], color=cols)
    for k, r in enumerate(regimes):
        ax.text(k, r[1] + 0.015, f"{r[1]:.2f}\nn={r[2]}", ha="center", fontsize=8.5)
    ax.axhline(0.5, color="#333", ls="--", lw=1, label="случайность")
    ax.set_xticks(range(len(regimes))); ax.set_xticklabels([r[0] for r in regimes], fontsize=8.5)
    ax.set_ylim(0, 1); ax.set_ylabel("AUC after_density → ОРИГИНАТОР", fontsize=9.5)
    ax.set_title("Разрыв обобщения: citation-free сигнал РЕАЛЕН на кураторском gold,\n"
                 "но РАЗВАЛИВАЕТСЯ на открытом корпусе (независимая agent-разметка)", fontsize=10)
    ax.legend(fontsize=8)
    plt.savefig(FIG / "validate_gap.png", dpi=120, bbox_inches="tight"); plt.close()

    # (2) agent-originator rate by method quadrant
    s["quad"] = [cls(o, i) for o, i in zip(s.o, s.i)]
    order = ["EARTH", "FORGOTTEN", "POPULAR", "ordinary"]
    rate = [(q, s[s.quad == q].y.mean() if (s.quad == q).any() else 0, int((s.quad == q).sum())) for q in order]
    fig, ax = plt.subplots(figsize=(7.6, 3.8), constrained_layout=True)
    cc = {"EARTH": "#c0392b", "FORGOTTEN": "#1d7a44", "POPULAR": "#2c6fb0", "ordinary": "#9098a8"}
    ax.bar([r[0] for r in rate], [r[1] * 100 for r in rate], color=[cc[r[0]] for r in rate])
    for k, r in enumerate(rate):
        ax.text(k, r[1] * 100 + 1, f"{r[1]*100:.0f}%\nn={r[2]}", ha="center", fontsize=8.5)
    ax.set_ylabel("% реальных оригинаторов (agent)", fontsize=9.5)
    ax.set_title("Доля НАСТОЯЩИХ (agent) оригинаторов в каждой ячейке метода = точность ячейки\n"
                 "даже лучшая (EARTH) — меньше половины; FORGOTTEN — почти шум", fontsize=10)
    ax.set_ylim(0, max(20, max(r[1] * 100 for r in rate) * 1.3))
    plt.savefig(FIG / "validate_quadrant.png", dpi=120, bbox_inches="tight"); plt.close()

    # (3) honest 4-class: ground truth = agent-originator × impact (not by construction)
    def truecls(yo, i):
        return ("EARTH" if yo and i >= HI else "FORGOTTEN" if yo else "POPULAR" if i >= HI else "ordinary")
    s["true4"] = [truecls(y, i) for y, i in zip(s.y, s.i)]
    s["pred4"] = s["quad"]
    rows = []
    for c in order:
        tp = ((s.pred4 == c) & (s.true4 == c)).sum()
        fp = ((s.pred4 == c) & (s.true4 != c)).sum()
        fn = ((s.pred4 != c) & (s.true4 == c)).sum()
        P = tp / (tp + fp) if tp + fp else 0.0
        R = tp / (tp + fn) if tp + fn else 0.0
        F = 2 * P * R / (P + R) if P + R else 0.0
        rows.append((c, round(P, 2), round(R, 2), round(F, 2), int((s.true4 == c).sum())))

    # NEW originators the agents surfaced (expand gold)
    meta = pd.read_parquet(DATA, columns=["arxiv_id", "title"]); meta["arxiv_id"] = meta["arxiv_id"].astype(str)
    tmap = dict(zip(meta["arxiv_id"], meta["title"]))
    new_orig = [{"id": a, "title": str(tmap.get(a, ""))[:70], "agree": L[a]["agree"],
                 "o": round(float(s.loc[a, "o"]), 2), "i": round(float(s.loc[a, "i"]), 2), "quad": s.loc[a, "quad"]}
                for a in ids if L[a]["label"] == "originator" and cand[a] != "existing_gold"
                and L[a]["agree"] == 1]

    out = {"gap": [{"regime": r[0].replace("\n", " "), "auc": round(r[1], 3), "n": int(r[2])} for r in regimes],
           "quadrant_orig_rate": [{"cell": r[0], "pct": round(r[1] * 100, 1), "n": r[2]} for r in rate],
           "honest_4class": [{"cls": r[0], "P": r[1], "R": r[2], "F1": r[3], "n": r[4]} for r in rows],
           "new_originators": sorted(new_orig, key=lambda x: -x["i"])}
    (HERE / "validate.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("=== generalization gap (after_density AUC -> agent originator) ===")
    for r in regimes:
        print(f"  {r[0][:30]:30s} AUC={r[1]:.3f} n={r[2]}")
    print("=== honest 4-class (vs agent-derived ground truth, NOT by construction) ===")
    for r in rows:
        print(f"  {r[0]:10s} P={r[1]:.2f} R={r[2]:.2f} F1={r[3]:.2f} n={r[4]}")
    print(f"=== {len(new_orig)} new unanimous agent-originators outside gold (e.g. {[n['title'][:32] for n in out['new_originators'][:5]]}) ===")
    print("saved validate.json + fig/validate_*.png")


if __name__ == "__main__":
    main()
