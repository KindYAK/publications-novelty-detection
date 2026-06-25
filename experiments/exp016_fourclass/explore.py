#!/usr/bin/env python3
"""exp016 — UNIFIED 4-class method, step 1: match the golden buckets into the corpus and measure
the headline discrimination: can a CITATION-FREE model separate expert EARTH-QUAKERs from expert
POPULAR-DERIVATIVEs *among high-cited papers* — exactly where raw citations are at chance?

Gold:
  EARTH-QUAKER       exp012/expert_buckets.json   (paradigm shifters)
  POPULAR-DERIVATIVE exp016/gold_buckets.json     (heavily-used tools/benchmarks/variants)
  UNDERRATED         exp016/gold_buckets.json     (prescient but under-recognized)
Popular-derivative is DEDUPED against earth-quakers (contested picks like BERT/ResNet/ViT go to
earth-quaker, the focused panel).

Citation-free feature inputs (STRUCT_PURE): frac_after, prior_nov, after_density, n_before.
Neighbor-citedness inputs (STRUCT, no OWN cite): + nbr_mean/p90/max, after_cit.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
EXP11 = HERE.parent / "exp011_arxiv_seismo"
EXP12 = HERE.parent / "exp012_citation_allowed"
CATS = {"cs.CL": "cs_CL", "cs.CV": "cs_CV", "cs.LG": "cs_LG", "cs.AI": "cs_AI"}
PURE = ["frac_after", "prior_nov", "after_density", "n_before"]
STRUCT = ["frac_after", "nbr_mean", "nbr_p90", "nbr_max", "prior_nov", "after_density", "after_cit", "n_before"]


def norm(a):
    return re.sub(r"v\d+$", "", str(a).strip())


def load_corpus():
    frames = []
    for topic, cat in CATS.items():
        f = EXP11 / f"pioneer_{cat}_v3.parquet"
        if not f.exists():
            print("MISSING", f)
            continue
        d = pd.read_parquet(f).dropna(subset=["frac_after"]).copy()
        d["topic"] = topic
        d["citation_count"] = pd.to_numeric(d["citation_count"], errors="coerce").fillna(0)
        d["cit"] = d.groupby("yr")["citation_count"].rank(pct=True)
        for c in STRUCT:
            if c in d:
                d[f"r_{c}"] = d.groupby("yr")[c].rank(pct=True)
        d["aidn"] = d["arxiv_id"].map(norm)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    # a paper can sit in two topic files; keep the highest-cit copy, remember it's multi-topic later
    df = df.sort_values("citation_count", ascending=False).drop_duplicates("aidn").reset_index(drop=True)
    return df


def load_gold():
    eq = json.loads((EXP12 / "expert_buckets.json").read_text())
    gd = json.loads((HERE / "gold_buckets.json").read_text())
    earth, popd, under = {}, {}, {}
    for cat, papers in eq.items():
        if cat.startswith("_"):
            continue
        for aid, *_ in papers:
            if aid != "?":
                earth[norm(aid)] = cat
    for cat, block in gd.items():
        if cat.startswith("_"):
            continue
        for aid, *_ in block.get("popular_derivative", []):
            if aid != "?":
                popd.setdefault(norm(aid), cat)
        for aid, *_ in block.get("underrated", []):
            if aid != "?":
                under.setdefault(norm(aid), cat)
    # DEDUP: contested picks (in both earth-quaker and popular-derivative) -> earth-quaker
    contested = set(popd) & set(earth)
    for a in contested:
        popd.pop(a, None)
    under_contested = (set(under) & set(earth)) | (set(under) & set(popd))
    for a in under_contested:
        under.pop(a, None)
    print(f"gold ids: earth-quaker {len(earth)}, popular-derivative {len(popd)} "
          f"(dropped {len(contested)} contested), underrated {len(under)} (dropped {len(under_contested)})")
    return earth, popd, under


def main():
    df = load_corpus()
    earth, popd, under = load_gold()
    idx = df.set_index("aidn")
    in_corp = set(df["aidn"])

    def match(g):
        return {a: t for a, t in g.items() if a in in_corp}

    me, mp, mu = match(earth), match(popd), match(under)
    print(f"matched into {len(df)}-paper corpus: earth {len(me)}/{len(earth)}, "
          f"popular-deriv {len(mp)}/{len(popd)}, underrated {len(mu)}/{len(under)}\n")

    df["cls"] = "ordinary"
    df.loc[df["aidn"].isin(mu), "cls"] = "underrated"
    df.loc[df["aidn"].isin(mp), "cls"] = "popular_derivative"
    df.loc[df["aidn"].isin(me), "cls"] = "earth_quaker"

    print("=== impact (within-year citation pct) by gold class ===")
    for c in ["earth_quaker", "popular_derivative", "underrated", "ordinary"]:
        s = df.loc[df["cls"] == c, "cit"]
        print(f"  {c:20s} n={len(s):6d}  median cit-pct={s.median():.1%}  "
              f">=90%:{(s >= .90).mean():.0%}  <=50%:{(s <= .50).mean():.0%}")

    # ---- HEADLINE: earth-quaker (1) vs popular-derivative (0), among HIGH-CITED (matched impact) ----
    g = df[df["cls"].isin(["earth_quaker", "popular_derivative"])].copy()
    g["y"] = (g["cls"] == "earth_quaker").astype(int)
    hi = g[g["cit"] >= 0.90].copy()  # both classes are high-impact -> citations near useless here
    print(f"\n=== HEADLINE: EARTH-QUAKER vs POPULAR-DERIVATIVE among top-10%-cited "
          f"(n={len(hi)}: {hi['y'].sum()} eq / {(1 - hi['y']).sum():.0f} pd) ===")
    print("  single-feature AUC (within-year rank-normed; >0.5 favors earth-quaker):")
    feats = ["cit"] + [f"r_{c}" for c in STRUCT]
    for c in feats:
        v = hi[c].fillna(hi[c].median())
        try:
            auc = roc_auc_score(hi["y"], v)
        except ValueError:
            auc = float("nan")
        tag = " <- citation baseline (should be ~chance)" if c == "cit" else ""
        print(f"    {c:18s} AUC={auc:.3f}{tag}")

    # leave-one-topic-out citation-free model
    print("\n  leave-one-TOPIC-out logistic AUC (train 3 topics, test 4th; pooled):")
    for name, fl in [("PURE (citation-free)", [f"r_{c}" for c in PURE]),
                     ("STRUCT (+nbr citedness)", [f"r_{c}" for c in STRUCT])]:
        pred = pd.Series(np.nan, index=hi.index)
        for t in hi["topic"].unique():
            tr, te = hi[hi["topic"] != t], hi[hi["topic"] == t]
            if tr["y"].nunique() < 2 or len(te) < 5:
                continue
            med = tr[fl].median()
            m = LogisticRegression(C=1.0, max_iter=3000).fit(tr[fl].fillna(med), tr["y"])
            pred.loc[te.index] = m.predict_proba(te[fl].fillna(med))[:, 1]
        ok = pred.notna()
        auc = roc_auc_score(hi.loc[ok, "y"], pred[ok])
        print(f"    {name:26s} AUC={auc:.3f}  (n={ok.sum()})")

    # also without the high-cit restriction (all matched eq vs pd)
    print(f"\n=== same contrast on ALL matched (no cit restriction; n={len(g)}: "
          f"{g['y'].sum()} eq / {(1 - g['y']).sum():.0f} pd) ===")
    for name, fl in [("citations only", ["cit"]),
                     ("PURE", [f"r_{c}" for c in PURE]),
                     ("STRUCT", [f"r_{c}" for c in STRUCT])]:
        pred = pd.Series(np.nan, index=g.index)
        for t in g["topic"].unique():
            tr, te = g[g["topic"] != t], g[g["topic"] == t]
            if tr["y"].nunique() < 2 or len(te) < 5:
                continue
            med = tr[fl].median()
            m = LogisticRegression(C=1.0, max_iter=3000).fit(tr[fl].fillna(med), tr["y"])
            pred.loc[te.index] = m.predict_proba(te[fl].fillna(med))[:, 1]
        ok = pred.notna()
        auc = roc_auc_score(g.loc[ok, "y"], pred[ok])
        print(f"    {name:26s} AUC={auc:.3f}")


if __name__ == "__main__":
    main()
