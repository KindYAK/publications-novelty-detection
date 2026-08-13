#!/usr/bin/env python3
"""Does the originator axis depend on the embedding model? Recompute it with three alternatives.

The paper's after-density is computed from OpenAI text-embedding-3-small. Text- and citation-based
views of a field are known to diverge (Xie & Waltman, 2025; Constantino et al., 2025), so a single
representation with no ablation is a fair objection. We recompute the whole axis end to end with:

  all-MiniLM-L6-v2   general-purpose sentence encoder, 384d, no scientific pretraining
  allenai/specter    scientific document encoder distilled from the citation graph, 768d
  malteos/scincl     the same idea with harder negatives sampled from the citation graph, 768d

Everything downstream is identical to the main pipeline: a 15,000-paper random anchor set per field,
the mean cosine to the m=20 nearest anchors published after the focal paper, and a within-field-year
percentile. The percentile reference is a fixed sample of REF_PER_YEAR papers per field-year rather
than the whole corpus, because the ablation only needs the focal papers embedded; the backward
control of Section 6.4 uses the same device, and Table 4 shows it reproduces the main figure.

Writes ablation_embeddings.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
DATA = EXP16.parent.parent / "data/processed/v3/dataset_v3.parquet"
sys.path.insert(0, str(EXP16))
from explore import load_corpus, load_gold, norm  # noqa: E402

MODELS = {
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "SPECTER": "allenai/specter",
    "SciNCL": "malteos/scincl",
}
CATS = ["cs.CL", "cs.CV", "cs.LG", "cs.AI"]
ANCHOR, M, REF_PER_YEAR, HI, B, SEED = 15000, 20, 400, 0.90, 4000, 0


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
    print("loading corpus ...", flush=True)
    d = pd.read_parquet(DATA, columns=["arxiv_id", "title", "abstract", "published",
                                       "source_category"])
    d["aidn"] = d["arxiv_id"].astype(str).map(norm)
    d = d.drop_duplicates("aidn").reset_index(drop=True)
    t = pd.to_datetime(d["published"], errors="coerce", utc=True).dt.tz_localize(None)
    keep = t.notna()
    d, t = d[keep].reset_index(drop=True), t[keep].reset_index(drop=True)
    d["day"] = t.values.astype("datetime64[D]").astype(np.int64)
    d["yr"] = t.dt.year.values
    d["text"] = (d["title"].fillna("") + ". " + d["abstract"].fillna("")).str.slice(0, 1200)

    corp = load_corpus().drop_duplicates("aidn").set_index("aidn")
    earth, popd, _ = load_gold()
    inc = set(corp.index)
    targets = {a for a in list(earth) + list(popd) if a in inc}

    rng = np.random.default_rng(SEED)
    plan = {}                                     # field -> (anchor idx, focal idx)
    for f in CATS:
        idx = np.where(d["source_category"].values == f)[0]
        anc = rng.choice(idx, min(ANCHOR, len(idx)), replace=False)
        want = np.isin(d["aidn"].values[idx], list(targets))
        for y in np.unique(d["yr"].values[idx]):        # percentile reference population
            cand = np.where(d["yr"].values[idx] == y)[0]
            want[rng.choice(cand, min(REF_PER_YEAR, len(cand)), replace=False)] = True
        plan[f] = (anc, idx[np.where(want)[0]])
        print(f"  {f}: {len(anc)} anchors, {len(plan[f][1])} focal", flush=True)

    need = np.unique(np.concatenate([np.concatenate(v) for v in plan.values()]))
    print(f"total texts to embed: {len(need):,}", flush=True)
    pos = {int(g): i for i, g in enumerate(need)}
    texts = d["text"].values[need].tolist()

    out = {"n_embedded": int(len(need)), "models": {}}
    y_ref = ad_ref = None
    for name, path in MODELS.items():
        print(f"\n=== {name}", flush=True)
        model = SentenceTransformer(path, device="cuda" if torch.cuda.is_available() else "cpu")
        model.max_seq_length = 256
        E = model.encode(texts, batch_size=256, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        del model
        torch.cuda.empty_cache()

        ad = np.full(len(d), np.nan)
        for f, (anc, foc) in plan.items():
            A = E[[pos[int(i)] for i in anc]]
            aday = d["day"].values[anc]
            for s0 in range(0, len(foc), 512):
                blk = foc[s0:s0 + 512]
                S = E[[pos[int(i)] for i in blk]] @ A.T
                for r, loc in enumerate(blk):
                    mask = aday > d["day"].values[loc]
                    if mask.sum() > M:
                        v = S[r][mask]
                        ad[loc] = float(v[np.argpartition(-v, M)[:M]].mean())
        d["ad_tmp"] = ad
        d["r_ad"] = d.groupby(["yr", "source_category"])["ad_tmp"].rank(pct=True)
        K = d.set_index("aidn")["r_ad"]

        me = [a for a in earth if a in inc and a in K.index]
        mp = [a for a in popd if a in inc and a in K.index]
        g = pd.DataFrame({"r_ad": pd.concat([K.loc[me], K.loc[mp]]),
                          "y": [1] * len(me) + [0] * len(mp)})
        g["cit"] = corp.loc[g.index, "cit"].values
        g["openai"] = corp.loc[g.index, "r_after_density"].values
        hi = g[(g["cit"] >= HI) & g["r_ad"].notna() & g["openai"].notna()]
        a, lo, up = boot(hi["y"].values, hi["r_ad"].values)
        dlt, dlo, dup, p = paired(hi["y"].values, hi["openai"].values, hi["r_ad"].values)
        oa = boot(hi["y"].values, hi["openai"].values)
        out["models"][name] = {"auc": a, "ci": [lo, up], "n": int(len(hi)),
                               "n_pos": int(hi["y"].sum()),
                               "openai_same_subset": {"auc": oa[0], "ci": [oa[1], oa[2]]},
                               "delta_openai_minus_this": dlt, "delta_ci": [dlo, dup],
                               "p_one_sided": p,
                               "spearman_with_openai": round(float(
                                   hi[["r_ad", "openai"]].corr(method="spearman").iloc[0, 1]), 3)}
        print(json.dumps(out["models"][name], indent=1), flush=True)
        (HERE / "ablation_embeddings.json").write_text(json.dumps(out, indent=1))

    print("\nwrote ablation_embeddings.json")


if __name__ == "__main__":
    main()
