#!/usr/bin/env python3
"""exp008 — quake detection validated across 10 arXiv topics + quake classifier.

Per topic (exp004 corpora; arXiv ids encode YYMM -> quarterly resolution):
  1. embed abstracts (text-embedding-3-small, cached)
  2. quarterly energy distance between consecutive 2-quarter windows
  3. quake score = robust z within topic; detection = z >= 2
  4. validate against KNOWN events (BERT, GPT-3, DDPM, Stable Diffusion, ChatGPT...)
  5. endogenous vs exogenous: displacement-vector max-alignment of window papers

Then a tiny leave-one-topic-out classifier (logistic on [z_shift, dispersion_delta,
volume_growth]) for "is this a quake quarter", trained on the hand-labeled events.
"""
import json
import sys
import re
from pathlib import Path

import numpy as np
import pandas as pd

EXP4 = Path(__file__).resolve().parent.parent / "exp004_multi_topic"
EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EXP8 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP5))
import run_exp  # noqa: E402  (embed_texts with cache)

TOPICS = ["diffusion_models", "transformers", "gans", "neural_machine_translation",
          "few_shot_meta_learning", "reinforcement_learning", "federated_learning",
          "object_detection", "knowledge_distillation", "graph_neural_networks"]

# hand-labeled exogenous/endogenous shocks (quarter granularity, event -> expected quake
# in the following 2-4 quarters as the literature reacts)
KNOWN = {
    "transformers": ["2018Q4", "2019Q1", "2023Q1", "2023Q2"],          # BERT; ChatGPT
    "diffusion_models": ["2020Q3", "2020Q4", "2022Q3", "2022Q4"],      # DDPM; Stable Diffusion
    "neural_machine_translation": ["2017Q3", "2017Q4", "2018Q1"],      # Transformer
    "few_shot_meta_learning": ["2020Q2", "2020Q3"],                    # GPT-3
    "gans": ["2019Q1", "2019Q2"],                                      # StyleGAN/BigGAN era
}


def quarter(pid):
    m = re.match(r"(\d{2})(\d{2})", str(pid))
    if not m:
        return None
    y, mo = 2000 + int(m.group(1)), int(m.group(2))
    if not (1 <= mo <= 12) or y < 2010 or y > 2026:
        return None
    return f"{y}Q{(mo-1)//3 + 1}"


def energy(A, B, rng, m=300):
    a = A[rng.choice(len(A), min(m, len(A)), replace=False)]
    b = B[rng.choice(len(B), min(m, len(B)), replace=False)]
    return float(2 * (1 - a @ b.T).mean() - (1 - a @ a.T).mean() - (1 - b @ b.T).mean())


def main():
    rng = np.random.default_rng(0)
    rows = []
    for t in TOPICS:
        pp = pd.read_parquet(EXP4 / t / "papers.parquet")
        tcol = "title" if "title" in pp.columns else pp.columns[1]
        acol = "abstract" if "abstract" in pp.columns else None
        texts = (pp[tcol].fillna("") + ". " + (pp[acol].fillna("") if acol else "")).str[:1500].tolist()
        emb = run_exp.embed_texts(texts, f"exp008_quake_{t}_n{len(texts)}", batch=400)
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)
        q = pp["paper_id"].map(quarter)
        ok = q.notna().values
        emb, q = emb[ok], q[ok].values

        qs = sorted(set(q))
        series = []
        for i in range(2, len(qs)):
            prev = np.isin(q, qs[max(0, i - 2):i])
            cur = q == qs[i]
            if prev.sum() < 60 or cur.sum() < 30:
                continue
            ed = energy(emb[prev], emb[cur], rng) * 1000
            disp = float(np.linalg.norm(emb[cur] - emb[cur].mean(0), axis=1).mean())
            # endogeneity: displacement-vector alignment of best-aligned window paper
            d = emb[cur].mean(0) - emb[prev].mean(0)
            d /= np.linalg.norm(d) + 1e-10
            off = emb[prev | cur] - emb[prev].mean(0)
            endo = float(np.max(off @ d / (np.linalg.norm(off, axis=1) + 1e-10)))
            series.append({"topic": t, "q": qs[i], "shift": ed, "disp": disp,
                           "n": int(cur.sum()), "endo": endo})
        s = pd.DataFrame(series)
        if len(s) < 8:
            continue
        med, mad = s["shift"].median(), (s["shift"] - s["shift"].median()).abs().median()
        s["z"] = (s["shift"] - med) / (1.4826 * mad + 1e-9)
        s["disp_d"] = s["disp"].diff()
        s["vol_g"] = s["n"].pct_change()
        rows.append(s)
        det = s[s["z"] >= 2]["q"].tolist()
        known = KNOWN.get(t, [])
        hit = [k for k in known if k in det or any(abs(int(k[:4]) - int(d[:4])) * 4 +
               (int(k[-1]) - int(d[-1])) in (-1, 0, 1) for d in det)]
        print(f"{t:28s} quarters={len(s):3d}  detected z>=2: {det}")
        if known:
            print(f"{'':28s} known events: {known} -> matched {len(hit)}/{len(known)}")

    allq = pd.concat(rows, ignore_index=True)
    allq["label"] = [int(r["q"] in KNOWN.get(r["topic"], [])) for _, r in allq.iterrows()]

    # leave-one-topic-out classifier on labeled topics
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    lab = allq[allq["topic"].isin(KNOWN)].dropna(subset=["z", "disp_d", "vol_g"])
    feats = ["z", "disp_d", "vol_g"]
    aucs = []
    for hold in KNOWN:
        tr, te = lab[lab.topic != hold], lab[lab.topic == hold]
        if te["label"].nunique() < 2:
            continue
        m = LogisticRegression(max_iter=1000).fit(tr[feats], tr["label"])
        aucs.append((hold, roc_auc_score(te["label"], m.predict_proba(te[feats])[:, 1]), len(te)))
    print("\nLeave-one-topic-out quake classifier (z, disp_delta, vol_growth):")
    for h, a, n in aucs:
        print(f"  held-out {h:28s} AUC={a:.3f} (n={n})")
    if aucs:
        print(f"  mean AUC = {np.mean([a for _, a, _ in aucs]):.3f}")

    allq.to_parquet(EXP8 / "quake_topics.parquet")
    print(f"\nsaved {EXP8/'quake_topics.parquet'}")


if __name__ == "__main__":
    main()
