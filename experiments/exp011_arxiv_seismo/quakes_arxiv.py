#!/usr/bin/env python3
"""exp011 — MONTHLY seismograph of all arXiv ML (442K papers, 4 categories, 2010-2025)
+ epicenter attribution validated against landmark papers.

Category-defined corpora (not keyword-filtered), so the field instrument applies.
Three quake statistics per (category, month), all vs the prior 3 months:
  shift  energy distance            (distribution displacement)
  cdisp  centroid displacement norm (mean displacement)
  nov    mean kNN novelty of the month vs prior 12 months (new-territory mass)
Quake = robust z(shift) >= 2.5.

Epicenter attribution per quake: displacement direction d = c(quake window) - c(prior 3m);
rank papers from [-6m..+2m] by cos(e - c_old, d). Validation: where do the LANDMARK papers
(word2vec, seq2seq, GANs, ResNet, transformer, BERT, GPT-3, ViT, DDPM, CLIP, latent
diffusion, LLaMA...) rank in their quake's alignment list?
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP11 = Path(__file__).resolve().parent
EXP5 = EXP11.parent / "exp005_summary_anomaly"
sys.path.insert(0, str(EXP5))

CATS = ["cs_CL", "cs_LG", "cs_CV", "cs_AI"]
LANDMARKS = {
    "1301.3781": "word2vec", "1409.3215": "seq2seq", "1406.2661": "GANs",
    "1512.03385": "ResNet", "1706.03762": "Attention Is All You Need",
    "1810.04805": "BERT", "2005.14165": "GPT-3", "2010.11929": "ViT",
    "2006.11239": "DDPM", "2103.00020": "CLIP", "2112.10752": "Latent Diffusion",
    "2302.13971": "LLaMA", "1411.1784": "cGAN", "1907.11692": "RoBERTa",
    "2203.02155": "InstructGPT", "1502.03167": "BatchNorm", "1412.6980": "Adam",
}


def month_series(dates):
    return pd.to_datetime(dates, errors="coerce", utc=True).dt.tz_localize(None).dt.to_period("M")


def energy(A, B, rng, m=300):
    a = A[rng.choice(len(A), min(m, len(A)), replace=False)]
    b = B[rng.choice(len(B), min(m, len(B)), replace=False)]
    return float(2 * (1 - a @ b.T).mean() - (1 - a @ a.T).mean() - (1 - b @ b.T).mean())


def main():
    rng = np.random.default_rng(0)
    emb_dir = EXP5 / "embeddings"
    for cat in CATS:
        meta = pd.read_parquet(EXP11 / f"meta_{cat}.parquet")
        npy = list(emb_dir.glob(f"exp011_{cat}_n*.npy"))
        if not npy:
            print(f"{cat}: embeddings not ready, skipping")
            continue
        E = np.load(npy[0]).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        mo = month_series(meta["published"])
        ok = mo.notna().values
        E, mo, meta = E[ok], mo[ok].values, meta[ok].reset_index(drop=True)
        months = sorted(set(mo))
        print(f"\n{'='*92}\n{cat}: {len(E)} papers, {months[0]}..{months[-1]}")

        rows = []
        for i in range(3, len(months)):
            cur = mo == months[i]
            prev = np.isin(mo, months[i - 3:i])
            if cur.sum() < 150 or prev.sum() < 400:
                continue
            ed = energy(E[prev], E[cur], rng) * 1000
            cd = float(np.linalg.norm(E[cur].mean(0) - E[prev].mean(0))) * 100
            rows.append({"m": months[i], "shift": ed, "cdisp": cd, "n": int(cur.sum())})
        s = pd.DataFrame(rows)
        if len(s) < 24:
            print("  too short")
            continue
        med = s["shift"].median()
        mad = (s["shift"] - med).abs().median()
        s["z"] = (s["shift"] - med) / (1.4826 * mad + 1e-9)
        s.to_parquet(EXP11 / f"seismo_{cat}.parquet")
        top = s.nlargest(8, "z")
        print("  top quake months:", ", ".join(f"{r.m}({r.z:.1f})" for r in top.itertuples()))

        # epicenter attribution for the 4 strongest quakes
        for r in s.nlargest(4, "z").itertuples():
            qi = months.index(r.m)
            quake_w = np.isin(mo, months[qi:qi + 2])
            prior_w = np.isin(mo, months[qi - 3:qi])
            c_old = E[prior_w].mean(0)
            d = E[quake_w].mean(0) - c_old
            d /= np.linalg.norm(d) + 1e-9
            wind = np.isin(mo, months[max(0, qi - 6):qi + 2])
            off = E[wind] - c_old
            al = off @ d / (np.linalg.norm(off, axis=1) + 1e-9)
            widx = np.where(wind)[0]
            order = widx[np.argsort(-al)]
            print(f"\n  QUAKE {r.m} (z={r.z:.1f}) — top aligned papers in [-6m..+1m]:")
            for j in order[:6]:
                lm = LANDMARKS.get(str(meta.loc[j, 'arxiv_id']), "")
                print(f"    cos={al[np.where(widx==j)[0][0]]:.3f} [{mo[j]}] "
                      f"{str(meta.loc[j,'arxiv_id'])} ({int(meta.loc[j,'citation_count'] or 0)}cit)"
                      f"{' <== ' + lm if lm else ''}")
            # landmark ranks
            for aid, name in LANDMARKS.items():
                hit = meta.index[meta["arxiv_id"].astype(str) == aid]
                if len(hit) and wind[hit[0]]:
                    rank = int(np.where(order == hit[0])[0][0]) + 1
                    print(f"    >> landmark {name}: rank {rank}/{wind.sum()} by alignment")


if __name__ == "__main__":
    main()
