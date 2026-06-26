#!/usr/bin/env python3
"""Verify agent 'credit-stolen' candidates in corpus; bin into STILL-forgotten (low citpct now) vs
REMEMBERED (high citpct now). Keep high-originator, strong-anticipation ones for both report lists."""
from pathlib import Path
import pandas as pd
from explore import load_corpus, load_gold

DATA = Path(__file__).resolve().parent.parent.parent / "data/processed/v3/dataset_v3.parquet"
CAND = [
    # (id, prefigured/credit_to, confidence)
    ("2009.06857", "RETRO / retrieval-pretraining", "strong"),
    ("1912.10165", "GPT-3 prompting / NL-task-description zero-shot", "strong"),
    ("2010.00747", "CLIP (image-text contrastive objective)", "strong"),
    ("1911.03584", "ViT (self-attention = convolution)", "strong"),
    ("1805.00613", "DETR (detection as set prediction)", "strong"),
    ("1806.08730", "T5 (all tasks as QA/text-to-text)", "moderate"),
    ("1712.00409", "Kaplan scaling laws", "moderate"),
    ("1911.12543", "prompt engineering / AutoPrompt", "moderate"),
    ("1802.05751", "ViT / iGPT (transformers for images)", "moderate"),
    ("1707.00683", "FiLM (feature-wise modulation = CBN)", "moderate"),
    ("2106.02039", "Decision Transformer (RL as sequence modeling)", "moderate"),
    ("2006.06666", "CLIP (text-supervised visual features)", "moderate"),
    ("1711.11575", "DETR (attention replaces NMS)", "weak"),
    ("1605.09673", "CondConv / dynamic convolutions", "weak"),
    ("1810.12348", "CBAM / spatial attention", "weak"),
    ("1806.02847", "GPT-2 (LM as zero-shot solver)", "weak"),
    ("1711.02604", "kNN-LM (ANN retrieval over hidden states)", "weak"),
    ("1803.02893", "SimCSE (contrastive sentence embeddings)", "weak"),
    ("1809.10853", "Pre-LN Transformer (Xiong 2020)", "moderate"),
]


def main():
    df = load_corpus().drop_duplicates("aidn").set_index("aidn")
    earth, popd, under = load_gold()
    gset = set(earth) | set(popd) | set(under)
    tt = pd.read_parquet(DATA, columns=["arxiv_id", "title"])
    tmap = dict(zip(tt["arxiv_id"].astype(str), tt["title"]))
    rows = []
    for aid, arrow, conf in CAND:
        if aid not in df.index:
            print(f"  {aid:11s} [{conf:8s}] NOT-IN-CORPUS  ({arrow})")
            continue
        r = df.loc[aid]
        rows.append((r["cit"], r["r_after_density"], aid, int(r["yr"]), conf,
                     aid in gset, tmap.get(aid, "")[:42], arrow))
    print(f"\n{'citpct':>6s} {'orig':>5s} {'arxiv':11s} {'yr':>4s} {'conf':8s} {'bin':14s} title -> credit")
    print("-" * 112)
    for c, o, aid, yr, conf, ingold, name, arrow in sorted(rows):
        b = "STILL-forgot" if c <= 0.55 else "REMEMBERED" if c >= 0.85 else "mid"
        if ingold:
            b += "(in-gold)"
        print(f"{c:>6.2f} {o:>5.2f} {aid:11s} {yr:>4d} {conf:8s} {b:14s} {name:42s} -> {arrow}")


if __name__ == "__main__":
    main()
