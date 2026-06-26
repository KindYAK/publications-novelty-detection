#!/usr/bin/env python3
"""Verify candidate 'forgotten pioneer' arXiv ids against the corpus: print year, current citation
percentile, and originator (after_density) percentile. Strong forgotten pioneers should have HIGH
originator. 'Awakened' ones (vindicated) now show HIGH cit pct; 'still-forgotten' show LOW."""
from pathlib import Path

import pandas as pd

from explore import load_corpus

DATA = Path(__file__).resolve().parent.parent.parent / "data/processed/v3/dataset_v3.parquet"

# 2016+ 'idea born obscure, later prominent' cases — verify which are real + have originator signal
CAND = [
    ("2009.06857", "What You Need is Retrieval (Komatsuzaki)", "-> RETRO / retrieval-as-scaling"),
    ("1911.00172", "Generalization through Memorization: Nearest Neighbor LMs (kNN-LM)", "-> retrieval-augmented LMs / RAG"),
    ("2008.07669", "HiPPO: Recurrent Memory with Optimal Polynomial Projections", "-> S4 / Mamba state-space models"),
    ("2006.16236", "Transformers are RNNs: Fast Autoregressive Transformers (linear attention)", "-> linear attention / Mamba-era efficiency"),
    ("1610.06258", "Using Fast Weights to Attend to the Recent Past (Ba)", "-> fast weights / linear attention"),
    ("1609.09106", "HyperNetworks (Ha)", "-> weight generation / hypernets / LoRA-adjacent"),
    ("1703.01988", "Neural Episodic Control", "-> episodic / retrieval-augmented RL"),
    ("1606.03476", "Generative Adversarial Imitation Learning (GAIL)", "-> adversarial imitation / RLHF-adjacent"),
    ("1709.04905", "Model-Agnostic Meta-Learning precursors?", "-> meta-learning"),
    ("2001.04451", "Reformer: The Efficient Transformer", "-> efficient long-context attention"),
    ("1904.10509", "Generating Long Sequences with Sparse Transformers", "-> sparse/long attention"),
    ("1607.06450", "Layer Normalization", "-> ubiquitous component"),
    ("1610.02357", "Xception", "-> depthwise-separable backbones"),
    ("1709.07871", "FiLM: Visual Reasoning with a General Conditioning Layer", "-> feature-wise modulation / adapters"),
    ("1803.03635", "The Lottery Ticket Hypothesis", "-> sparse trainable subnetworks"),
    ("1606.01868", "Unifying Count-Based Exploration and Intrinsic Motivation", "-> intrinsic-motivation exploration"),
    ("1711.00937", "Neural Discrete Representation Learning (VQ-VAE)", "-> discrete latents / VQGAN / tokenizers"),
    ("1804.02767", "Bayesian/retrieval misc placeholder", "-> n/a"),
]


def main():
    df = load_corpus().drop_duplicates("aidn").set_index("aidn")
    tt = pd.read_parquet(DATA, columns=["arxiv_id", "title"])
    tmap = dict(zip(tt["arxiv_id"].astype(str), tt["title"]))
    print(f"{'arxiv':12s} {'yr':>4s} {'citpct':>7s} {'origpct':>8s}  signature")
    print("-" * 92)
    for aid, name, arrow in CAND:
        if aid in df.index:
            r = df.loc[aid]
            mark = "STRONG-orig" if r["r_after_density"] >= 0.90 else "low-orig"
            awake = "AWAKENED(now-cited)" if r["cit"] >= 0.90 else "still-low-cit" if r["cit"] <= 0.4 else "mid"
            print(f"{aid:12s} {int(r['yr']):>4d} {r['cit']:>7.2f} {r['r_after_density']:>8.2f}  "
                  f"{mark:11s} {awake:18s} {name[:42]} {arrow}")
        else:
            print(f"{aid:12s}  ---  NOT IN cs.CL/CV/LG/AI corpus --- {name[:42]}")


if __name__ == "__main__":
    main()
