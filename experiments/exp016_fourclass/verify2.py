#!/usr/bin/env python3
"""Verify agent-proposed forgotten-pioneer candidates: in-corpus? originator pct? cit pct? already
in gold? Keep ones with HIGH originator (method surfaces them) that are genuine anticipations."""
from pathlib import Path
import pandas as pd
from explore import load_corpus, load_gold

DATA = Path(__file__).resolve().parent.parent.parent / "data/processed/v3/dataset_v3.parquet"
CAND = [
    ("2009.06857", "What You Need is Retrieval", "RETRO / retrieval-as-scaling", "strong"),
    ("1906.01618", "Scene Representation Networks", "NeRF (2020)", "strong"),
    ("1907.05600", "NCSN: Estimating Gradients of the Data Distribution", "DDPM / diffusion", "strong"),
    ("1906.05909", "Stand-Alone Self-Attention in Vision Models", "Vision Transformer (ViT)", "strong"),
    ("1805.01978", "Instance Discrimination (non-parametric)", "MoCo / SimCLR contrastive SSL", "strong"),
    ("1711.00937", "VQ-VAE: Neural Discrete Representation Learning", "VQGAN / DALL-E / tokenizers", "strong"),
    ("1603.08575", "Attend, Infer, Repeat (AIR)", "Slot Attention / object-centric", "strong"),
    ("1812.03828", "Occupancy Networks", "neural implicit fields", "moderate"),
    ("1810.00825", "Set Transformer (induced points)", "Perceiver / latent bottleneck", "moderate"),
    ("1808.06670", "Deep InfoMax", "contrastive SSL / InfoNCE", "moderate"),
    ("1605.09782", "Adversarial Feature Learning (BiGAN)", "BigBiGAN / gen-as-representation", "moderate"),
    ("1904.01766", "VideoBERT", "multimodal token models", "moderate"),
    ("1709.02755", "Simple Recurrent Units (SRU)", "parallel-scan recurrence / SSM", "moderate"),
    ("1609.07959", "Multiplicative LSTM", "selective state-space (Mamba)", "moderate"),
    ("1606.04671", "Progressive Neural Networks", "adapters / PEFT / continual", "moderate"),
    ("1606.04460", "Model-Free Episodic Control", "retrieval-augmented memory (kNN-LM)", "moderate"),
    ("1610.09027", "Scaling Memory-Augmented NNs (sparse R/W)", "scalable differentiable retrieval", "moderate"),
    ("1807.03819", "Universal Transformers", "looped / recurrent-depth transformers", "moderate"),
    ("1901.10430", "Lightweight and Dynamic Convolutions", "token-mixing / Hyena / conv-attn", "moderate"),
    ("1606.01933", "A Decomposable Attention Model for NLI", "attention-only encoders (pre-Transformer)", "moderate"),
    ("1711.03953", "Breaking the Softmax Bottleneck", "low-rank output / logit-head design", "weak"),
    ("1609.01704", "Hierarchical Multiscale RNNs", "dynamic chunking / tokenizer-free", "weak"),
    ("1911.00172", "kNN-LM: Generalization through Memorization", "retrieval-augmented LMs / RAG", "moderate"),
]


def main():
    df = load_corpus().drop_duplicates("aidn").set_index("aidn")
    earth, popd, under = load_gold()
    gold = {a: ("EARTH-gold" if a in earth else "PD-gold" if a in popd else "under-gold")
            for a in (set(earth) | set(popd) | set(under))}
    tt = pd.read_parquet(DATA, columns=["arxiv_id", "title"])
    tmap = dict(zip(tt["arxiv_id"].astype(str), tt["title"]))
    rows = []
    for aid, name, arrow, conf in CAND:
        if aid not in df.index:
            print(f"  {aid:11s} [{conf:8s}] NOT-IN-CORPUS   {name}")
            continue
        r = df.loc[aid]
        g = gold.get(aid, "")
        rows.append((r["r_after_density"], aid, int(r["yr"]), r["cit"], conf, g, name, arrow))
    rows.sort(reverse=True)
    print(f"\n{'origpct':>7s} {'arxiv':11s} {'yr':>4s} {'citpct':>6s} {'conf':8s} {'gold':10s} title -> prefigured")
    print("-" * 110)
    for o, aid, yr, c, conf, g, name, arrow in rows:
        flag = "  <== USE" if (o >= 0.85 and not g and conf in ("strong", "moderate")) else ""
        print(f"{o:>7.2f} {aid:11s} {yr:>4d} {c:>6.2f} {conf:8s} {g:10s} {name[:40]:40s} -> {arrow}{flag}")


if __name__ == "__main__":
    main()
