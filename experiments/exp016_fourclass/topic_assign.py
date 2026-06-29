#!/usr/bin/env python3
"""Assign each of the ~442K arXiv papers to the 10 named topics we built in exp004 (same keyword rule:
substring match in title+abstract). Multi-label (a paper can be in several). Saves topics_map.parquet
(arxiv_id + one bool column per topic) so the demo can filter by topic instantly."""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent.parent.parent / "data/processed/v3/dataset_v3.parquet"
HERE = Path(__file__).resolve().parent

# the exact keyword lists from exp004_multi_topic/run_topics.py (the 10 topics "we created")
TOPICS = {
    "transformers": ["transformer", "self-attention", "multi-head attention", "pre-trained language model",
                     "bert", "gpt", "encoder-decoder attention", "positional encoding"],
    "reinforcement_learning": ["reinforcement learning", "policy gradient", "q-learning", "actor-critic",
                               "reward shaping", "markov decision", "deep reinforcement", "policy optimization"],
    "gans": ["generative adversarial", "gan ", "adversarial training", "generator discriminator",
             "image generation adversarial", "conditional adversarial", "wasserstein distance"],
    "graph_neural_networks": ["graph neural network", "graph convolutional", "node classification",
                              "graph attention", "message passing neural", "graph representation learning",
                              "link prediction graph"],
    "object_detection": ["object detection", "bounding box", "anchor-based", "region proposal",
                         "single-shot detector", "feature pyramid", "non-maximum suppression"],
    "neural_machine_translation": ["neural machine translation", "sequence to sequence",
                                    "encoder decoder translation", "beam search",
                                    "attention mechanism translation", "subword", "back-translation",
                                    "multilingual translation"],
    "knowledge_distillation": ["knowledge distillation", "model compression", "teacher student",
                               "network pruning", "model distillation", "quantization neural",
                               "compact model", "lightweight network"],
    "diffusion_models": ["diffusion model", "denoising diffusion", "score matching", "noise schedule",
                         "diffusion probabilistic", "score-based generative", "latent diffusion",
                         "classifier-free guidance"],
    "federated_learning": ["federated learning", "federated optimization", "privacy preserving",
                          "differential privacy", "communication efficient", "federated averaging",
                          "data heterogeneity federated"],
    "few_shot_meta_learning": ["few-shot learning", "meta-learning", "learning to learn",
                               "prototypical network", "few-shot classification", "episodic training",
                               "model-agnostic meta"],
}


def main():
    df = pd.read_parquet(DATA, columns=["arxiv_id", "title", "abstract"])
    df["arxiv_id"] = df["arxiv_id"].astype(str)
    text = (df["title"].fillna("") + " " + df["abstract"].fillna("")).str.lower()
    out = pd.DataFrame({"arxiv_id": df["arxiv_id"]})
    for topic, kws in TOPICS.items():
        m = pd.Series(False, index=df.index)
        for kw in kws:
            m |= text.str.contains(kw, regex=False, na=False)
        out[topic] = m.values
    out.to_parquet(HERE / "topics_map.parquet")
    counts = {t: int(out[t].sum()) for t in TOPICS}
    print("topic membership over", len(out), "papers:")
    for t, c in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {t:28s} {c:6d}")
    print("papers in >=1 topic:", int(out[list(TOPICS)].any(axis=1).sum()))


if __name__ == "__main__":
    main()
