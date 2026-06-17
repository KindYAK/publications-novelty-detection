# exp014 — Forgotten pioneers of the earth-quakers (did similar work first, unnoticed)

**Date**: 2026-06-17
**Data**: 442K arXiv abstract embeddings (exp011) + citations + `prior_nov` (exp011 v3) + the 97
blind expert earth-quakers (exp012). For each earth-quaker E, find PRIOR papers (1–8y before)
with high abstract cosine similarity to E but low citations = candidate "forgotten pioneers."

## Part A — how often does an earth-quaker have a similar-but-unnoticed predecessor?

| sim ≥ | % earth-quakers w/ ≥1 similar prior | % w/ ≥1 *forgotten* (cit pct ≤ 50%) prior | median forgotten/eq |
|--:|--:|--:|--:|
| 0.62 | 88% | 73% | 2 |
| 0.66 | 73% | 39% | 0 |
| 0.70 | 43% | 9% | 0 |
| 0.75 | 9% | 1% | 0 |
| 0.80 | 3% | 0% | 0 |

**Earth-quakers have almost no near-duplicate predecessors** (3% at sim ≥ 0.80) — consistent with
them being genuine ground-openers. "Forgotten pioneers" only appear in bulk once the similarity
bar is loosened to topic-adjacency (0.62–0.66).

## The catch — most loose-threshold "forgotten pioneers" are artifacts
Inspecting the high-similarity hits, three failure modes dominate:
1. **Same-wave / versioned successors**: the "anticipators" of *SAM 2* (2024) are 2023 papers
   *about the original SAM* — followers of SAM-v1, not anticipators of SAM 2. Same for DINOv2.
2. **Embedding false-friends**: *"Image Denoising via Multi-scale Nonlinear Diffusion"* (PDE image
   diffusion) flagged as anticipating *Latent Diffusion* (generative) — the word "diffusion" collides.
3. **Citation-data errors**: *NeRF* (2020) shows as "0 citations" in our dump (a Semantic-Scholar/
   OpenAlex gap) and so falsely appears as a "forgotten pioneer" of 3D Gaussian Splatting. NeRF is
   one of the most-cited vision papers — not forgotten.

## Genuine anticipations (≥3y before, sim ≥ 0.68, low cit, after manual reading)
Filtering to a real time gap removes the same-wave artifacts: only **8 earth-quakers / 11
candidates** survive, and of those only a handful pass a human sniff-test, e.g.:
- *Agglomerative Attention* (2019, 0 cit) → **Mamba** (2023) — efficient/linear attention, ignored.
- *Unsupervised Pre-Training of Image Features* (2019, 9 cit) → **DINOv2** (2023) — self-supervised
  visual features before DINOv2.
- *A Generative Model of Group Conversation* (2017, 6 cit) → **Generative Agents** (2023), 6y early.

So **genuine forgotten pioneers exist but are rare and need human verification** — the romantic
"someone did it first and was ignored" is mostly a similarity/citation artifact at this granularity,
not a robust, automatically-minable phenomenon.

## Part B — could a publication-day signal have caught them? **No.**

| group | pub-day novelty `prior_nov` (median) | citations |
|---|--:|--:|
| earth-quakers | 0.389 | ~99th pct |
| forgotten pioneers | 0.355 | 30th pct |
| corpus (all) | 0.372 | — |

At submission, a forgotten pioneer and the earth-quaker it anticipated are **indistinguishable on
novelty** (0.355 vs 0.389 — both ≈ the corpus median 0.372). What diverged was **downstream
attention** (citations: 30th vs 99th pct), which is not observable at publication. So the forward
track *cannot* separate the eventual winner from the forgotten one at pub-time — only the field's
later citations do. This is the project thesis made concrete: **novelty ≠ impact, and the gap is
attention, not anything detectable in the paper at submission.**

## Limitations / a clean v2 would need
Author disambiguation (independent group vs same-lineage precursor), corrected citation counts
(NeRF-type gaps), and manual reading of the short genuine list. Abstract-similarity + earlier-date
over-captures same-wave and false-friend pairs.

## Files
```
find.py        # threshold sweep + Part A/B  -> forgotten.parquet
genuine.py     # post-filter to >=3y-gap genuine anticipations (no re-embedding)
```
