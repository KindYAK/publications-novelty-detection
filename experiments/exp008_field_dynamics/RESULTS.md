# exp008 — The Field as a Fluid: Flow, Quakes, and Forgotten Pioneers

**Date**: 2026-06-12
**Corpus**: 5,234 embedding-topic ACL papers (ideas6 mean-pool space)
**API cost**: $0 (everything local; award list from the public ACL wiki)
**Theme**: tricks imported from other disciplines (fluid dynamics, statistical physics,
ecology, bibliometrics), evaluated honestly. Citations used only as sanity checks.

## Finding 1 — Per-paper flow fields, DMD, and Robust-PCA: three honest negatives

| trick | import from | within-year r | verdict |
|---|---|--:|---|
| local velocity field (kNN regression on neighbor years), novelty·flow alignment | particle image velocimetry | +0.04 | too noisy at paper scale |
| DMD on yearly field centroids → proximity to predicted future state | fluid dynamics | +0.06 | 20 time points can't carry it |
| low-rank prior subspace + residual norm | Robust PCA | −0.03 | being outside the mainstream span predicts nothing |

The quadrant split goes the predicted way (high-novelty papers *with* the current: median 15
cit vs *across* it: 12) but weakly. Contrast with exp007's retrospective pioneer score
(+0.174): **you can tell who was early in hindsight, but local semantic momentum barely
extrapolates forward.**

## Finding 2 — Cluster-level flow: LEAD TIME IN YEARS (the keeper)

Stabilize the velocity estimate per topic cluster (KMeans k=40, OLS trajectory on members
published before year y, strictly causal), then project each paper's offset onto the flow
axis → **lead_years**: how many years ahead of (or behind) its own topic's trajectory a
paper sits. Interpretable in units a client understands.

- **Calibration** (the headline): binned prospective lead vs realized arrival (when the
  cluster's full-history trajectory actually passes the paper):

  | prospective lead | realized delay (median) |
  |---|--:|
  | behind (−10..−2y) | −1.2y (field already passed) |
  | ~0 (−0.5..+0.5y) | +2.2y |
  | ahead (+0.5..+2y) | +3.9y |
  | far ahead (+2..+10y) | **+7.0y** |

  Rank corr +0.58–0.67. Caveat: partly a self-consistency check (both quantities project
  onto cluster velocity; lead uses prior-only data, arrival uses all years) — it shows the
  causal estimate is *stable*, not independently validated. Independent check against the
  kNN-based pioneer score is weak (ρ=+0.05): the two timing measures see different things.
- Citations: r=+0.129 at strict coverage (45% of papers), +0.076 at loose (71%); decile
  curve monotone 5→10 median. Modest.
- Coverage is structural: golden-set papers (2010–2014) can't be scored — the corpus has
  only ~300 papers before 2014, too few prior cluster members to fit a trajectory.

## Finding 3 — The seismograph: the field's history without a single citation

Year-over-year energy distance between embedding distributions (×1000):

```
2012-2014  ████████████████████  12.7-13.7   the word2vec/embedding revolution
2015       ███████████            7.5        aftershock
2016-2022  ████                   2.6-4.5    consolidation
2023       ██████████             9.5        the LLM quake
```

Plus: a burst of **19 of 40 topic clusters born in 2015–2016** (embeddings colonizing every
subfield right after the quake), and within-year dispersion rising steadily 0.601→0.639
since 2013 (continuous diversification). Caveat: pre-2015 years have n<300, so early
energy distances are noisier.

## Finding 4 — ACL Test-of-Time awards as citation-free ground truth: underpowered

Of 10 ToT winners (papers 2009–2015), only **2** fall in the embedding-topic corpus.
Both rank high on the citation-free scores — Turian-2010: convergence 98th pct / pioneer
84th; GloVe-2014: convergence 74th / pioneer 64th — but n=2 is anecdote, not evidence.
(It does externally validate our hand-picked golden set: both are in it.)

## Finding 5 — Forgotten pioneers: 97 candidates for uncredited anticipation

Definition (geometry decides "anticipation", citations only define "forgotten"):
pioneer_pct ≥85 AND convergence >0 AND ≤cohort-median citations; credit-takers = nearest
neighbors published ≥2y later with ≥10× citations at sim >0.55.

Picks worth reading:

- **AI-KU @ SPMRL 2013** (8 cit): per-token *substitute distributions* as unsupervised
  features — contextual representations before their time. Credit: Contextual String
  Embeddings / Flair, 2018 (1,362 cit, sim 0.80).
- **"Enhancing extraction-based summarization with outside word space" 2011** (9 cit):
  pre-trained external embeddings for summarization. Credit: centroid-embedding
  summarization, 2017 (136 cit).
- **Penn @ \*SEM 2012** (3 cit): fusing two distributional word-similarity signals for
  sentence similarity. Credit: SensEmbed / NASARI 2015 (295/111 cit).

Caveats: SemEval system papers are over-represented (shared tasks sit early in soon-crowded
regions); a few credit-taker citation counts look like metadata artifacts (e.g. a ROCLING
shared-task paper at 755 cit). This is a *candidate list for human reading*, and that is
exactly its value — it's the citation-free counterpart of "sleeping beauties" bibliometrics.

## What survives for the methodology / paper

1. **Lead time in years** (cluster flow) — interpretable, causal, calibrated; the right
   *language* for talking about timing even where its citation correlation is modest.
2. **The seismograph + cluster births** — a one-figure citation-free history of the field.
3. **Forgotten pioneers** — a deliverable nobody gets from citation counts alone.
4. Honest negatives: paper-level flow alignment, DMD, subspace residual, and (from exp007)
   facet-novelty-as-predictor. Novelty *placement* is descriptive, not predictive.

## Files

```
flow.py                 # per-paper flow field + DMD + subspace -> flow_scores.parquet
flow2.py                # cluster flow, lead_years + calibration -> flow2_lead.parquet
seismograph.py          # energy-distance quakes + cluster births -> seismograph.parquet, cluster_births.parquet
award_eval.py           # ToT winners vs citation-free scores -> award_papers.parquet
forgotten_pioneers.py   # uncredited anticipation list -> forgotten_pioneers.parquet
```

## Addendum — Epicenter attribution (who caused the quakes?)

Two methods tried:
1. "Ancestors of the oddest quake papers" — **failed instructively**: breakthroughs have
   no strong predecessors; they ARE the displaced mass (ancestry came out diffuse).
2. **Displacement-vector method (works)**: d = centroid(quake years) − centroid(3 prior
   years); rank window papers by cos(e − c_old, d). For the 2013–14 quake the top of the
   list is exactly the embedding-revolution front: Bilingual Word Embeddings for PBMT
   (Zou+ 2013; #1 overall), Polyglot, Re-embedding Words, then Kim CNN (14,058 cit),
   Hellinger PCA, Relation Classification CNN. Mikolov's word2vec itself is ICLR/NIPS —
   outside the ACL corpus — so the method correctly finds its ACL adoption wave.
   For the 2023 quake the alignment scores are much lower (max cos 0.49 vs 0.62) and no
   strong early candidates exist: the epicenter (ChatGPT/LLMs) lies OUTSIDE the corpus —
   the method honestly reports an exogenous quake. Files: epicenter.py (v1), epicenter2.py.

## Addendum 2 — Quake detection does NOT transfer to keyword-filtered corpora

Validation on the 10 exp004 arXiv topic corpora (abstract embeddings, quarterly and yearly
energy distance, known events: BERT, Transformer, GPT-3, DDPM, Stable Diffusion, ChatGPT,
StyleGAN): detection recovers Stable Diffusion (diffusion 2022) and little else; a
leave-one-topic-out classifier on [z, dispersion-delta, volume-growth] gets mean AUC 0.39
(worse than chance). Diagnosis: a *keyword-defined* corpus selects papers already about the
topic, so when the revolution arrives, selection masks the displacement the seismograph
needs. The ACL corpus worked because it is venue-defined (a whole field observed over 25
years). Quake detection is a FIELD instrument, not a TOPIC instrument — itself a useful
methodological finding. Files: quake_topics.py -> quake_topics.parquet.
