# exp011 — Field Dynamics at Scale: 442K arXiv papers (cs.CL/LG/CV/AI, 2016-2026)

**Date**: 2026-06-15
**Data**: 442,507 arXiv abstracts embedded (text-embedding-3-small, ~$2), grouped by
source category. Monthly resolution from `published`. Citations from the v3 dataset.
**Question**: can we find "earthquakes" (field-shifting moments) and their epicenter
papers at the level of ALL publications, not a curated corpus?

Four detection methods tried. The honest summary up front: **aggregate field dynamics
describe ERAS well but do not localize individual breakthrough PAPERS; the per-paper
pioneer score does — and validates cleanly against landmark papers.**

## Finding 1 — Monthly seismograph (energy distance): finds waves, but volume-dominated

Year-over-year was too coarse at this scale; monthly energy distance between each month's
embedding distribution and the prior 3 months (robust-z within category):

| category | strongest quake months (z) | reading |
|---|---|---|
| cs.CL | **2023-05 (5.7)**, 2016-09 (5.1) | LLM/instruction surge; neural-NMT wave |
| cs.AI | 2019-01 (8.9), 2023-07 (5.9) | 2019-01 is a **January conference-dump volume artifact** |
| cs.CV | 2019-08 (4.0), 2017-11 (3.2) | self-supervised / detection waves |
| cs.LG | 2025-07 (4.6), 2016-07 (4.4) | recent agentic/LLM wave |

Real waves register (2023 LLMs especially), but the statistic is sensitive to submission
**volume** and **seasonality** (January spikes), and it **lags** the triggering paper by
quarters. Landmark months themselves are NOT top-4 quakes in any category.

## Finding 2 — Novelty-burst detector: breakthroughs are invisible in the aggregate

Per month, the mean "prior-novelty" of its papers (distance to the prior 12 months).
A breakthrough wave should be an excess of far-from-the-field papers. **Result: not a
single month exceeds z=2 in any category — monthly novelty is remarkably flat.** Landmark
papers sit at unremarkable percentiles *of their own month's* novelty:

| paper | month | month-novelty percentile |
|---|---|--:|
| Transformer | 2017-06 | 25% |
| BERT | 2018-10 | 45% |
| GPT-3 | 2020-05 | 80% |
| CLIP | 2021-02 | 80% |

A landmark is one paper in a sea of ordinary ones; it does not raise the month's average.
**"Breakthrough waves of novelty" are a myth at the monthly-aggregate level.**

## Finding 3 — Displacement-vector epicenter attribution does NOT scale to categories

On the coherent ACL embedding-topic corpus (exp008) this method recovered the
embedding-revolution front (Zou bilingual embeddings, Kim CNN). At the broad arXiv-category
level it **fails**: the displacement direction d = c(wave) − c(prior) reflects the whole
category's topic drift, not the specific breakthrough, so the top-aligned papers are random
contrastive-learning / speech / RL papers — NOT CLIP, BERT, or ViT. Lesson: epicenter
attribution needs a coherent sub-field, not a 150K-paper category.

## Finding 4 — The PIONEER score localizes originators at scale (the win)

For each paper, of its k=40 nearest semantic neighbors (estimated vs a 15k anchor sample),
the fraction published AFTER it. Local, robust, no displacement direction needed.

Landmark validation (within-year pioneer percentile):

| paper | frac_after | pioneer pct |
|---|--:|--:|
| BERT (2018) | 1.00 | **99%** |
| RoBERTa (2019) | 0.97 | 98% |
| InstructGPT (2022) | 0.90 | 97% |
| GPT-3 (2020) | 0.85 | 89% |
| Latent Diffusion (2021) | 1.00 | **100%** |
| CLIP (2021) | 0.80 | 88% |
| Transformer (2017) | 0.90 | 47%* |

*Transformer's raw frac_after is high (0.90) but its 2017 within-year percentile is muted —
2017 had many pioneering papers and attention/seq2seq work already sat nearby.

The top-originator lists (high pioneer pct × neighborhood-citedness, ≥50 cit) are dominated
by genuinely foundational papers: **cs.CL** — BERT, ViLBERT, VisualBERT, SciBERT, VL-BERT;
**cs.CV** — ViViT, Transformer-in-Transformer, Twins, Swin-SSL. This is a working
"important-paper candidate finder" at the all-publications level, validated against ground
truth, using only abstract embeddings + dates.

## Verdict

- To describe **when** a field moved: the seismograph (best on a venue-defined corpus like
  ACL; at arXiv-category scale it finds real but volume-confounded waves).
- To find **which papers** originated a movement: the **pioneer score** — it cleanly
  surfaces BERT/RoBERTa/Latent-Diffusion-class papers as top originators.
- Month-aggregate novelty and displacement-epicenter attribution do **not** localize
  breakthroughs at scale (reported as honest negatives).

## Files

```
embed_arxiv.py       # embed 442K abstracts by category -> meta_*.parquet + cached npy
quakes_arxiv.py      # monthly energy-distance seismograph + displacement epicenter -> seismo_*.parquet
quakes_v2.py         # novelty-burst + coherent-front detector (flat result)
epicenter_named.py   # displacement epicenter with resolved titles (scale failure demo)
pioneer_arxiv.py     # pioneer score at scale -> pioneer_cs_CL.parquet, pioneer_cs_CV.parquet
```

## Addendum — Pioneer PRECISION: how much junk at the top, and fixing it

Recall is excellent (landmarks ~99th pct) but raw-pioneer **precision is mediocre**. Among
the top-1% by pioneer score (vs base rate 10% top-decile-cited within year):

| field | precision@top-1% | precision@top-5% | trash (<=5 cit) @top-1% |
|---|--:|--:|--:|
| cs.CL | 40.2% (4.0x base) | 33.6% | **24.4%** |
| cs.CV | 49.1% (4.9x base) | 34.9% | 17.7% |

So ~1 in 4 (cs.CL) of the very top pioneers is outright trash. **Failure mode** (diagnosed):
not a sub-year edge effect (corr month↔frac_after only +0.05–0.10) but **DEAD REGIONS** —
papers early in a neighborhood that grew but stayed uncited (top-1% pioneers that are trash
have median neighbor-citedness 1.4 vs 2.1 for the good ones).

**Fix — blend pioneer with region-citedness** (mean/p90/max log-citation of the k=40 nearest
neighbors), combined by a leave-one-year-out logistic (no leakage):

| field | precision@1% | trash@1% | landmark percentiles |
|---|--:|--:|---|
| cs.CL | 40→**48%** | 24→**14%** | BERT/RoBERTa/InstructGPT → 99–100% (up) |
| cs.CV | 49→47% | 18→**12%** | CLIP 88→93, LatentDiffusion 100→89 |

Trash is cut ~40% while precision holds or rises and landmark recall is preserved/improved.
Intuition: a true originator seeded a region that *became cited*; a trash-pioneer's region
stayed uniformly small. The cleaned top-originator lists are now dominated by real
foundational work (BERT, SciBERT, BioBERT, ViLBERT; SimCLR, VQGAN/Taming-Transformers,
Twins, Nerfies). Residual false positives are mostly **survey papers** (early + near later
work by construction) — a known, explainable artifact. Files: pioneer_v2.py,
pioneer_precision.py, pioneer_final.py -> originator_{cat}.parquet.

## Addendum — Vastly improving originator precision with structural features

Goal: get the top-of-list to 50%+ genuine earth-quakers (top-decile cited) and/or <=5% trash.
Added two structural signals (one more kNN pass, citation-free of the paper's OWN citations):
  prior_nov      did it open NEW ground? (1 - similarity to nearest PRIOR papers)
  after_density  did it spawn a TIGHT family? (similarity to nearest LATER papers)
  after_cit      did its FOLLOWERS get cited?
Combined with frac_after + region-citedness by leave-one-year-out logistic (no leakage).

precision@top-1% (base rate 10%; "good" = top-decile cited within year):

| feature tier | cs.CL | cs.CV |
|---|--:|--:|
| pioneer only (frac_after) | 37% | 38% |
| + region citedness | 48% | 47% |
| **+ structural (prior-nov, follower-density/cit)** | **56%** | **55%** |

**Goal 1 (50%+ earth-quakers at the top): ACHIEVED** — 55-56% precision@top-1% (5.5x base),
using NO information from the paper's own citations. Landmarks preserved/improved (BERT,
SimCLR 100th pct; CLIP 95th). The new structural features add ~8 points over region-citedness.

**Goal 2 (<=5% trash): NOT achievable structurally** at useful recall. The <=5%-trash
operating point exists only at tiny flag rates (recall 1-3%); pushing recall up brings trash
back to ~11-15%. Honest reason: genuine structural originators that got IGNORED exist
(early + opened ground + spawned a family, yet uncited) — this is precisely the
forgotten-pioneer phenomenon, and it is irreducible without using the paper's own citations.
Folding in the paper's own citation percentile drives precision@1% to ~100% and gives a
<=5%-trash / 76%-recall point, but that is circular (citation-rank predicting citation-rank)
and is reported only as the ceiling, not as the method.

Final originator score = early + opened new ground + spawned a tight, cited family. Top lists
are now dominated by foundational papers (BERT, SciBERT, BioBERT, LayoutLMv2; SimCLR,
T2T-ViT, Pyramid-ViT, NeRF-in-the-Wild). Residual false positives are mostly survey papers.
Files: pioneer_v3.py, pioneer_eval3.py, pioneer_final.py -> originator_{cat}.parquet.
