# exp006 — Methodology Audit: The Citation-Age Confound, and What Survives It

**Date**: 2026-06-09
**Corpus**: 5,234 embedding-topic ACL papers (exp001 corpus; all exp005 representations cached)
**API cost of this experiment**: ~$1–3 (RAG judge ~2.9K calls + 3-large re-embedding; everything else local)

## Why this experiment exists

All previous experiments (exp001–005) evaluated novelty scores with one protocol: pooled
Spearman r vs log-citations over a 2019+ test set. This experiment audits that protocol —
and the audit **overturns the headline conclusions of exp001–005**.

## Finding 1 — The citation-age confound dominated all previous results

On the 2019+ test set, **log-citations correlate r = −0.50 with publication year** (older
test papers simply had more time to accumulate citations). Any score that drifts with year
in the same direction inherits a large spurious correlation:

| score | drift: r(score, year) | pooled 2019+ r (old protocol) | **within-year r (honest)** |
|---|--:|--:|--:|
| ref_pipeline (exp001 champion) | −0.50 | +0.404 | **+0.110** |
| chunked_max (exp005 "winner") | −0.65 | +0.340 | **−0.093** |
| chunked_mean | −0.13 | +0.133 | +0.060 |
| holistic summary (the proposal) | +0.25 | −0.100 | **+0.063** |
| ideas6_mean (1-call idea list) | +0.18 | −0.036 | **+0.092** |
| ideas26_mean | +0.26 | −0.075 | +0.093 |
| abstract | +0.07 | −0.035 | +0.006 |

Mechanism: with an all-prior kNN, the prior pool **grows every year**, so distances
mechanically shrink for later papers → older test papers look "more novel" → and older
papers have more citations → manufactured positive correlation. Scores that drift the
*other* way (summaries of recent LLM-era papers look different from the pre-LLM corpus)
got manufactured **negative** correlations.

**Consequences:**
- exp001–003's celebrated r = +0.40…0.50 shrinks to **r ≈ +0.11** under within-year evaluation
  (bootstrap 95% CI on pooled mature-years estimate: [+0.09, +0.17]).
- exp005's "chunking is the irreducible ingredient" is **wrong**: chunked_max is actually a
  *length artifact* (within-year r = −0.78 with fulltext length, −0.85 with n_ideas; max-pool
  over more ideas → vector closer to the all-high corner → lower kNN distance).
- exp005's "the one-summary proposal fails (r = −0.10)" is also wrong: within-year the
  proposal is **+0.06**, and the 1-call idea list is **+0.09** — statistically about as good
  as the full chunked pipeline (+0.11). **The cheap methods were fine; the evaluation was broken.**

## Finding 2 — The "98% trash detector" was mostly flagging recent papers

Per-year base rates of ≤19 citations: 70% (2019) → 89% (2023) → **100% (2025)**. Pooled
bottom-20% flagging picks mostly recent papers (84–98% of flags from 2023+ for the drifting
scores), so its "precision" rides the base rate. Honest within-year flagging:

| score | pooled precision (old) | within-year precision | **lift vs base rate** |
|---|--:|--:|--:|
| ref_pipeline | 94.3% | 86.3% | **+4.9pp** |
| summary | 82.3% | 86.7% | **+5.2pp** |
| ideas6_mean | 82.8% | 84.6% | +3.2pp |
| chunked_max | 95.4% | 79.1% | **−2.3pp** (worse than random) |

The trash detector survives, but as a **modest +3–5pp lift**, not a 27pp one. Notably the
*cheapest* representation (one summary) gives the best honest lift.

## Finding 3 — "Local anomaly" is the wrong frame; the signal is global

k-sweep under within-year evaluation (every representation): r rises monotonically with k —
k=3: 0.03–0.07 → k=100: 0.08–0.10. The k→∞ limit, **plain cosine distance to the prior-corpus
centroid, matches the entire kNN machinery** (summary centroid-dist: +0.104). Local isolation
from nearest neighbors carries *less* signal than global distance from the field. The
"novelty = local idea-conceptual anomaly" hypothesis is inverted by the data.

Drift-free scoring variants (fixed-size prior pool, 3-year window) do not improve within-year
performance (+0.05…+0.10); the residual year-drift is genuine field topic-shift, not just
pool size.

## Finding 4 — Embedding quality is not the bottleneck

text-embedding-3-large ≈ text-embedding-3-small at every k (e.g., k=100: +0.107 vs +0.104).
Don't spend money there.

## Finding 5 — The LLM RAG-judge: orthogonal but not better; novelty ≠ impact again

New method: for each test paper, retrieve its 5 nearest *prior* papers (idea-embedding space),
show the LLM both idea sets (no titles), ask for a 0–100 novelty judgment (n=2,913, ~$0.6).

- Alone: within-year r = **+0.063** — does not beat geometry.
- But it is **almost orthogonal to geometric scores** (spearman with ref_pipeline = +0.02),
  and fusion ref_pipeline + ideas6 + judge reaches **+0.126 — the best honest number in the
  whole project** (vs +0.110 geometry-only; fusion of geometric scores alone tops out +0.116).
- Its citation curve is mildly **U-shaped**: papers judged "very derivative" AND "very novel"
  both out-cite the middle. The top band (71–100) is dominated by genuinely-unusual but niche
  work — median 10 citations, **0% reach 100+**. The 61–70 band has the best profile.
  Same lesson as the original BPI: *judged novelty finds the exotic, and the exotic is
  usually niche.*

## Honest state of the art (within-year, mature 2019–2022 citations)

| | value |
|---|--:|
| best single geometric score | +0.11 (ref pipeline; 1-call idea list +0.09 at 1/15th the cost) |
| best fusion (geometry + LLM judge) | **+0.126** |
| breakthrough detection (top-10% cited) AUC | 0.585 |
| trash flagging lift over base rate | +3–5pp |

Conceptual novelty as measured here is a **real but weak** citation signal. No representation,
pooling, embedding model, or LLM judging changes that by much — and the spectacular numbers in
exp001–005 were predominantly evaluation artifacts.

> **Update (phase 2, same day):** stronger judge models changed this picture substantially —
> see "Phase 2: the judge-model ladder" below. The honest ceiling moved from +0.13 to +0.195.

---

# Phase 2 — LLM/RAG judges at scale: model ladder, tournament, local GPU

Hardware found: idle **Tesla V100 32GB** → local open-weight judges are free. API spend for
this phase: ~$10 (mini full set ~$1, gpt-5.4 subset ~$3, tournament ~$5, misc ~$1).

## Finding 6 — Judge quality scales strongly with model capability

Same retrieval-augmented prompt (target's ideas + 5 nearest PRIOR papers' ideas, no titles),
same 1,955 mature-year papers (2019–2022), within-year Spearman:

| judge | r | runs on | cost |
|---|--:|---|--:|
| Qwen3.5-0.8B (local) | +0.059 | V100, free | $0 |
| gpt-5.4-nano | +0.081 | API | ~$0.6 |
| Gemma-4-E4B-it (local, Apr 2026) | +0.105 | V100, free | $0 |
| geometry (exp001 pipeline, reference) | +0.135 | local | — |
| gpt-5.4-mini | +0.154 | API | ~$1 |
| **Qwen3.5-9B (local, Feb 2026)** | **+0.159** | **V100, free** | **$0** |
| gpt-5.4 (600-paper subset) | +0.175 | API | ~$3 |

Two practical headlines:
- **A free local 9B (Qwen3.5-9B) beats the paid gpt-5.4-mini** and approaches gpt-5.4.
  (V100 notes: vLLM dropped Volta; plain transformers 5.10 fp16 works — the Qwen3.5 GDN
  hybrid falls back to the pure-torch path and still does ~1.2 papers/s.)
- Judges with low mutual agreement (nano↔mini ρ=0.15!) differ hugely in predictive power —
  judge capability, not prompt or protocol, is the dominant factor.

## Finding 7 — Pairwise tournament + Bradley-Terry: a negative result

7,820 same-year A-vs-B comparisons (gpt-5.4-mini, ~8 games/paper, randomized order),
Bradley-Terry per year: **+0.121** — *below* the same model's absolute 0–100 scoring (+0.154),
and it does not improve fusions. At this game count, comparison noise outweighs the
calibration benefit. (BT scores are also per-year-scale, so only within-year reads are valid.)

## Finding 8 — Fusion of geometry + judges: the honest state of the art

Signals are complementary (geometry↔mini ρ=0.27; mini↔9B ρ=0.55):

| score | within-year r | age-adj pooled (ALL cross-year pairs) |
|---|--:|--:|
| geometry alone | +0.135 | +0.134 |
| **geometry + mini + Qwen3.5-9B** | **+0.195** | **+0.196** (bootstrap CI [+0.16, +0.24]) |
| FREE variant: geometry + 9B + Gemma-4 (zero API) | +0.175 | — |

Practical detectors improve too (within-year, vs per-year base rates):
- trash flagging (bottom-20%): **+12.0pp lift** (was +5pp pre-fusion)
- top-decile hit-rate: 15.7% vs 10% random (1.6×)

## Finding 9 — The user's "all-before-the-article" concern, tested four ways

1. The SCORE always used all prior papers; never same-year-only.
2. Gap variants (1y / 2y / include-contemporaries): all within ±0.01.
3. Month-granular prior ("-1 month to -inf") on the arXiv-dated diffusion corpus:
   ≈ year-granular (−0.12 vs −0.16); the ACL corpus lacks month dates (arxiv_id mostly 'nan').
4. Age-adjusted POOLED validation (ALL cross-year pairs, citation-percentile-within-year
   target) reproduces within-year results to 3 decimals — same-year grouping hides nothing.

Also: the exp004 cross-topic claims fail the same audit — BPI's "+0.22 across 10 topics"
drops to **+0.036** within-year (drift −0.09…−0.43 per topic).

## Recommendations (methodology, for any future run)

1. **Always evaluate within-year** (or use the equivalent age-adjusted pooled protocol —
   both reported here, they agree). Never pool raw years when the score drifts with time.
2. **Report r(score, year) drift** alongside any citation correlation; treat |drift| > 0.1 as
   a red flag.
3. **Check length/count confounds** — max-pool scores are n_ideas artifacts.
4. Use **mature-citation windows** (here: 2019–2022); 2023+ citations are too young.
5. For trash detection, report **lift over the per-year base rate**, not raw precision.
6. Production recipe (best value): geometry score (1-call idea list + centroid/kNN distance)
   + a strong RAG-judge. With a 32GB GPU the judge is free (Qwen3.5-9B); the full fusion is
   +0.195 with mini ($1/2K papers) or +0.175 fully free.
7. Prefer **absolute 0–100 judging over pairwise tournaments** at realistic game budgets.

## Files

```
build_scores.py          # master per-paper score table from exp005 caches -> scores.parquet
methodology.py           # protocol comparison, drift, confounds, bootstrap CIs
fix_drift.py             # fixed-pool/windowed scoring + trash-detection audit
fusion.py                # signal fusion + k sweep
nonlinear.py             # decile curves, tail AUCs, RAG fusion
embed_large.py           # text-embedding-3-large comparison
rag_judge.py             # RAG novelty judge (any OpenAI-compatible endpoint, multi-model)
local_judge.py           # same judge on local GPU via transformers (V100-compatible)
pairwise_tournament.py   # A-vs-B games + Bradley-Terry ranking
judge_ladder_summary.py  # final ladder + fusions table
gap_sensitivity.py       # prior-pool gap sweep + age-adjusted pooled validation
month_prior_exp004.py    # month-granular prior on arXiv corpora
audit_exp004.py          # within-year audit of exp004 cross-topic claims
protocol_comparison.csv, drift_free_variants.csv, fusion_results.csv, k_sweep.csv
scores.parquet, scores_with_variants.parquet, rag_*.parquet, bt_mini.parquet
(judgment caches rag_judgments_*/ and tournament_*/ are local-only, git-excluded)
```

Local models live in /home/jovyan/ms_models (ModelScope mirrors — HF unauthenticated
rate-limits killed direct downloads). Judge throughput on the V100: 9B ≈ 1.2 papers/s.
