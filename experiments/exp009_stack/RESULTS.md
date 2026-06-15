# exp009 — The Total Method: Stacking Everything, plus the Rhetoric Discovery

**Date**: 2026-06-12
**Corpus**: 5,234 embedding-topic ACL papers
**API cost**: ~$2 (5,221 nano claim-extraction calls; the stack itself is free)
**Protocol**: target = citation percentile within year; leave-one-year-out (LOYO) across
2019–2022 (the judge-covered years); features rank-normalized within year; reported number
= weighted within-year Spearman of out-of-fold predictions. No year predicts itself.

## Finding 1 — Stacking works, and parsimony beats kitchen-sink

| model (ridge, LOYO OOF) | within-year r |
|---|--:|
| geometry alone (exp001 pipeline) | +0.135 |
| geometry + 3 LLM judges (exp006 fusion) | +0.193 |
| + lead_years (trend feature) | +0.222 |
| + flow_speed | **+0.227** |
| all 20 features | +0.205 (noise hurts) |
| hindsight ceiling (+ pioneer, convergence) | +0.257 |

`lead_years` (exp008's "years ahead of your topic's trajectory") is the **#2 feature by
ridge weight** (0.106), behind only the geometry pipeline (0.117) and ahead of both LLM
judges. The trend-prediction-as-feature idea is load-bearing. Trend features alone, fully
free: +0.109 ≈ geometry alone.

## Finding 2 — CLAIMED novelty: rhetoric out-predicts geometry (the discovery)

One nano call per paper on the authors' OWN opening text (title + abstract/intro start;
2,791 from local fulltext, 2,430 from abstracts): `claim_strength` 0–100 (incremental
framing → "first ever / new paradigm"), `hedging` 0–100, `claimed_contrib` text.

- **claim_strength is nearly orthogonal to measured novelty** (ρ = +0.12 with geometric
  pre-novelty): what authors claim and where the paper actually sits in idea-space are
  different dimensions.
- **Yet it out-predicts every geometric signal**: within-year r = **+0.249** alone
  (geometry +0.135; the best citation-free timing signal +0.174). Hedging costs: −0.132.
- Robust: stable across eras (+0.22 in 2010–2015, +0.25 in 2016–2021), survives within
  new-method papers only (+0.22 — not a contribution-type proxy, though types differ:
  new-method claims 58/100 on average, applications 29, surveys 10).
- Quadrants (2010–2021, median citations): **LOUD PIONEER 18 ≥ OVERCLAIMER 15 ≫
  HUMBLE PIONEER 8 ≈ QUIET INCREMENT 6.** At matched measured novelty, claiming roughly
  doubles citations. *Novelty does not speak for itself.*
- Interpretation caveat: claim_strength is read by an LLM from real abstract text, so it
  partly encodes "this reads like a strong paper" (writing quality, confidence, seniority),
  not pure rhetoric. It is causal (text-only at publication) but **gameable** — as a
  ranking signal it rewards bold writing (Goodhart risk if ever used as an incentive).
  A couple of credit/citation outliers in the corpus metadata also remain (e.g. one 2021
  "8,301-citation" similarity-measures paper that is clearly a data artifact).

## Finding 3 — The final stack: +0.307

| model | within-year r |
|---|--:|
| best causal w/o claims | +0.227 |
| **+ claim_strength + hedging** | **+0.307** (bootstrap 95% CI [0.268, 0.348]) |

8 features: ref_pipeline, 3 RAG judges, lead_years, flow_speed, claim_strength, hedging.
Every input computable on publication day. Detectors (OOF, 2019–2022, vs per-year base
rates): top-decile hit rate **22.7%** (2.3× random); bottom-20% flag precision 35.0%
(+15pp over base), recall 28.7%. On 2012–2019 (no judges available there), geometry +
trend + claims reaches **+0.272** vs +0.08 for geometry alone.

Project trajectory of the honest number: +0.11 (exp006 audit of exp001) → +0.135
(geometry, clean protocol) → +0.195 (judge fusion) → +0.227 (trend) → **+0.307 (rhetoric)**.

## Files

```
stack.py              # feature table + LOYO stack evaluation -> stack_table.parquet
gen_claims.py         # authors' claim language extraction (nano) -> claims/{pid}.json
claims_analysis.py    # claimed-vs-measured quadrants + stack test -> claims.parquet
```

## Addendum — Specialized gold/trash detectors (separate classifiers)

Separate logistic classifiers per target beat one shared regression on precision@k
(LOYO OOF, 2019–2022):

| detector | AUC | precision@5% flag | precision@10% | base rate |
|---|--:|--:|--:|--:|
| GOLD (top-10% cited), CORE+FACETS | 0.657 | 26.0% | 23.7% | 10% |
| TRASH (bottom-20%), ALL features | 0.621 | 36.0% | 31.3% | 22% |

Asymmetric feature usefulness: facet novelties help GOLD (claim_strength dominates,
nov_mechanism adds); cheap metadata helps TRASH (fulltext length is the single
strongest trash feature — short papers die; workshop/shared-task venue flags add).
HGB underperforms logistic at this sample size (1,955).

## Addendum 2 — The 90% precision quest (time-staged detectors + OpenAlex features)

Clarification vs exp006's "86.5% trash precision": that number was within-year flagging of
"<=19 citations" papers at base rate ~74% (+12pp lift). The numbers below are much stronger
in lift terms and use explicit observation stages. Key data fix: OpenAlex omits zero-cit
years from counts_by_year — zero-filling them for papers WITH an OA record (and keeping
"has no OA record" as a feature, since absence itself predicts obscurity) was worth more
than any model change.

Final operating points (logistic, LOYO 2019-2021, OOF; "stage" = what the detector sees):

| target | stage | flag rate | precision | recall | base |
|---|---|--:|--:|--:|--:|
| GOLD (top-10% within yr) | +2y citations | 1-2% | **100%** | 11-21% | 10% |
| GOLD | +2y | 5% | 87% | 44% | 10% |
| GOLD | +1y | 1% | 89% | 10% | 10% |
| GOLD | publication day | 10% | 28% | 28% | 10% |
| TRASH_abs (<=5 cit) | +2y | 1-5% | **89%** | 2-11% | 40% |
| TRASH_abs | +2y | 10% | 83% | 21% | 40% |
| TRASH (bottom-20% within yr) | +2y | 5% | 70% | 16% | 23% |

Conclusions: (1) GOLD detection is essentially solved given 1-2 years of early signal —
early citation leadership + bold claims + judges = 100% precision short lists. (2) Absolute
trash reaches ~90%; *relative* bottom-20% plateaus at ~70% — separating "bottom 20%" from
"20th-40th pct" is noise-dominated; no semantic signal cracks it. (3) On publication day
alone the ceiling stays modest (gold 26-28% @ small flags) — time is information.

## Addendum 3 — Venue tier as a citation-free outcome

Predicting main-venue acceptance (ACL/EMNLP/NAACL/EACL/TACL/CL/Findings vs workshops,
2018-2023, base 23%) from publication-day semantic+rhetoric features: **AUC 0.764**
(claim_strength alone 0.736; judge 0.656; geometry 0.59; lead_years ~0.49). Peer review
agrees with our features — mostly with the rhetoric ones. Caveat: claim style is partly
venue *genre* (workshop papers are framed modestly), so this overstates pure quality signal.

## Addendum 4 — F1-optimized detectors (target was F1 >= 0.75: met on both)

Protocol: LOYO 2019-2021 OOF; decision thresholds/flag-rates tuned on TRAINING years only.
Stages tN = the detector sees N years of post-publication citations (outcome = settled
~5-7y citation status, so even t3 forecasts 2-4 years ahead).

| target | best F1 | P / R | recipe |
|---|--:|---|---|
| GOLD (top-10% within year) | **0.751** | 75.1% / 75.1% | t3, HGB, train-tuned flag rate |
| GOLD, t2 | 0.718 | 71.8 / 71.8 | one year less signal costs 0.03 |
| TRASH_abs (<=5 cit) | **0.780** | 67.3% / 92.7% | t2, balanced logistic, prob threshold |
| TRASH relative (bottom-20%) | 0.593 | 46.3 / 82.6 | t2 — intrinsically noise-limited |
| GOLD_abs (>=100 cit) | 0.677 | 67.0 / 68.5 | t3, ensemble |

Why 0.9+ is not reachable honestly: it requires precision AND recall ~90%, but the
outcome label itself is noisy at the boundary (5-vs-6 citations; 89th-vs-90th percentile
are coin flips). The F1 ceiling is set by outcome noise, not by features.

## Addendum 5 — Can precision>=90% AND F1>=0.75 hold at once? (PR geometry, expanded years)

Algebra: at precision 0.90, F1>=0.75 requires recall >= 64.3%. Tested honestly with the
best feature set (semantics + ref-age + OA metadata + early-citation trajectory),
ensemble of logistic + 2 HGB, LOYO out-of-fold. Expanding the evaluation to 2015-2021
(n=3,428, no judges) roughly doubled positives and smoothed the curves vs the
judge-limited 2019-2021 set.

**GOLD (top-10% within year), at precision>=90%:**

| stage (sees) | capability max recall | F1 there | deployable (train-pinned) |
|---|--:|--:|---|
| t1 (+1y cit) | 25.5% | 0.398 | P=89.4% R=24.3% F1=0.383 |
| t2 (+2y cit) | 53.0% | 0.670 | P=88.0% R=53.0% F1=0.662 |
| **t3 (+3y cit)** | **61.7%** | **0.733** | **P=89.4% R=61.2% F1=0.726** |

F1-max point for gold t3 = 0.767 (at P=80%, R=74%). Adding LLM judges, a Mukherjee
hotspot indicator, and isotonic calibration each moved P90 recall by <1pp (62.0%, F1 0.735).

**TRASH_abs (<=5 cit), at precision>=90%:** recall collapses to ~3% (F1<0.07) — the
≤5-citation boundary is too noisy to sustain 90% precision; F1-max is 0.717 at P=58%.
The only high-precision trash slice is rule-based (no OA record + zero early citations +
workshop venue → ~85% precision at low recall).

**Verdict (honest):** precision>=90% AND F1>=0.75 do **not** hold simultaneously.
- GOLD reaches F1=0.73-0.74 at P=90% (recall ~62%) — *just* short of 0.75; or F1=0.767 at P=80%.
- TRASH cannot do both (90% precision only at ~3% recall).
The ceiling is set by **outcome-label noise** (papers at the 89th vs 90th percentile, or
5 vs 6 citations, are coin-flips) and by genuine **late-bloomers** invisible at t3, not by
features. Pinning P>=90% and maximizing recall (the requested fallback) gives gold ~62%.

## Addendum 6 — New signal: Mukherjee-2017 reference-age hotspot (small lift here)

Fetched reference publication years from OpenAlex (2-hop, 3,071 papers with >=5 resolved
refs). Mean ref-age 6.5y, CoV 1.05 — matching Mukherjee et al.'s reported hotspot center.
But the predictive lift in THIS corpus is small: on the publication-day (t0) gold detector,
adding ref-age + team size moved F1-max only 0.322 -> 0.325. Likely because a single-venue,
single-topic corpus (ACL embeddings) compresses the reference-age variance that drives the
effect across all of science. Reported as a near-null: a canonical cross-field signal that
does not transfer to a narrow within-field ranking task.

## Addendum 7 — Operating-points table requested (GOLD at P>=90%; TRASH at P>=90% and P>=75%)

Expanded years 2015-2021, stage t3 (+3y citations), ensemble, LOYO OOF. Deployable =
threshold pinned on training years only.

| detector | floor | capability (P / R / F1) | deployable (P / R / F1) |
|---|---|---|---|
| GOLD top-10% | P>=90% | 90% / 61.7% / 0.733 | 89.4% / 61.2% / 0.726 |
| TRASH <=5 cit | P>=90% | 90% / 1.6% / 0.031 | (won't transfer; ~67% / 4.5%) |
| TRASH <=5 cit | P>=75% | 75% / 46.5% / 0.575 | 73.8% / 45.7% / 0.565 |
| TRASH bottom-20% | P>=90% | 100% / 1.1% / 0.022 | (won't transfer; ~82% / 3.2%) |
| TRASH bottom-20% | P>=75% | 75% / 30.0% / 0.429 | 74.4% / 27.8% / 0.404 |

Reading: GOLD is the usable high-precision detector (90% precision, 62% recall). For TRASH,
90% precision is effectively unusable (~2-5% recall and the threshold doesn't even transfer);
at 75% precision TRASH becomes practical (catch ~46% of <=5-cit papers, or ~28% of the
within-year bottom 20%).
