# exp010 — Citation Trajectories from OpenAlex: How Papers Age

**Date**: 2026-06-12
**Data**: OpenAlex `counts_by_year` for 3,756 corpus papers (DOI batch lookup, free API,
99.7% hit rate). **Window caveat**: OpenAlex returns only the last 10 calendar years, so
papers published before ~2016 have truncated early curves — all aging claims below use
2016–2019 papers (full life covered); earlier cohorts shown only as anecdote.

## Why: an alternative outcome to "total citations"

Total citations conflate *how much* and *when*. Shape features per paper:
`peak_lag` (years to citation peak), `late_share` (fraction earned in second half of
window), `sustain` (last-2-years rate vs peak). Archetypes: FLASH (early peak, >60%
decay), EVERGREEN, RISER, SLEEPER (late peak after weak start). Corpus mix (≥10 windowed
citations, n=1,347): EVERGREEN 730, FLASH 572, SLEEPER 27, RISER 18.

## Finding 1 — Rhetoric is a short-horizon currency

Claim strength (exp009) predicts *total* citations (+0.25) — but it predicts *aging*
negatively: on 2016–2019 papers, r(claim_strength, late_share) = **−0.114**, while
measured geometric novelty has exactly **0.001** correlation with aging.

| framing (within-year pct) | flash rate | sustain |
|---|--:|--:|
| loud (claim ≥70) | 48% | 0.21 |
| quiet (claim ≤30) | 42% | 0.26 |

**Bold claims buy early citations; they do not buy longevity.** Combined with exp009:
the rhetoric premium is real but front-loaded — a nice, publishable nuance that total-
citation studies cannot see.

## Finding 2 — Taxonomy and aging: an honest near-null

On the bias-free 2016–2019 cohort the geometry taxonomy barely affects curve shape
(TRAILBLAZER 45% flash vs ME-TOO 51%; late_share identical at 0.42). The dramatic
contrast visible in the 2014–2018 cohort (30% vs 57%) is mostly the truncation artifact.
Where a paper *sits* predicts how much it gets cited (exp007), not *when*.

## Finding 3 — Forgotten pioneers stay forgotten (in citations)

Almost none of the exp008 forgotten-pioneer candidates clear even 10 windowed citations —
their semantic vindication (the field arrived at their spot) never converts into delayed
citations. True van-Raan sleeping beauties are extremely rare here (27/1,347); *semantic*
anticipation and *citation* awakening are different phenomena. This sharpens the
forgotten-pioneers story: the credit really does go elsewhere, permanently.

## Files

```
fetch_openalex.py   # DOI batch fetch -> openalex_counts.parquet (3,756 papers)
trajectories.py     # shape features + archetypes + cross-checks -> trajectories.parquet
```
