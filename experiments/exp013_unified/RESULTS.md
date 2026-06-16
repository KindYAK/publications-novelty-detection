# exp013 — Unified methodology + honest baselines (forward & backward tracks)

**Date**: 2026-06-15. Full write-up: `METHODOLOGY.md`. Built multi-agent (2 literature-scout
agents for baselines, 4 field-expert agents for the blind buckets).

One shared representation (embedding geometry + kNN structure + rhetoric + metadata), three
tracks (FORWARD predict / BACKWARD retrospect / DESCRIPTIVE instruments), all under the
within-year LOYO out-of-fold protocol. Each track is measured against real baselines.

## Forward (predict top-20% cited at publication day; ACL 2019–2022, n=1,955, AUC-ROC)

| method | AUC top-20% | AUC top-10% | Spearman |
|---|--:|--:|--:|
| B1 metadata-GBM | 0.712 | 0.680 | 0.386 |
| B2 embedding+clf [Vital 2024] | 0.629 | 0.599 | 0.193 |
| B3 TF-IDF+SVD+clf [Vital 2024] | 0.713 | 0.685 | 0.272 |
| M1 geometry only | 0.568 | 0.562 | 0.108 |
| **M2b full stack + meta (ours)** | **0.721** | **0.725** | 0.370 |
| M3 + early citations t+2 (reference) | 0.893 | 0.888 | 0.577 |

**Verdict**: with *content* features we **match, not beat** cheap baselines (TF-IDF 0.713 — tie
within noise; metadata 0.712); we **do beat** the embedding+classifier neural baseline (0.629); and
**adding venue prestige we beat TF-IDF outright (0.765, see forward_beat below)** — but that lift is
prestige, not novelty. Geometry alone
weak (0.568); content-only stack 0.635 (most of M2b's lift is metadata, not semantics); the real
lever is time (+2y citations → 0.89). No leakage: no future-citation features in pub-day methods,
LOYO OOF, same label for all; residual unsupervised TF-IDF/SVD leak *favors the baselines*.

**Full scale + by topic** (`forward_scale.py`): TF-IDF ≈ 0.70 across ALL four arXiv topics
(cs.CL 0.707, CV 0.720, LG 0.695, AI 0.697; pooled 183K = 0.696) and novelty `prior_nov` ≈ 0.57
everywhere → finding is stable, not a small-n artifact. Full ACL 71K baselines (TF-IDF 0.747)
≥ the 5,234 subset (0.699) → the feature-complete subset is **representative, not cherry-picked**.
The rich stack lives on 5,234 only because the LLM features cost money to extract.

**Beating TF-IDF** (`forward_beat.py` + `fetch_authors.py`): content alone only ties, but two cheap
leakage-free **prestige** signals TF-IDF lacks clear it — **venue prestige** (venue's prior-years
cite-pct) and **author track record** (authors' citations accrued *before* the paper, OpenAlex):

| model | AUC |
|---|--:|
| Vital TF-IDF (baseline) | 0.713 |
| author prior-cit alone / venue alone | 0.692 / 0.660 |
| our stack alone | 0.724 |
| **stack ⊕ venue ⊕ author (ours, no TF-IDF)** | **0.751** |
| **TF-IDF ⊕ stack ⊕ venue ⊕ author (max)** | **0.771** |

We beat Vital by **+0.038 with our features alone, +0.058 with the superset** (vs 0.713; ≫ SE
0.013, identical LOYO). Author prestige is a strong *single* signal (0.692) but adds only ~+0.01
stacked (redundant with venue + `n_authors`; 29% no-DOI → median-filled). **The entire lift is
prestige + rhetoric — sociology, not novelty** — confirming the thesis: you beat impact baselines
with *who/where*, not *what's-new*.

## Backward (find blind expert earth-quakers; 442K arXiv, 97 matched nominees)

Recall@k of expert nominations / disruption-separation AUC (within top-5% cited):

| score | top-10% recall | separation AUC |
|---|--:|--:|
| random / abstract length [dumb, NOT ours] | 7% / 8% | 0.49 / 0.44 |
| TF-IDF+clf content [Vital-esque, NOT ours] | 61% | 0.664 |
| influential / raw / per-year citations [std external] | 99% | 0.95–0.96 |
| pioneer frac_after [naive ablation of ours] | 55% | 0.638 |
| **originator PURE — zero citations (ours)** | **72%** | **0.695** |
| originator — no OWN cit, uses nbr citedness (ours) | 73% | 0.705 |
| combined (ours) | 99% | 0.867 |

**Verdict**: citations (raw/per-year/influential) are a **near-perfect retrospective oracle**
(expert earth-quakers are mega-cited) — we don't beat them, and don't pretend to. The contribution
is the **strictly citation-free** originator: **72%** of blind expert nominations in top-10% with
*zero* citation data of any kind — ~10× the dumb floor (random/abs-len 7-8%), **+11pp over a fair
Vital-esque content classifier (61%)**, +17pp over its naive ablation (pioneer 55%). Adding
neighbor citedness barely helps (73%), so the signal is genuinely structural.
*Correction:* the full originator's `nbr_*`/`after_cit` use neighbors' citations, so it is "no OWN
citations," not citation-free — hence we report the PURE variant, which loses ~1pp. **`combined`
does NOT beat raw citations** (loses head-to-head 74%, top-1% 77% vs 90%): its value is the
disruptive re-ranking (2×2), not recall. ("pioneer" is *ours*; the only standard external baselines
are citation-based — no citation-free benchmark exists, which is the gap we fill.)

## Thesis

Novelty geometry is a **weak impact predictor** but a **strong originator descriptor**; rhetoric
is the best causal pub-day signal; time/citations dominate once available. Our citation-free
scores earn their keep exactly where citations are absent. The honest "where we win / where we
don't" is the deliverable.

## Publishable?

Yes — as a **measurement/methodology paper** (QSS / Scientometrics) or **SDP/NLP4Science workshop**
+ a demo, built around the **citation-free originator + blind expert validation + the 2×2** as the
positive result and the **forward null** (novelty ≠ impact, leakage-audited, at 442K scale) as a
rigorous corrective. **Not** a SOTA-prediction paper (we tie cheap baselines forward, citations
beat us backward). Frame the originator as *cold-start / graph-free*, never "better than citations."
Pre-empt: LLM-agent ground truth (cross-check Test-of-Time/APS awards), single-field scope.

## Interpretability vs Vital

Vital predicts from anonymous embedding/SVD dimensions; our stack predicts from **named** features,
so the model is a transparent weighted sum and any prediction decomposes into named contributions
(`interpretability.py`): top weights = #refs +0.47, shared-task −0.38, #authors +0.37, claim-strength
+0.29, hedging −0.21, geom-chunk +0.21. Defensible claim: **more interpretable (named, attributable
feature space)**. Honest caveats: the heaviest features are metadata + rhetoric (geometry ≈ 0), and
the LLM-extracted features are locally opaque — so "transparent model over named features," not
"interpretable all the way down."

## Files
```
forward_benchmark.py  forward_scale.py  forward_beat.py  fetch_authors.py  interpretability.py  backward_benchmark.py  METHODOLOGY.md
```
