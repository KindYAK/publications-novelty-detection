# exp013 — Unified methodology: one representation, three tracks, honest baselines

**Date**: 2026-06-15
**Goal**: combine the experiments into a single coherent methodology, with baselines —
from the literature where they exist, hand-built where they don't — that we can be measured
against. Built and benchmarked multi-agent (two literature-scout agents for forward/backward
baselines, four field-expert agents for the blind earth-quaker buckets).

---

## 1. The shared representation layer

Every paper is reduced to the same stack of representations; each track reads a subset.

| layer | ACL corpus (5,234, full text) | arXiv corpus (442K, abstracts) |
|---|---|---|
| **embedding** | per-idea embeddings (LLM-extracted ideas) → pooled 1536-d | abstract embedding (1536-d) |
| **geometry** | novelty vs prior work: D_M, ref-pipeline, kNN distance, summary/chunk distances | (same, abstract-level) |
| **structure** | kNN neighborhood: fraction-published-after, region-citedness, opened-ground, tight-family | same (this is the arXiv-scale workhorse) |
| **rhetoric** | `claim_strength`, `hedging` (nano-extracted from text) | — |
| **facets** | `nov_problem/method/mechanism`, `recomb_atypicality` (LLM) | — |
| **metadata** | length, n_refs, n_authors, venue flags | category, year |
| **outcome** | citations (+ OpenAlex `counts_by_year`, `fwci`) | citation counts |

The first three layers are **citation-free and available at publication time**. That is the
whole point: it lets the same representation serve a forward (predict) and a backward
(retrospect) task, and lets the backward task run *without a citation graph at all*.

---

## 2. The three tracks

| track | question | target | when usable |
|---|---|---|---|
| **FORWARD** | will this paper matter? | top-20% cited within its year-cohort | at publication |
| **BACKWARD** | which past papers defined the field? | blind expert "earth-quaker" nominations | retrospective |
| **DESCRIPTIVE** | what is happening / what kind of novelty is this? | no label — instruments | any time |

All evaluation uses the **within-year, leave-one-year-out (LOYO) out-of-fold** protocol to
kill the citation-age confound (older papers have more citations purely by being older).
Publication-day methods use **no future citations**; any citation-using method is flagged.

---

## 3. FORWARD track — predict impact at publication day

**Standard task** (Vital & Thelwall 2024, arXiv:2407.19942): binary "top-20% most-cited
within publication-year cohort", metric AUC-ROC. We add AUC@top-10% and within-year Spearman.
Corpus: ACL mature years 2019–2022 (judge-covered), n=1,955, LOYO out-of-fold.

**Baselines** (reproduced on our data — published absolute AUCs are corpus-specific):
- **B1 metadata-GBM** — length, n_refs, n_authors, venue flags (Ruan/Hu family).
- **B2 embedding + classifier** (Vital 2024) — pooled 1536-d idea embedding → logistic / GBM.
- **B3 TF-IDF + SVD + classifier** (Vital 2024) — the "deceptively strong" lexical baseline.
- *(reference)* NAIP / From-Words-to-Worth, AAAI 2025 (arXiv:2408.03934), public code:
  fine-tuned LLM, NDCG@20 ≈ 0.90 on its own corpus — an upper bar we do not claim to beat.

**Results**

| method | AUC top-20% | AUC top-10% | within-yr Spearman |
|---|--:|--:|--:|
| *publication-day baselines* | | | |
| B1 metadata-GBM | 0.712 | 0.680 | **0.386** |
| B2 embedding + logistic [Vital24] | 0.629 | 0.599 | 0.193 |
| B2 embedding + GBM [Vital24] | 0.599 | 0.561 | 0.143 |
| B3 TF-IDF + SVD + logistic [Vital24] | 0.713 | 0.685 | 0.272 |
| *our methods (publication-day, NO citations)* | | | |
| M1 geometry only | 0.568 | 0.562 | 0.108 |
| M2a stack, content-only (no metadata) | 0.635 | 0.633 | 0.219 |
| **M2b full stack + metadata** | **0.721** | **0.725** | 0.370 |
| *upper reference (adds 2y early citations — not pub-day)* | | | |
| M3 full stack + early citations (t+2) | 0.893 | 0.888 | 0.577 |

**Honest verdict.** At publication day, impact prediction is dominated by *cheap* signals:
TF-IDF (0.713) and venue/metadata (0.712) are strong, and our full stack (0.721) **matches but
does not beat them** (it edges them on top-10% AUC, 0.725, and ties on Spearman where metadata
is actually highest at 0.386). The +0.008 over TF-IDF is **within noise** (AUC SE ≈ 0.013 at
n=1,955) — a statistical tie. We *do* clearly beat the **embedding+classifier** method (0.629),
the neural baseline Vital & Thelwall actually advocate (+0.092). Geometry alone (0.568) is a weak
predictor — consistent with the whole project's finding that *novelty geometry does not predict
impact*. The content-only stack (0.635, no metadata) lands between raw-embedding and TF-IDF, so
**most of M2b's lift is the metadata, not the semantics**. **The real lever is time**: two years
of early citations jump AUC to 0.89. So the forward contribution is *not* a better pub-day AUC —
it is (i) parity with cheap baselines using interpretable features, (ii) a clear win over the
neural-embedding baseline, and (iii) the with-early-citations regime (GOLD detector P≥90%, exp009).
**Update (§3d): adding venue prestige + author track record, the combined model *does* beat TF-IDF
— 0.751 with our features alone, 0.771 with the superset, vs 0.713 — but the lift is entirely
prestige/rhetoric, not novelty.**

### 3a. Leakage audit (all forward methods)
- **No future-citation features** in any publication-day method (verified: only the upper-reference
  M3 adds `c0/c1/c2`). The within-year top-20% *label* uses 2026 cumulative citations — that is the
  prediction target, not a feature.
- **LOYO out-of-fold**: the classifier trains on other years and predicts the held-out year; it
  never sees held-year labels. Identical protocol + label for every method → the comparison is fair.
- **Residual leaks, all conservative for us**: TF-IDF/SVD and embedding-pooling fit their
  vocabulary/components unsupervised on the whole split (incl. the test year) — a mild leak that
  *inflates the baselines*, not us. The one caveat that is *not* in our favor: LLM-extracted
  features (judges/claims) come from models that may "know" famous papers; `claim_strength` is taken
  from the paper's own text (lower risk), and geometry — the feature most exposed to a prior-only
  vs all-papers distinction — is the *weakest* (0.568), so it cannot be driving the result.

### 3b. Does it hold at FULL SCALE and BY TOPIC? (`forward_scale.py`)
The rich stack (LLM judges/claims/facets) exists only on the 5,234 feature-complete ACL papers
*because those features are expensive LLM extractions* — not because of cherry-picking. The cheap
baselines, however, run on everything. Forward task (top-20% cited within year), LOYO OOF AUC:

**arXiv 442K, by topic** (publication-day):

| topic | n | abs-length | TF-IDF | prior_nov (novelty, pub-day-safe) |
|---|--:|--:|--:|--:|
| cs.CL | 37,392 | 0.549 | 0.707 | 0.566 |
| cs.CV | 69,190 | 0.564 | 0.720 | 0.578 |
| cs.LG | 53,469 | 0.564 | 0.695 | 0.566 |
| cs.AI | 23,683 | 0.586 | 0.697 | 0.576 |
| **pooled** | **183,734** | 0.564 | **0.696** | 0.570 |

**ACL representativeness** (same cheap baselines, 2019–2022):

| slice | n | abs-length+title+venue | TF-IDF |
|---|--:|--:|--:|
| FULL ACL 71K | 11,631 | 0.603 | 0.747 |
| feature-complete subset | 1,955 | 0.580 | 0.699 |

Two robust facts: (i) **TF-IDF ≈ 0.70 across all four topics and at 442K scale**, and `prior_nov`
(citation-free novelty) ≈ 0.57 everywhere — the "cheap lexical wins, novelty ≈ chance for impact"
finding is *not* a small-sample artifact, it is stable by topic and at scale; (ii) the 5,234 subset's
baselines (0.699) match the full set (0.747, slightly *higher* on the full set) — the subset is
**representative, if anything a touch harder**, not an easy slice.

### 3c. Are we more interpretable than Vital? (`interpretability.py`) — yes, demonstrably
Vital & Thelwall predict from a 1536-d embedding (or a 300-d TF-IDF SVD): the model's inputs are
**anonymous latent dimensions**, so it cannot say *why* a paper scored high. Our stack predicts from
**named features**, so the model is a weighted sum of human-readable quantities, and any single
prediction decomposes into named contributions. Standardized logistic on the forward task
(n=1,955, named weights, in-sample AUC 0.755):

```
# references            +0.47    shared task             -0.38    # authors        +0.37
novelty-claim strength  +0.29    hedging                 -0.21    geom chunk dist  +0.21
workshop venue          -0.16    LLM judge (mini)        +0.15    idea-flow speed  +0.12
```
Per-paper attribution (impossible for an embedding model): a top-ranked paper decomposes into
`↑ #authors +0.54, ↑ #refs +0.50, ↑ novelty-claim strength +0.44, ↑ low-hedging +0.33, …`.

**The honest claim**: we can legitimately claim a *more interpretable model* (named, signed,
attributable feature space vs opaque latent dimensions). Two caveats to keep it honest: (a) the
heaviest weights are **metadata (#refs/#authors/venue) and rhetoric (claim-strength/hedging)**, with
the deep novelty-geometry features near zero — interpretable, but it reveals the signal is mostly
cheap; (b) the LLM-extracted features are themselves locally opaque (why the judge scored 0.8). So
the precise, defensible claim is: **a transparent, attributable model over named features**, not
"interpretable all the way down."

### 3d. Can we BEAT TF-IDF after all? Yes — with venue prestige (`forward_beat.py`)
The "we only tie TF-IDF" verdict held for *content* features. But TF-IDF lacks one cheap,
leakage-free signal: **venue prestige** — each venue's mean within-year citation percentile over
*prior years only* (venue strings are year-stamped, so they must first be normalized to a stable
series key, e.g. all "EMNLP 20xx" → one venue). Adding it (and combining with our stack) clears the
baseline (LOYO, top-20% AUC; venue coverage 55%, the rest median-filled):

Two cheap, leakage-free prestige signals TF-IDF lacks: **venue prestige** (venue's prior-years
within-year cite-pct; year-stamped ACL venue strings normalized to a stable series key) and
**author track record** (each author's citations accrued in years *strictly before* the paper,
from OpenAlex `counts_by_year`; max/sum/mean over the paper's authors). LOYO, top-20% AUC:

| model | AUC (lr) | AUC (gbm) |
|---|--:|--:|
| Vital TF-IDF+SVD (baseline) | 0.713 | 0.653 |
| venue prestige alone | 0.660 | 0.642 |
| author prior-citations alone | 0.676 | 0.692 |
| our stack alone | 0.724 | 0.721 |
| stack ⊕ venue (ours, no TF-IDF) | 0.727 | 0.740 |
| **stack ⊕ venue ⊕ author (ours-only)** | 0.737 | **0.751** |
| TF-IDF ⊕ stack ⊕ venue | 0.744 | 0.765 |
| **TF-IDF ⊕ stack ⊕ venue ⊕ author (max)** | 0.751 | **0.771** |

**We beat Vital's TF-IDF (0.713) by +0.038 with our features alone (0.751, no TF-IDF) and +0.058
with the superset (0.771)** — both well outside the ~0.013 SE, identical protocol. Honesty notes:
(i) both author (0.692) and venue (0.660) are strong *single* signals — but stacked, author adds
only ~+0.01 over venue (they are partly redundant, and `n_authors`/`n_refs` in the stack already
proxy team prestige; also 29% of papers had no DOI → author features median-filled, diluting them).
(ii) The entire lift over content is **prestige + rhetoric — sociology, not novelty**, exactly the
thesis: you beat impact-prediction baselines with *who/where*, not *what's-new*. Geometry/novelty
remains a non-predictor; we win by *adding the sociological signals TF-IDF omits*, not by measuring
novelty better.

---

## 4. BACKWARD track — retrospectively identify field-defining papers

**There is no standardized benchmark** for "find the seminal papers" (confirmed by literature
scout). The de-facto method is **recall@k against an expert / award list** (Mariani et al. on
APS Milestone papers). The citation-based **disruption / CD index** (Wu-Wang-Evans 2019;
Funk-Owen-Smith) needs the **who-cites-whom graph**, which we do not have — so our structural
**originator** score is a *graph-free analogue* of disruption.

**Validation set**: four field-expert agents (cs.CL/CV/LG/AI) each **blindly** nominated their
area's field-definers (2016–2024) from their own knowledge — told to judge by paradigm shift,
not citations, with no access to our scores. After dedup, **97 unique nominees matched** into
the 442K corpus by arXiv ID.

**Baselines.** A fair panel needs four honest tiers — a *dumb floor* (not ours), a *not-too-stupid
content classifier* (Vital-esque, not ours), the *standard external* citation baselines, and the
*naive ablation of our own method*:
- **dumb, not ours**: `random`; `abstract length` (within-year pct) — to show the task is non-trivial.
- **content classifier, not ours (Vital-esque)**: TF-IDF+SVD on the abstract → logistic trained to
  predict top-10%-cited (LOYO); **text-only at inference**. A genuine ML baseline, not a toy.
- **standard external (citation-based)**: `raw citations`, `citations/year`, `influential citations`
  (Semantic Scholar) — the universal scientometric baselines (no agreed *citation-free* benchmark
  exists; expert-list recall@k is the de-facto standard, Mariani et al. APS Milestones).
- **naive ablation of ours**: `pioneer (frac_after)` — the 1-feature, no-learning version of our
  originator (correctly flagged as *ours*, not an independent baseline — the ablation to beat).

**Our methods**: **originator PURE** (LOYO-logistic on `frac_after, prior_nov, after_density,
n_before` — temporal + embedding geometry, **zero citation counts of any kind**); **originator**
(adds neighbor/follower citedness `nbr_*, after_cit` — no *own* citations, but uses neighbors');
**combined** (originator + own citation). *Correction vs earlier write-ups: the originator's
`nbr_*`/`after_cit` features use neighbors' citations, so the full originator is "no OWN citations,"
not "citation-free." We therefore report the strictly citation-free PURE variant explicitly — and
it loses almost nothing (see below).*

**Results — (1) recall@k of the 97 blind expert earth-quakers**

| score | median pct | top-10% | top-5% | top-1% |
|---|--:|--:|--:|--:|
| random [dumb, not ours] | 51% | 7% | 4% | 1% |
| abstract length [dumb, not ours] | 50% | 8% | 2% | 0% |
| TF-IDF+clf content [Vital-esque, not ours] | 92% | 61% | 38% | 12% |
| influential citations [std external] | 100% | 99% | 97% | 91% |
| raw citations [std external] | 100% | 99% | 98% | 90% |
| citations/year [std external] | 100% | 99% | 98% | 90% |
| pioneer frac_after [naive ablation of ours] | 94% | 55% | 46% | 29% |
| **originator PURE — zero citations [ours]** | **96%** | **72%** | 58% | 29% |
| originator — no OWN cit (uses nbr citedness) [ours] | 97% | 73% | 59% | 30% |
| combined [ours] | 100% | 99% | 98% | 77% |

**Results — (2) disruption separation** — within the top-5% most-cited (all popular), AUC of
each score discriminating expert-nominated field-definers from the merely-popular (n=21,874;
95 nominated):

| score | AUC |
|---|--:|
| random [dumb, not ours] | 0.492 |
| abstract length [dumb, not ours] | 0.437 |
| TF-IDF+clf content [Vital-esque, not ours] | 0.664 |
| influential citations [std external] | 0.946 |
| raw / per-year citations [std external] | 0.960 |
| pioneer [naive ablation of ours] | 0.638 |
| **originator PURE — zero citations [ours]** | **0.695** |
| originator — uses nbr citedness [ours] | 0.705 |
| combined [ours] | 0.867 |

**Results — (3) does originator+citations (`combined`) beat raw citations?** No. On the 97 experts,
combined ranks the paper *higher* than raw citations in only 20% of cases, *lower* in 74%; top-1%
recall 77% vs 90%; mean within-year pct 0.983 vs 0.987. Citations are near-saturated here (the
experts nominated the mega-cited), so adding structure only re-ranks *downward*. The combined
score's purpose is not higher recall — it is demoting popular-but-derivative tools (the exp012 2×2),
i.e. trading recall for a disruption signal.

**Honest verdict.** Two true things, stated plainly:
1. **Citations are a near-perfect retrospective oracle here.** Expert earth-quakers are
   *mega*-cited (Attention 169k, BERT 111k), so raw citations recover 99% of them in the top-10%
   and separate them even *within* the top-5% at AUC 0.96. For pure retrospective recall,
   citations win and our citation features cannot beat them — we do not pretend otherwise.
   (This nuances the exp012 "citations can't tell BERT from BERTopic" claim: at the *example*
   level the 2×2 separation is real — BERTopic is top-10% but not top-0.1% — but across all 95
   nominees, citation *magnitude* tracks expert nomination so tightly that it wins on AUC.)
2. **The contribution is the strictly-citation-free instrument.** Using **zero citation
   information of any kind** (temporal + embedding geometry only), the PURE originator recovers
   **72%** of blind expert nominations in the top-10% (median 96th pct), AUC 0.695 — and the full
   originator's neighbor-citedness features add almost nothing (73%, 0.705), so the signal is
   genuinely structural, not smuggled-in citations. This is real, and it survives a *fair* baseline,
   not just dumb ones: random/abstract-length sit at chance (7-8%, AUC ~0.45-0.49), a **Vital-esque
   content classifier** (TF-IDF→predict-cited, text-only) reaches 61% / 0.664, and the PURE
   originator still beats it by **+11pp / +0.03** and beats its own naive ablation (pioneer 55%) by
   +17pp. That is what is genuinely new: an originator detector that needs no citation graph, works
   on brand-new papers before any citations exist, and rediscovers ~3 in 4 expert-chosen
   earth-quakers from structure alone. Its misses are a coherent, nameable set (successors in opened
   regions like ELMo/T5; ubiquitous components like LayerNorm; algorithmic-not-textual wins like
   AlphaZero).

---

## 5. DESCRIPTIVE track — interpretable instruments (no prediction target)

Not benchmarked against a label; these are the "fun but working" deliverables, validated
qualitatively and against known history:
- **Seismograph** — arXiv monthly energy-distance; recovers macro-waves (cs.CL 2023-05 LLM
  z=5.7, 2012–14 embedding era). Honest limit: volume/seasonal-dominated; per-paper novelty
  bursts are flat at month aggregate.
- **Forgotten-pioneers list** — high citation-free originator, low realized citations (97
  papers): real originators that history under-cited. They never convert to late citations
  (semantic vindication ≠ citation awakening).
- **2×2 disruption map** — citations × originator separates EARTH-QUAKER from POPULAR-DERIVATIVE
  (Attention/BERT/CLIP vs BERTopic/FAISS/ECA-Net): the Wu-Wang-Evans "disruptive AND impactful"
  read, citation-graph-free.
- **Faceted novelty cards + queryable demo** — "about X and Y, novel angle", "about X but not Y".
- **claim_strength** — authors' rhetorical novelty claims; strongest *causal* pub-day signal
  (+0.249 alone, ρ≈+0.12 with geometry, near-orthogonal), but gameable and short-horizon
  (r(claims, late_share) = −0.114: loud papers flash, quiet papers sustain).

---

## 6. The unifying thesis

One representation (embedding geometry + kNN structure + rhetoric), three uses:

- **Novelty geometry is a weak *impact* predictor** but a **strong *originator* descriptor.**
  Geometry-only forward AUC 0.568 ≈ chance-ish; yet the structural originator recovers 73% of
  blind expert field-definers with no citations. Novelty tells you what is *new*, not what will
  be *big*.
- **Rhetoric (claim_strength) is the best causal publication-day signal** — but it proxies
  writing confidence and fades over the long horizon.
- **Time/citations dominate once available** — +2y citations take forward AUC to 0.89 and are a
  near-perfect backward oracle. Our citation-free scores are valuable precisely where citations
  are *absent*: brand-new papers (forward) and graph-free retrospection (backward).
- **Honesty is the result.** We match, not beat, cheap forward baselines at pub-day; citations
  beat us at backward recall. What we add is interpretable structure and a citation-free
  originator instrument — and we report exactly where each does and does not win.

## 7. Is it publishable? — honest assessment

**Not** as a top-tier "we beat SOTA at impact prediction" paper: at publication day we tie cheap
baselines, and citations beat us at retrospective recall. If that is the framing, it is a reject.

**Yes** as a *measurement / methodology* paper, where the honest findings are the contribution:
- **Strongest single unit (a real paper)**: the **citation-free originator** + **blind multi-agent
  expert validation** + the **citation × structure 2×2** (disruptive-vs-popular). "Identify
  field-defining papers with no citation graph, validated against independent expert nominations"
  is novel, beats dumb baselines 10×, and recovers Attention/BERT/CLIP cold. Frame as *cold-start /
  graph-free originator detection*, never as "better than citations."
- **The forward null strengthens it**: showing rigorously (442K, by topic, leakage-audited) that
  *novelty geometry predicts originality but not impact*, while cheap TF-IDF/metadata ≈ 0.70, is a
  publishable corrective — much of this literature is contaminated by the citation-age confound we
  control for.
- **The descriptive instruments** (seismograph, forgotten-pioneers, faceted query, claim-strength
  rhetoric) make a strong **system/demo** companion.

**Likely venues**: *Quantitative Science Studies* (QSS) or *Scientometrics* (best fit — measurement
study); **SDP** (Scholarly Document Processing) or NLP4Science workshops at ACL/EMNLP; a demo track
for the queryable tool.

**Reviewer attacks to pre-empt** (all addressable, none fatal): (i) ground truth is *LLM-agent*
nominations, not a human gold panel — mitigate by cross-checking a truly external set (ACL/NeurIPS
Test-of-Time awards, APS milestones); (ii) single field (CS/ML) — claim scope honestly, or add one
non-CS corpus; (iii) `claim_strength` is gameable and short-horizon (state it); (iv) the citation
oracle beats us — already handled by the cold-start framing.

**Bottom line**: a solid measurement/methods paper (QSS/Scientometrics or an *SDP workshop) plus a
demo — built around the citation-free originator and the honest forward null. Not a SOTA-prediction
paper.

## Files
```
forward_benchmark.py    # forward track: Vital-2024 baselines vs our stack, LOYO, ACL 5,234 subset
forward_scale.py        # forward at FULL scale + BY TOPIC: arXiv 442K by category, full ACL 71K
forward_beat.py         # beating TF-IDF: + venue prestige + author track record -> 0.771 vs 0.713
fetch_authors.py        # OpenAlex author prior-citation fetch (leakage-free) -> author_prestige.parquet
interpretability.py     # named-feature weights + per-paper attribution (the "vs Vital" claim)
backward_benchmark.py   # backward: dumb + content-clf + standard-citation baselines vs originator
                        #   (PURE / full / combined); recall@k + disruption AUC + combined-vs-cit
METHODOLOGY.md          # this document
```
Baselines drawn from: Vital & Thelwall 2024 (arXiv:2407.19942); NAIP/From-Words-to-Worth AAAI
2025 (arXiv:2408.03934); Mariani et al. (APS Milestones recall@k); Wu, Wang & Evans 2019
(disruption index, citation-graph — cited as motivation, not computed).
```
