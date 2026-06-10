# exp005 — Local Conceptual Anomaly: How Much Pipeline Structure Does Novelty Detection Need?

> **⚠️ REVISED BY exp006.** The pooled-2019+ evaluation used here (and in exp001–004) is
> confounded by citation age: log-citations correlate r=−0.50 with year on the test set, and
> kNN scores drift with year (prior-pool growth). Under the corrected within-year protocol
> (exp006): the chunked "winner" below is a length artifact (within-year r=−0.09), and the
> single-call methods declared failures are actually ≈ as good as the full pipeline
> (+0.06…+0.09 vs +0.11). See `experiments/exp006_methodology/RESULTS.md`. The representation
> ladder and cached artifacts here remain valid and are reused by exp006.

**Date**: 2026-06-09
**Corpus**: 5,234 embedding-topic ACL papers (same as exp001; has golden set + a 3-round-validated baseline)
**Models**: gpt-5.4-nano (summaries / idea extraction), text-embedding-3-small (embeddings)

## The proposal under test

A note proposed collapsing the whole novelty pipeline (chunk → extract ideas → cluster →
idea spectrum → metrics) into **one step**:

> full text → a single LLM "conceptual novelty" summary → embed → kNN distance to nearest
> prior papers = novelty (local idea-conceptual anomaly).

Clean and appealing. The question: does it work, and if not, which pipeline step carries the
signal? We built an **ablation ladder** that holds the scoring metric fixed (time-ordered kNN,
k=10, mean cosine distance to nearest PRIOR papers — exactly the proposed anomaly score) and
varies ONLY the paper representation.

## Results

Spearman r vs log(citations+1), test set = papers from 2019+ (n=2,913). Positive = ranks
high-impact papers as more novel. REF = the original exp001 pipeline (precomputed).

| Representation (→ same kNN anomaly score) | Spearman r | Golden HIGH mean %ile | Trash prec (≤19 cit) |
|---|--:|--:|--:|
| **REF: chunked full pipeline** (orig. exp001, ~12 ideas, mean-pool) | **+0.404** | 81.6 | 89.1% |
| 1 vector: abstract | −0.035 | 60.4 | 76.4% |
| **1 vector: holistic summary — THE PROPOSAL** | **−0.100** | 64.0 | 72.8% |
| idea-list, novelty-focused, 6 ideas, mean-pool | −0.036 | 63.3 | 74.5% |
| idea-list, novelty-focused, 6 ideas, max-pool | −0.018 | 62.7 | 75.6% |
| idea-list, novelty, per-idea kNN, max over ideas | −0.048 | 76.8 | 75.7% |
| idea-list, novelty, per-idea kNN, mean over ideas | −0.062 | 84.1 | 77.7% |
| idea-list, comprehensive, 26 ideas, mean-pool | −0.075 | 64.9 | 73.9% |
| idea-list, comprehensive, 26 ideas, max-pool | −0.053 | 69.1 | 70.9% |
| idea-list, comprehensive, per-idea kNN, mean | −0.158 | 82.6 | 72.3% |
| **idea-list, CHUNKED, 14 ideas, mean-pool** | **+0.134** | 77.1 | 76.2% |
| **idea-list, CHUNKED, 14 ideas, max-pool** | **+0.340** | 62.1 | 87.3% |
| idea-list, CHUNKED, per-idea kNN, mean | −0.108 | 85.5 | 75.6% |

Base rate of ≤19 citations in this corpus: **71.0%** (trash precision near 71% = no signal).

## Finding 1 — The one-summary proposal fails, and so does every single-LLM-call variant

The proposed method gets **r = −0.10** — worse than a raw abstract embedding (−0.035). We then
tried **eight** single-LLM-call representations: abstracts; a novelty-focused holistic summary;
novelty-focused idea lists (pooled two ways + per-idea two ways); comprehensive idea lists (same
four). **Every one lands in [−0.16, −0.02].** None ranks impactful papers as more novel; none
beats the 71% trash base rate by a useful margin.

This is not a tuning artifact. We swept k ∈ {5,10,20,50} and neighbor-pooling ∈ {mean,max,min}
on the summary embeddings — all in [−0.12, −0.05]. Removing the top principal components (topic
directions) before scoring pushes r toward 0 but **never positive**.

## Finding 2 — It is not novelty-focus or idea count

Two natural "fixes" both fail: asking for **comprehensive** coverage instead of "novelty"
(26 ideas/paper) does *worse* (−0.075) than the 6-idea novelty list (−0.036); and adding more
ideas (6 → 26) hurts rather than helps.

## Finding 3 — Chunking is the irreducible ingredient (it flips the sign)

The single thing that recovers the signal is **chunked extraction** — splitting the full text
into ~3K-token windows and extracting ideas *per window*, exactly as the original pipeline does.
Reproduced here with our own extraction and the identical kNN scorer:

- chunked, **max-pool**: **r = +0.340** (near the +0.404 reference)
- chunked, mean-pool: r = +0.134

Same model, same scorer, same papers — the ONLY change vs the failing rows is that ideas are
extracted from local passages instead of from one whole-paper pass. That flips the correlation
from negative to strongly positive. (max-pool > mean-pool here echoes exp002's earlier finding:
max-pool isolates a paper's single most-distinctive idea dimension.)

The magnitude gap between our chunked mean-pool (+0.13) and the original (+0.40) is down to it
being a *fresh* extraction (different idea set, prompt, no idea-dedup) and pooling choice; the
**qualitative result is unambiguous and is the headline: chunking is what makes novelty
detection work.**

## Finding 4 — Why: grounded vs holistic ideas (mechanism, with an honest caveat)

Chunked extraction forces the LLM to stay anchored to specific passages, so it emits
**specific, method-level** ideas. For GloVe the chunked ideas are things like *"global
log-bilinear regression on co-occurrence ratios"* and *"weighting exponent α=3/4 with cutoff
x_max=100"* — fingerprints unique to GloVe. A single whole-paper pass instead emits topic-level
descriptions; the holistic summary places GloVe at the **27th percentile** of novelty, with its
nearest neighbor being another word-vector paper (cosine 0.75). The distinctive mechanism is
averaged away.

**Caveat (what we ruled OUT):** a tempting explanation was "holistic embeddings collapse all
papers onto the topic centroid." We measured it (mean nearest-neighbor cosine similarity) and it
does **not** explain the results: chunked max-pool is the *most* collapsed (0.896) yet the *best*
performer (+0.34), while comprehensive mean-pool is less collapsed (0.863) but negative (−0.075).
So absolute embedding spread is a red herring; what matters is whether the idea texts are
**grounded/specific** enough that distance rankings track real conceptual difference. We show
this qualitatively (GloVe) and via the decisive sign-flip, but do not claim a closed-form metric.

## Practical takeaway

- **Do not** replace the pipeline with a single conceptual summary. It is strictly worse than
  doing nothing clever (worse than a raw abstract) and gives a *negative* citation correlation.
- The expensive-looking step that actually matters is **chunked, per-passage idea extraction**.
  Clustering / idea-spectrum machinery can likely be dropped (max-pool kNN over chunked idea
  embeddings already gives r≈+0.34), but chunking cannot.
- This corroborates the project's recurring theme: these methods reliably flag **low-novelty
  "trash"** (chunked max-pool: 87% precision at ≤19 cit, vs 71% base rate) more than they pick
  winners.

## Cost (this experiment)

Three full-text LLM passes (summaries, novelty idea-lists, comprehensive idea-lists) + one
chunked pass (16,033 chunks) + embeddings. Estimated **$18–37** depending on the true
gpt-5.4-nano per-token price (the project's COST_LOG suggests ~2× the assumed $0.10/$0.40, which
sets the upper end). Embeddings were ~$0.4. Check the OpenAI dashboard for the exact figure.

## Files

```
gen_summaries.py      # 1 holistic summary per paper (3 prompts available)
gen_idealists.py      # 1-call idea lists: --mode novelty | comprehensive
gen_chunked.py        # chunked per-passage extraction (reproduces exp001)
run_exp.py            # embeddings + time-ordered kNN + evaluation
build_ladder.py       # the full ablation ladder -> results_ladder.csv
diagnose.py           # GloVe neighbors, centrality, golden ranks
diagnose_spread.py    # mean-NN-similarity per representation
probe_topic_removal.py# remove top PCs, re-score
results_ladder.csv    # the table above
```
