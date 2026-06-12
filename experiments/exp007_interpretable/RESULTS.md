# exp007 — Interpretable Properties of Papers, Beyond Citations

**Date**: 2026-06-11/12
**Corpus**: 5,234 embedding-topic ACL papers (ideas6 mean-pool embedding space throughout)
**API cost**: ~$3 (facet extraction 5,234 nano calls + facet embeddings); everything else local
**Evaluation**: citations are used only as *sanity checks* (within-year protocol from exp006);
the deliverables here are interpretable structures, not citation predictors.

## Finding 1 — The time-displacement test fails, and the failure is the insight

The "inject a breakthrough into the past" idea: rank a paper's novelty against the corpus as
it existed k years before its publication, within the cohort of papers actually published then.
Expectation: breakthroughs displaced into the past should look extremely novel.

**Result: displaced LOW-tier (incremental) papers rank as high or higher than breakthroughs.**
Followers inherit the *vocabulary* of the breakthrough; pushed into the past they look exotic
too. **"Future-ness" measures when you were written, not how good you are.** Any
novelty-vs-the-past metric shares this ceiling.

## Finding 2 — Field convergence: influence without citations

Two interpretable axes per paper (kNN distance in idea space):

- `pre_novelty`  = distance to papers BEFORE it (how far ahead of the field it stood)
- `convergence`  = pre − distance to papers in the 3 years AFTER it
  (did the field *move toward* it?)

Sanity: within-year r(convergence, log-cit) = **+0.146** — competitive with the best geometric
novelty score (+0.135), while measuring something different and citation-free. All 6 golden
HIGH papers land in the top third of convergence; ACL Test-of-Time winner Turian-2010 is at
the 98th percentile.

## Finding 3 — The pioneer score and the timing taxonomy

`frac_after` = fraction of a paper's 20 all-time nearest neighbors published after it
(cohort-percentiled). Within-year sanity r = **+0.174** — the strongest single citation-free
signal in the project.

Quadrants (pioneer × pre-novelty, 2010–2020, median citations):

| | n | median cit |
|---|--:|--:|
| TRAILBLAZER (early + novel) | 411 | **20** |
| EARLY ADOPTER (early + not novel) | 234 | **23** |
| ISOLATE (late + novel) | 251 | 6 |
| ME-TOO (late + not novel) | 503 | 7 |

**Novelty alone separates nothing (20 vs 6): what pays is timing** — being early in a region
that subsequently fills up. Novelty without followers is just isolation.

## Finding 4 — Faceted paper cards: a descriptive, queryable index

One nano call per paper → card: `problem / method / mechanism / domain / contribution_type`
(8–20 words each; 5,234/5,234 extracted clean). Each facet embedded separately; per-facet
kNN novelty vs prior years; problem×method recombination atypicality (PMI on prior pairs,
40×40 KMeans clusters).

- As citation predictors all facet novelties are **weak** (mechanism +0.07, problem −0.04,
  recombination −0.09) — consistent with Finding 3: *where* novelty lives doesn't rescue
  novelty-as-impact.
- Descriptively they're sharp: golden breakthroughs are consistently **method-novel**
  (5/6 above the 60th pct) while their problem×method pairs are *typical* (recomb mostly
  <50th pct) — in this corpus breakthroughs **deepen methods on standard problems** rather
  than transplant methods across problems (contra the Uzzi atypical-combination story at
  this granularity).
- The "novel mechanism + standard problem" slice alone surfaces Tree-LSTM (3,229 cit),
  BiLSTM-CNN NER (1,968 cit), multilingual CCA vectors (611 cit) — a useful *screen* even
  though the raw correlation is small (tail behavior ≠ rank correlation).

## Finding 5 — The queryable demo (the "about X but not Y, novel angle" wish)

`query_demo.py`: phrase embeddings matched against domain/problem/method facets, hard veto
for exclusions, novelty filters on any facet percentile.

- *"word embeddings AND sentiment, novel angle (mechanism ≥80pct)"* → bias-in-embeddings via
  sentiment distributions, embedding-visualization algebra, convex re-embedding…
- *"machine translation but NOT neural"* → collocation extraction for MT (2003), bilingual
  phrase embeddings… (topical veto is embedding-based + title keyword; a few NMT system
  papers still leak — facet text doesn't always say "neural")
- *"novel METHOD on a standard problem"* → embedding-evaluation methodology papers, GloVe-era
  alternatives (non-distributional vectors, Hellinger PCA…)

Every hit comes with its card, so the *why it matched* is readable. This is the interpretable
search the client asked for; it runs locally off two parquet files.

## Files

```
temporal_profiles.py   # displacement test + convergence -> temporal_profiles.parquet
pioneer.py             # pioneer score + taxonomy        -> pioneer_scores.parquet
gen_facets.py          # 5,234 facet cards (nano)        -> facets/{pid}.json
facet_novelty.py       # per-facet novelty + recombination -> facet_cards.parquet, facet_emb_*.npy
query_demo.py          # the queryable index demo
```
