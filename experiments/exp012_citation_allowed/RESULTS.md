# exp012 — Retrospective earth-quaker finder, WITH citations allowed

**Date**: 2026-06-15
**Data**: cs.CL (72k) + cs.CV (146k) arXiv papers, structural features from exp011 + own
citation counts. All scores within-year, leave-one-year-out (no leakage on the learned blend).
**Question**: if we may use the paper's own citations, can we retroactively find the
earth-quaking papers and cut trash?

## The honest catch

If "earth-quaking" is *defined* as top-cited, the task is trivially circular: ranking by
citations cuts trash and finds the giants by construction. The numbers confirm it — among
the top-1% by raw citation percentile: **~1.5% trash, ~99-100% are top-1%-cited giants.**
So **cutting trash is solved trivially by citations** (vs 8-12% trash for the citation-free
structural score). Goal met, but not interesting on its own.

The interesting question: **citations find POPULAR papers; popular != earth-quaking.**
Heavily-cited benchmarks, datasets, toolkits, and surveys shift *usage*, not the field's
*direction*. Can we separate genuine field-definers from the merely-popular?

## The 2×2 (the real result): citations × structural originator-ness

Within the top-10% most-cited papers, split by the structural originator score (early +
opened new ground + spawned a tight family; uses NO citations):

**cs.CL**
| cell | examples | median cit |
|---|---|--:|
| EARTH-QUAKER (cited + originator) | Attention Is All You Need (169k), BERT (111k), GPT-3 (55k), RoBERTa (29k) | 161 |
| POPULAR-DERIVATIVE (cited, low originator) | BERTopic (2.4k), Relation Networks (1.7k), Word Vectors for 157 Languages (1.5k), FastText.zip (1.3k) | 70 |

**cs.CV**
| cell | examples | median cit |
|---|---|--:|
| EARTH-QUAKER | CLIP (45k), FCN-Segmentation (41k), Mask R-CNN (31k), Swin Transformer (30k) | 137 |
| POPULAR-DERIVATIVE | ECA-Net (5.6k), Billion-scale similarity/FAISS (4.8k), HRNet (4.5k), Coordinate Attention (4.5k) | 125 |

Citations alone cannot tell BERT from BERTopic, or Mask R-CNN from FAISS — both are heavily
cited. The structural originator axis does: the EARTH-QUAKER cell is paradigm-defining work;
the POPULAR-DERIVATIVE cell is useful tools/modules/resources that everyone *uses* but that
didn't redirect the field.

## The combined earth-quaker score

LOYO logistic on [structural features + own citation percentile], target = top-1% cited:

| score | top-1% trash | top-1% that are giants | what it finds |
|---|--:|--:|---|
| citations only | 1.5-1.9% | 99-100% | the **most-cited** (incl. popular tools) |
| structural only (no cit) | 8-12% | 15-16% | **originators** (incl. uncited forgotten ones) |
| **combined** | **1.4-1.8%** | 56-67% | **field-defining AND impactful** |

The combined score deliberately has FEWER raw giants than citations-only (56-67% vs 99%) —
because it *demotes* popular-but-derivative papers and *promotes* structural originators.
That is the point: it ranks **earth-quakers**, not **most-cited**. All hand-labeled landmarks
(BERT, GPT-3, RoBERTa, InstructGPT, CLIP, Latent Diffusion, SimCLR) sit at the 100th
percentile under the combined score.

## Verdict

- **Cut trash:** yes, trivially — any citation-using score keeps the top ~98.5% non-trash.
- **Find earth-quakers:** citations alone find the *impactful*; citations × structural
  originator-ness find the *field-defining*, cleanly separating Attention/BERT/CLIP from
  popular tools like BERTopic/FAISS. The combined score is the retrospective earth-quaker
  ranking; landmark recall is perfect.
- This is the semantic analog of Wu-Wang-Evans "disruptive AND impactful": citations supply
  impact, the structural features (opened-ground + tight-family) supply disruption.

## Files
```
find_earthquakers.py   # 3 scores + 2x2 + landmark recall -> earthquaker_{cat}.parquet
```

## Addendum — Multi-agent blind validation against expert earth-quaker buckets

Four independent field-expert agents (cs.CL/CV/LG/AI) each blindly nominated the
field-defining papers of their area (2016-2024) from their own knowledge — explicitly told
to judge by paradigm shift, NOT citations, and with no access to my scores. ~140 nominations,
116 with arXiv IDs, **114 matched into the 442K-paper corpus** (the rest were OpenAI/Nature
reports with no arXiv ID — AlphaGo, GPT-1/2, etc.). I then checked where these independently-
chosen earth-quakers land under my scores.

Pooled (114 expert earth-quakers; "pct" = rank among ALL corpus papers, within year):

| score | median pct | in top-10% | in top-5% | in top-1% |
|---|--:|--:|--:|--:|
| citations (own) | 100% | 99% | 98% | 91% |
| **originator — NO citations** | **97%** | **78%** | 66% | 33% |
| combined (cit + structure) | 100% | 99% | 99% | 82% |

**The headline: my citation-free structural originator score, tested against papers it never
saw that were chosen blind by domain experts, puts 78% of them in the top 10% of all papers
(median 97th percentile) — using zero citation information.** That is strong external
validation: independent expert judgment and pure embedding-structure largely agree on what
is field-defining. Citations (trivially) and the combined score push top-10% recall to 99%.

Per bucket, originator(no-cit) top-10% recall: cs.CL 81%, cs.CV 87%, cs.LG 81%, cs.AI 62%
(AI lowest — RL/agent breakthroughs are often algorithmic, not textual-semantic).

The structural score's MISSES are consistent and explainable — three blind-spot types:
1. **Successor-in-an-opened-region**: ELMo/T5/BART (sit in the crowded BERT/transformer
   region), StyleGAN/pix2pix (after the GAN-image-translation wave), GAT (after GCN).
2. **Ubiquitous components**: LayerNorm, Neural ODEs — near everything, so low "opened-ground".
3. **Non-textual / algorithmic breakthroughs**: AlphaZero, MuZero, SAM 2 — impact is
   algorithmic or a versioned successor, not a new semantic neighborhood.
All of these are recovered once citations are added (combined top-10% recall 97-100%).

Conclusion: structure alone independently rediscovers ~4 in 5 expert-nominated earth-quakers;
the residual misses are a coherent, nameable set (successors, components, algorithmic wins),
and citations close the gap. Files: expert_buckets.json, validate_buckets.py ->
bucket_validation.parquet.
