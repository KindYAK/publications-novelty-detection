# Online Resource 1

```{=typst}
#set page(margin: (x: 1.7cm, y: 2cm))
#show table: set text(size: 8.5pt)
#show figure.where(kind: table): set block(breakable: true)
```

**Article** Who Started the Wave? Mapping Scientific Contribution Roles Beyond Citations to Find Candidate Wave-Forming Papers

**Journal** Scientometrics

**Authors** Kirill Yakunin, Rustam Mussabayev, Alexander Krassovitskiy

**Corresponding author** Kirill Yakunin, Laboratory for Analysis and Modeling of Information Processes, Institute of Information and Computational Technologies, Almaty 050010, Kazakhstan. E-mail: yakuninkirill671@gmail.com

This resource holds the robustness material referred to from the main text: the encoder ablation (S1), the anchor-by-neighbourhood grid and the exact-search check (S2), the citation-frame standard at other evidence thresholds with the four checks that bound its reading (S3), the hand-checked anticipations of the forgotten-pioneer cell (S4), a note on the reproducibility of the anchor draw (S5), the selection checks behind Table 3 (S6) and two further readings of the centrality controls (S7). Section, table and figure numbers written as Section 4.7, Table 3 or Fig. 3 refer to the main text; the tables here are numbered S1 to S3.

## S1 The axis under six encoder configurations

Section 4.7 recomputes the axis end to end under five further encoder configurations, holding every other step fixed. Table S1 gives the full comparison, which Fig. 3a of the main text plots. In the table, 3-small and 3-large are OpenAI's text-embedding-3-small and text-embedding-3-large, and MiniLM is all-MiniLM-L6-v2.

**Table S1** The originator axis recomputed under six encoder configurations on the main contrast
(*n* = 140), everything else held fixed: the same 15,000-paper anchor set per field, the same $m=20$,
and the same within-field-year percentile, computed for the recomputed rows against a fixed reference sample of 400 papers per field and year rather than the full cohort; 74,976 texts embedded per model. ΔAUC is the reported axis minus
the axis under the row, so a positive value means the reported configuration is ahead. The last column
is the Spearman correlation between the two axes over the same papers, which says whether the encoders
rank papers the same way at all.

| Encoder | dim | AUC | 95% CI | ΔAUC | 95% CI of Δ | *p* | *ρ* with reported axis |
|---|---:|---:|---|---:|---|---:|---:|
| 3-small (reported) | 1536 | **0.758** | [0.668, 0.838] | — | — | — | — |
| 3-small, re-embedded | 1536 | 0.746 | [0.658, 0.831] | +0.012 | [−0.009, +0.034] | 0.136 | 0.972 |
| 3-large | 3072 | 0.740 | [0.656, 0.818] | +0.018 | [−0.035, +0.072] | 0.262 | 0.844 |
| MiniLM | 384 | 0.679 | [0.585, 0.770] | +0.079 | [+0.004, +0.153] | 0.019 | 0.685 |
| SciNCL | 768 | 0.635 | [0.540, 0.731] | +0.123 | [+0.014, +0.227] | 0.013 | 0.466 |
| SPECTER | 768 | 0.512 | [0.418, 0.613] | +0.246 | [+0.127, +0.357] | <0.001 | 0.255 |

The encoders split into two groups, and the split is not by size. The notable case is SPECTER, which does not merely score lower but stops measuring the
same thing. That the two at the bottom are the two trained on the very future the axis reads is
suggestive, but our weakest general-purpose model is also our smallest, so capacity and objective are
not separated here. The sufficient point is narrower: within the family of general semantic encoders
the number is robust, and citation-supervised encoders should not be used for this measurement.

## S2 The anchor-by-neighbourhood grid and the exact-search check

**The neighbourhood.** Two numbers define what counts as "nearby": how many anchors a field is
represented by, and how many of the nearest later anchors are averaged, which is the neighbourhood size
$m$ of Section 3.3. We recomputed the axis over the full cross-product of three anchor sizes
(5,000, 15,000, 50,000), five neighbourhood sizes ($m \in \{5, 10, 20, 40, 80\}$) and three random
anchor draws, that is 45 independent recomputations of the whole pipeline. The AUC ranges from 0.656
to 0.778 with a median of 0.744, and the grid's own recomputation of the published setting — 15,000 anchors, seed 0, $m=20$ — lands on 0.744, exactly that median; the 0.758 reported throughout comes from the shipped anchor draw of the reproducibility note and sits above 32 of the 45 cells. Seed-to-seed variation has a median standard deviation of 0.009. A cell's score is predicted better by the ratio of the two, the *fraction of the field's later literature the neighbourhood covers* (Spearman 0.91), than by either on its own (0.72 for $m$, −0.52 for the anchor count), and the measurement appears to flatten once that fraction reaches roughly half a percent. The construction is therefore not perched on a tuned pair of values. Nor is it an artefact of the anchor approximation: an exact search over a whole field reproduces the figure once the neighbourhood covers a comparable share of it, 0.750 against 0.758, a paired difference of −0.009 [−0.060, +0.042], at the 200 nearest later papers.

## S3 The citation-frame standard at other evidence thresholds

Section 4.8 reports the contrast at the working threshold of ten framed citers. Table S2 gives the same contrast at five other thresholds, and the four checks that bound its reading follow.

**Table S2** The originator axis and the citation count against a reference standard built only from
how human authors frame these papers. Terciles of the framing rate, among top-decile-cited papers of
2016–2021, with the nominated papers excluded. ΔAUC is the axis minus the citation count.

| Minimum evidence | *n* | the axis | 95% CI | citation count | ΔAUC | *p* |
|---|---:|---:|---|---:|---:|---:|
| ≥ 5 framed citers | 6,462 | 0.566 | [0.552, 0.579] | 0.465 | +0.100 | <0.001 |
| ≥ 10 framed citers | 4,607 | 0.576 | [0.560, 0.592] | 0.459 | +0.117 | <0.001 |
| ≥ 20 framed citers | 2,685 | 0.592 | [0.570, 0.613] | 0.467 | +0.124 | <0.001 |
| ≥ 30 framed citers | 1,735 | 0.592 | [0.565, 0.619] | 0.471 | +0.121 | <0.001 |
| ≥ 50 framed citers | 909 | 0.593 | [0.556, 0.629] | 0.487 | +0.106 | <0.001 |
| ≥ 80 framed citers | 465 | 0.628 | [0.578, 0.678] | 0.516 | +0.112 | 0.002 |

Four checks bound the reading. It is not an age or field effect, since repeating the tercile split *within* each field-year cell, which removes both by construction, gives 0.569 [0.553, 0.586] against 0.455 for
citations, with a median publication year of 2019 in both classes. It is not a disguised popularity count. Across quintiles of the framing rate the median axis percentile
rises and then flattens, 0.655, 0.738, 0.768, 0.766, 0.769, while the median citation percentile falls
slightly from 0.967 to 0.959, and the framing rate is close to independent of how many citers a paper
has (0.084). The level is set by label noise. The minimum evidence then rises from five framed citers to eighty, a median of 23 framed mentions per paper at the loosest threshold and 200 at the strictest. As it does, the AUC rises monotonically from 0.566 to 0.628 while the sample falls from 6,462
to 465, which is the signature of a real association attenuated by measurement error in the label and
means 0.576 should be read as a floor. And the field ordering does not match the nominated set. The axis reaches 0.625 in `cs.LG`, 0.597 in `cs.CL`, 0.540 in `cs.AI` and 0.529 in `cs.CV`, against a citation baseline between 0.38 and 0.47 everywhere. It is clearly above chance in `cs.LG` and `cs.CL` and barely so in computer vision. In `cs.AI` it is indistinguishable from chance, and only 113 papers qualify there (0.540 [0.428, 0.650]). This is which is not the ordering of Table 4 where `cs.CV` was the *strongest* field at
0.846 and `cs.LG` the weakest usable one at 0.729. The two evaluations disagree and we cannot resolve
the disagreement with the data we have. The most likely reading is that the two label sets are not
samples of the same population, since the vision nominations are a short list of famous architectures
while the framing standard reaches 4,938 vision papers of every kind, 2,287 of which carry enough evidence to enter this contrast, but that is an interpretation and
not a result.

## S4 Hand-checked anticipations

Section 5.3 proposes that the forgotten-pioneer cell be reported as a candidate generator. Table S3 lists the hand-checked anticipations the axis puts there.

**Table S3** Papers whose central idea reappeared later and more visibly in work that does not build on
them, checked by hand. *Originator* and *Impact* are within-field-year percentiles, the two axes of the
typology, and the last column is the cell each paper falls in today at $\theta_O = 0.772$ and
$\theta_I = 0.90$.

| Paper (year) | What it prefigured | Originator | Impact | Cell today |
|---|---|---:|---:|---|
| MOTS … Few-Shot (2020) | tracking unseen categories → open-vocabulary MOT | 0.99 | 0.08 | forgotten pioneer |
| Trojaning Language Models (2020) | generative-trigger backdoors in language models | 0.99 | 0.05 | forgotten pioneer |
| Meaningful Models (2016) | interpretability through concepts → TCAV | 0.96 | 0.32 | forgotten pioneer |
| What You Need is Retrieval (2020) | retrieval pre-training for language models → RETRO | 0.94 | 0.20 | forgotten pioneer |
| VQ-VAE (2017) | discrete image tokens → VQGAN, DALL·E | 0.93 | 1.00 | conceptual earthquake |
| ConVIRT (2020) | contrastive image–text objective → CLIP | 0.84 | 0.99 | conceptual earthquake |
| Deep Perm-Set Net (2018) | detection as set prediction → DETR | 0.16 | 0.46 | ordinary |

The first four rows are the cell as the thresholds define it: high on our axis, low on citations, and
each one an idea that resurfaced later under someone else's name. The next two are the same kind of
anticipation in papers whose citations eventually arrived, so they sit in the earthquake cell today
rather than the forgotten one — which is precisely why citations cannot be used to validate the
forgotten cell, since a paper leaves it as soon as the evidence for it accumulates. The last row is the
failure mode of Section 4.5: an idea re-derived in different vocabulary, which the axis misses entirely. The hand-checked shortlist holds thirteen such papers and the table shows seven; four of the thirteen fall below $\theta_O$, so the axis puts nine of thirteen on the right side of the cut and misses four in the same way.

## S5 Reproducibility of the anchor draw

One reproducibility note belongs here. The feature files released with this paper were produced by a
version of the feature script that created its random generator once per batch of fields rather than
once per field, so a field processed second in a batch drew its 15,000 anchors from an advanced
generator state. The released script seeds per field. Re-deriving the axis from the raw embeddings with
the per-field seed reproduces the released values exactly in `cs.CL` and `cs.LG` and at Pearson
*r* = 0.970 and 0.982 in `cs.CV` and `cs.AI`. The discrepancy is one anchor resample and is bounded by
the seed-to-seed variation reported in Section 4.7, whose median across the grid is 0.009 AUC.

## S6 Selection, the maximum-statistic null and contested nominations

Section 4.2 reports that the untrained percentile comes first on both accountings of Table 3. The checks below ask whether that ordering is an artefact of selecting the best of eleven candidates on the evaluation set, or of the nineteen contested nominations.

Three further checks then make the comparison harder to dismiss. On *selection*, later-neighbourhood density is the maximum of eleven candidates on this set, but choosing the best single
feature *inside each training fold* and applying it to the held-out field selects later-neighbourhood density in
all four folds and yields the identical 0.758 (per-fold mean 0.764), and a max-statistic bootstrap that re-selects the winner inside every replicate gives [0.683, 0.839], wider at the top for exactly that reason. Greedy forward selection permitted to
search on the evaluation set only draws level, at a plateau of 0.762. On the per-fold accounting they improve to 0.705 and
0.730 and the citation baseline falls to 0.619, but the ordering is unchanged and the untrained
percentile remains first at 0.764. On *contested nominations*, nineteen papers in the contrast were
nominated in *both* categories by different nominating models (BERT, GPT-3, ViT, PPO, Mask R-CNN, RAG
and similar) and our construction assigns them all to the originator class. Removing them entirely
leaves 0.746 [0.650, 0.831] on the remaining 121 papers.

## S7 Two further readings of the centrality controls

Section 4.4 removes vocabulary centrality from the axis. The two readings below, centrality drift as a fourth candidate indicator and a replication on the papers whose future window is complete, guard against over-reading that removal.

Two further readings guard against over-reading any of it. *Centrality drift*, a paper's future centrality minus its contemporaneous centrality, is the most natural way to ask whether a paper moved towards where the field went, and it is at chance (0.553, interval containing 0.5): a plausible-sounding indicator that does not work. And repeating the whole block on the 102 contrast papers published in 2021 or earlier, where the $y{+}3$ to $y{+}5$ window is complete rather than truncated by the corpus boundary, gives the same picture or slightly stronger. The axis reaches AUC 0.765, both centralities reach 0.70, drift is at chance at 0.483, and the residual is 0.718 [0.613, 0.811], *p* < 0.001. Back on the full 140, a leave-one-field-out logistic model over the two centralities reaches 0.678 and adding the axis to it reaches 0.700, a gain we cannot distinguish from zero.
