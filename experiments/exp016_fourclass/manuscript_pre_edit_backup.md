# Mapping Scientific Contribution Types with Temporal Semantic Neighbourhoods: A Citation-Free Retrospective Typology under Weak Supervision

**Kirill Yakunin**^1^ · *[co-authors to be confirmed]*

^1^ *[affiliation]*

## Abstract

Citation counts measure reception rather than contribution, and a paper that opened a line of inquiry
and a paper that supplied a widely used benchmark are both heavily cited. We propose a retrospective,
citation-free indicator that separates them from text and dates alone. For each paper we measure how
densely later work clusters around it in embedding space, express that as a percentile within the
paper's own publication year and field, and cross this *originator axis* with a citation-based *impact
axis* to obtain four contribution types. On 442,507 arXiv computer-science papers (2016–2026), a
single untrained feature separates originator from derivative nominations at AUC 0.758 (95% CI
0.668–0.838) within the top decile of cited papers, where the citation count reaches 0.635 and trained
multi-feature models do worse. Reimplemented text-based indicators and a disruption index computed
from OpenAlex do not match it. Because the nominations came from language models, we build a second
reference standard containing none, from how human authors frame these papers when citing them,
extracted from 2,989,195 citing links in the corpus's own full texts. Human framing recovers the nominations at
0.838, and on framing-only labels the axis reaches 0.576 where the citation count reaches 0.459. A
future-centrality control matches our axis, so we report the quantity as later-neighbourhood density
rather than as origination.

**Keywords** contribution typology · semantic novelty · citation-free indicators · science mapping · weak supervision · citation function · large language model annotation · disruption

## 1. Introduction

Bibliometric evaluation rests on the citation count, a quantity that measures *reception* and is routinely read as a proxy for *contribution*. The gap between the two is well known in principle and visible in any field's history. Within the top decile of cited machine-learning papers one finds, side by side, the paper that introduced the transformer architecture and papers that supplied a widely used software library, a benchmark dataset, or a careful empirical comparison of various methods. All are heavily cited, and only some changed what the field went on to do. Bu, Waltman and Huang (2021) make the same starting point explicit. Citation impact is multidimensional, and collapsing it to a count discards the dimension that matters most for the history of ideas.

Existing instruments for separating these roles are built on the citation graph. The disruption index and its relatives ask whether a paper's citers go on to cite its predecessors: a consolidating paper's audience keeps citing what came before, a disruptive paper's audience does not (Funk & Owen-Smith, 2017; Wu, Wang, & Evans, 2019). These measures are informative. However, they inherit three properties of the graph they are computed on. They need a reasonably comprehensive citation network, they need enough elapsed time for that network to form, and they are only as good as the coverage of the underlying index, a dependence that a decade of critique has made concrete (Bornmann & Tekles, 2019; Petersen, Arroyave, & Pammolli, 2024; Holst, Algaba, Tori, Wenmackers, & Ginis, 2026). Consequently, for preprints, for very recent work, for literatures that are poorly indexed, and for any evaluation in which using reception to measure contribution would be circular, a graph-based instrument is either unavailable or question-begging.

This paper asks a narrower question: **how much of a paper's role can be read off the geometry of its semantic neighbourhood in time, using no citation information at all?**

The intuition takes one sentence. If a paper opened a line of work, the region of idea-space around it should be *empty before it and crowded after it*, whereas if a paper consolidated or applied an idea that was already forming, the region should be crowded on both sides. Turning that into a measurement requires care about a single confound, namely that older papers necessarily have more of the corpus published after them, which we handle by expressing every temporally asymmetric quantity as a percentile within its own publication year and field.

This paper sits on the *identification* side of the distinction Park and Yi (2026) draw between identifying what a paper was and predicting what it will become. We do not forecast. Forecasting citation impact from content is a mature subarea with well-documented ceilings (Penner, Pan, Petersen, Kaski, & Fortunato, 2013; Clauset, Larremore, & Sinatra, 2017), and our purpose here is diagnostic.

The intended use follows from that. A research-evaluation office, a funder's portfolio review or a literature-mapping tool has to answer questions of the form *which of these well-cited papers actually started something* on corpora where the citation graph is thin, recent or beside the point. An indicator that needs neither a graph nor a trained model can be recomputed over a whole field for the price of an embedding pass, which is what makes it usable as a filter over a large corpus rather than as a verdict on a single paper. Section 7.5 states where we would and would not use it, and the answer there is deliberately narrow.

A word on evidence, before any result. No benchmark of contribution type exists, and no fame-blind human reference for this task exists either. Both of our label sources originate with large language models: one by asking independent models to *nominate*, from their own knowledge, the papers that defined a field, and the other by asking independent models to *classify* individual papers from title and abstract alone. The nominations then passed a manual curation stage, in which the authors checked every identifier, removed misattributions, resolved papers nominated in two categories and dropped items that did not belong in the category claimed. The set is therefore human-curated even though it is machine-generated. That curation removes clerical error, but it does not remove the bias that a recall-based nomination inherits, and neither source is blind to fame. Section 6.7 measures how badly, and Sections 7.3 and 8 draw the consequences. Every claim here is conditional on a weak, LLM-derived reference standard. The paper offers a measurement instrument, an internally fair comparison of that instrument against baselines on identical labels, and an explicit account of what the labels can and cannot support.

We make six contributions.

1. **A citation-free originator axis and a two-axis typology.** We define a family of temporal-neighbourhood features, identify which of them carries the signal, and cross the resulting axis with a conventional impact axis to obtain four interpretable contribution types (Section 4). Truncating the forward window shows the axis is stable from a two-year horizon onwards, so it is computable a few years after publication rather than only at the end of the record (Section 6.12).

2. **Evidence that the simplest form of the measure is the best form.** One untrained within-year percentile outperforms trained models over four and nine features, with paired ΔAUC intervals that exclude zero, and it is selected first in every leave-one-field-out fold, so the comparison is not selection-on-test. Model-attributed importance and standalone usefulness diverge sharply, and the feature the fitted model leans on third-hardest is at chance alone and is missing for 61% of the evaluation papers (Sections 6.2–6.3).

3. **Controls that isolate the mechanism, and a head-to-head against published text indicators.** The backward half of the same neighbourhood is at chance (0.550 against 0.730), although the two halves correlate at *r* = 0.78. Splitting the negative class by genre shows the axis is easier against benchmarks and libraries (0.818) than against method variants (0.720), and remains well above the citation baseline on the harder half. Removing the nineteen contested nominations leaves 0.746. Reimplemented on our corpus, the forward-similarity measure of Kelly, Papanikolaou, Seru and Taddy (2021) reaches 0.640 and the new-term reuse measure of Arts, Melluso and Veugelers (2025) reaches 0.717. A disruption index computed from OpenAlex reaches 0.622 on all papers it can score and 0.473 on the subset where the focal paper has any indexed references at all (Sections 6.4, 6.10, 6.11).

4. **An explicit account of the weak-supervision problem, and one evaluation that escapes it.** The axis reaches 0.758 on nominated papers and 0.415 on an open sample, a substantial gap. We audit the labels and not only the method, and show that the annotators track reception, then report the consequences cell by cell, including one cell that cannot be validated at all by retrospective judgement (Sections 6.6–6.8, 7.3). We then build a reference standard that contains no language model at all, out of how human authors frame these papers in the sentences where they cite them, recovered from three million citing links in the corpus's own full texts. Human framing agrees with the machine nominations at 0.838, and on the framing-only standard the axis separates roles where the citation count does not (Section 6.14).

5. **A control that constrains our own interpretation.** The obvious deflationary reading — that the axis rewards proximity to the field's eventual vocabulary rather than origination — is built as an explicit competing indicator and reaches 0.723 against our 0.758, a difference we cannot distinguish from zero. We report it, adopt the descriptive name the arithmetic supports, and show that 0.692 survives residualising the axis on both contemporaneous and future field centrality (Section 6.13).

6. **A normalisation result with general applicability.** Failing to normalise a temporally asymmetric feature within publication year manufactures findings in both directions. On nominated labels two features looked strongly *anti*-predictive raw (0.360, 0.448) and became good predictors normalised (0.681, 0.651); on an open sample two looked predictive raw (0.656, 0.661) and fell to chance (0.449, 0.533); and the backward-density control moved from 0.697 to 0.550 (Section 7.4).

## 2. Related work

### 2.1 Measuring the *type* of a contribution from the citation graph

The instrument closest to ours is the disruption (CD) index, introduced by Funk and Owen-Smith (2017) for patents and brought into scientometrics by Wu, Wang and Evans (2019). It partitions the citers of a focal work into those who cite it alone, those who cite it together with its references, and those who cite only its references, and summarises the balance in a single number: positive when a work eclipses its own antecedents, negative when it is cited alongside them. Its underlying construct, *opening a direction* versus *developing one*, is the construct we address, and Wu et al. established that it can be computed at web scale. Notably, Park, Leahey and Funk (2023) applied it to 45 million papers and 3.9 million patents to argue that science has become less disruptive over time.

The subsequent literature is largely a critique of the instrument and not of the finding, and it is instructive for anyone proposing a novel alternative. The index depends on the length of the citation window (Bornmann & Tekles, 2019). It is biased by citation inflation as reference lists grow (Petersen et al., 2024), patent versions suffer truncation and exclusion bias (Macher, Rutzer, & Weder, 2024), and records with zero backward references can drive a substantial part of the measured decline (Holst et al., 2026, with a reply by Park, Leahey, & Funk, 2026). Leibel and Bornmann (2024) survey the resulting family of variants, and Ruan, Lyu, Gong, Cheng and Li (2021) question what the index measures at all.

Moreover, convergent validity against non-citation evidence has been modest and hard-won. Bornmann, Devarakonda, Tekles and Chacko (2020) compared indicator variants against F1000Prime peer tags on roughly 120,000 biomedical papers. Bornmann and Tekles (2021) ranked variants against milestone papers designated by *Physical Review Letters* editors, and Leibel, Tekles, Aksnes and Bornmann (2026) found that researchers' own assessments of their groundbreaking work do not track disruption scores. The reference standard in each of those studies is human and external, which ours is not, and we return to that gap in Section 8.

Two further things follow for the present paper. Ranking competing indicator variants against a small set of designated papers is the accepted evaluation design in this subarea, and Section 6.11 follows it, and we make no temporal-trend claim of any kind. Within-year normalisation deliberately forecloses exactly the inference on which the disruption literature has been most contested.

### 2.2 Novelty from text and embeddings

A parallel tradition measures novelty as unusual recombination of diverse prior work. Uzzi, Mukherjee, Stringer and Jones (2013) scored journal-pair co-citation frequencies against a degree-preserving null and crossed tail novelty with median conventionality, giving the field its original two-by-two typology of papers and a direct ancestor of our grid. Variants followed: first-time journal pairs (Wang, Veugelers, & Stephan, 2017), keyword pairs (Lee, Walsh, & Wang, 2015), and moves in a chemical-entity graph (Foster, Rzhetsky, & Evans, 2015). A parallel strand documents that novelty is *penalised*, in randomised grant evaluation (Boudreau, Guinan, Lakhani, & Riedl, 2016), in placement and delayed recognition (Wang et al., 2017), and in careers (Hofstra et al., 2020).

In contrast, embedding methods replaced the discrete "has this pair been seen before?" test with continuous distance. Shibayama, Yin and Matsumoto (2021) score the semantic spread of a paper's cited references. Shibayama and Wang (2020) validate an originality measure against author self-reports, and Bornmann, Tekles, Zhang and Ye (2019) test combination-based indicators against F1000Prime data. Most relevant here, two lines abandon the citation graph entirely and define both novelty *and* importance from text: Kelly, Papanikolaou, Seru and Taddy (2021) measure a patent's importance as its textual similarity to *subsequent* documents, and Arts, Melluso and Veugelers (2025) measure novel ideas in publication text and report that novel papers have more intellectual neighbours published after them. Arts, Hou and Gomez (2021) provide the corresponding patent-text measures and data.

Because the priority relation here is close, we state it directly. **The idea that forward textual similarity carries information about a work's importance is not ours. It is Kelly et al.'s and Arts et al.'s, and we build on it.** Our own addition is the treatment around it. The forward term is used *alone and untrained*, it is normalised within publication year and field, and it is evaluated *within a stratum matched on impact*, which is what turns an importance proxy into a role indicator. Section 6.10 runs both families head-to-head against ours on the same 140 papers. Zhao and Zhang (2025) review the wider family of novelty measures and conclude that they agree only weakly with one another and with experts, which is the context in which any single figure in this literature, ours included, should be read.

### 2.3 Prediction, its limits, and delayed recognition

The forward problem is mature and comprehensively instrumented. Mechanistic models decompose citation counts into preferential attachment, ageing and fitness (Wang, Song, & Barabási, 2013), formalising Price's (1976) cumulative-advantage account. Newman (2014) predicts highly cited papers by extrapolating citation rates against time-matched controls, Stegehuis, Litvak and Waltman (2015) use journal impact factor and first-year citations, and Weihs and Etzioni (2017) predict citation-based measures at scale. Recent language-model approaches read title and abstract alone (Hull & Bihlo, 2025), with related work exploring learned notions of scientific taste (Tong et al., 2026). Notably, the same subarea produces the field's sharpest negative results: per-paper predictions from mechanistic models can be worse than naive extrapolation (Wang, Mei, & Hicks, 2014), the apparent predictive power of cumulative indicators is substantially autocorrelation (Penner et al., 2013), and the gap between explanation and prediction is systemic (Clauset et al., 2017).

Yet the target itself is lossy. Delayed recognition, studied as van Raan's (2004) sleeping beauties, the parameter-free beauty coefficient of Ke, Ferrara, Radicchi and Flammini (2015), and the "better late than never" analysis of Glänzel, Schlemmer and Thijs (2003), establishes that a citation count at any fixed window is a non-monotone readout of a paper's eventual standing. This bears directly on our fourth cell (Sections 7.3 and 8).

### 2.4 Representing and mapping fields

Two toolkits exist for representing a research field, and they differ in what they count as evidence. The bibliometric one maps documents through relational proxies such as co-citation (Small, 1973), co-word analysis (Callon, Courtial, Turner, & Bauin, 1983), bibliographic coupling and direct citation, rendered by VOSviewer (van Eck & Waltman, 2010) and CiteSpace, which adds burst detection and centrality to identify research fronts and pivotal papers (Chen, 2006). Its validation norms are explicit: Boyack and Klavans (2010) compared four similarity approaches over more than two million biomedical articles using textual coherence and grant-linkage concentration. In contrast, the representation-learning toolkit learns dense document vectors, typically by distilling the citation graph into a text encoder, as in SPECTER (Cohan, Feldman, Beltagy, Downey, & Weld, 2020) and SciNCL (Ostendorff, Rethmeier, Augenstein, Gipp, & Rehm, 2022), benchmarked across formats by SciRepEval (Singh, D'Arcy, Cohan, Downey, & Feldman, 2023).

Furthermore, temporal work splits three ways: diachronic embeddings that track meaning drift (Hamilton, Leskovec, & Jurafsky, 2016), detection of topics before they are named (Salatino, Osborne, & Motta, 2018), and forecasting of future concept links (Krenn et al., 2023) or of future materials from historical time slices (Tshitoyan et al., 2019). The last is the closest precedent for our design, since it evaluates embedding neighbourhoods strictly against the future. Recent comparative evaluations sharpen the boundary between the toolkits: text-based and citation-based maps of a field overlap only weakly (Xie & Waltman, 2025), and graph embeddings recover disciplinary structure better than text, though text does remarkably well given how much less information it uses (Constantino, Kojaku, Fortunato, & Ahn, 2025).

This literature assigns a paper a *position*, meaning a cluster, a topic or a coordinate, or else it predicts a *field-level* event, but it does not assign a time-asymmetric *role* read off the paper's own future neighbourhood.

### 2.5 Weak supervision and LLM annotators

Our labels come from language models, so this literature is not background but method. On LLM judges, Zheng et al. (2023) established the paradigm and its biases, Wang et al. (2024) showed that rankings can flip on presentation order alone, and Bavaresco et al. (2025) showed across twenty tasks that agreement varies sharply by property, concluding that LLM judges must be validated per task rather than assumed. In scientometrics specifically, Thelwall (2024) found ChatGPT's research-quality scores insufficiently accurate for evaluation, and Liang et al. (2024) found that GPT-4 feedback on papers overlaps human reviewers at roughly reviewer–reviewer rates yet is systematically generic. On annotation quality, Gilardi, Alizadeh and Kubli (2023) showed that zero-shot LLM annotation can beat crowdworkers, while Ziems et al. (2024) argue such labels are best treated as *partial* labels requiring human validation, and Wu, Zhang and Zhao (2025) apply the combination directly to novelty assessment.

The contamination literature explains why our labels behave as they do. Memorisation grows with duplication in the training corpus (Carlini et al., 2023), and parametric recall is graded by entity popularity (Kandpal, Deng, Roberts, Wallace, & Raffel, 2023; Mallen et al., 2023). A model asked to name the field-defining papers of 2016–2024 is running exactly the popularity-graded recall those papers describe, and a model asked whether a famous 2017 paper is an originator is not giving a fame-independent verdict. Both of our label sources are therefore biased in a known direction, and Section 6.7 measures the bias instead of assuming it away, since label provenance plays a key role in everything that follows. Finally, weak supervision supplies the machinery for using noisy labels (Ratner et al., 2017; Smith, Fries, Hancock, & Bach, 2024) and the decisive caveat that random annotator disagreement is benign, whereas *systematic* disagreement is learnable and inflates measured performance (Reidsma & Carletta, 2008). Artstein and Poesio (2008) supply the agreement conventions used to claim a noise ceiling.

Two consequences shape our design. The first is that unanimity among three judges drawn from similar pretraining data is correlated error, not independent confirmation, so we report it as a description of the annotation process and not as evidence of reliability. The second is that the mechanism by which annotator bias inflates measured performance requires a *learner* that can absorb the bias, so we keep the headline score untrained, and a fixed percentile of publication-time geometry has no capacity to absorb anything. This does not make the labels good, but it closes one specific route by which bad labels flatter a method.

A different escape from the annotator problem is to read the judgement off text that already exists.
Citation-function analysis classifies what a citing sentence *does*: Teufel, Siddharthan and Tidhar
(2006) introduced the task with a twelve-category scheme, Valenzuela, Ha and Etzioni (2015)
distinguished incidental from meaningful citations, Cohan, Ammar, van Zuylen and Cady (2019) built the
standard intent-classification benchmark, and Jurgens, Kumar, Hoover, McFarland and Jurafsky (2018)
used citation frames at scale to trace how a field's use of its own past changes over time. The
attraction for our problem is that a citing sentence is written by a working researcher, in their own
paper, without being asked anything by us, and that the distinction between framing a work as an
origin and framing it as an instrument is close to the distinction our typology is built on. Section
6.14 uses this. We extract citation frames for the nominated papers from the full texts in our own
corpus, and then build a reference standard from framing alone, with no language model anywhere in the
label.

### 2.6 Position of this work

The disruption family answers the role question but needs the citation graph. The text-novelty family works from text but scores novelty or importance instead of role, and the mapping family assigns positions instead of roles. None of them evaluates a role indicator *within a stratum matched on impact*, which is the only comparison whose answer cannot be a restatement of how much a paper was cited.

## 3. Data

**Corpus.** We use all arXiv papers in the four computer-science categories `cs.CL`, `cs.CV`, `cs.LG` and `cs.AI` from 2016 to early 2026: 442,507 papers (`cs.LG` 161,664; `cs.CV` 146,136; `cs.CL` 72,236; `cs.AI` 62,471). For each paper we retain the title, the abstract, the first-version submission date and a citation count.

**Representation.** Each paper is represented by one embedding of its title and abstract concatenated and truncated to 1,200 characters, produced by the OpenAI `text-embedding-3-small` model (*d* = 1536) and *L*²-normalised, so that the inner product of two embeddings is their cosine similarity. We use abstracts and not full texts deliberately, because they are available for the whole corpus, they are the unit most bibliographic infrastructures expose, and they keep the method applicable where full text is not accessible.

**Citations.** Citation counts come from the Semantic Scholar Academic Graph in a single snapshot, and they enter the method in exactly one place, the impact axis, and are never used to compute the originator axis. Their known incompleteness constitutes a limitation we return to in Section 8.

Table 1 shows the composition by year together with a quantity that matters for interpreting the impact axis: the raw citation count at the 90th percentile of each year. In 2016 the top decile begins at 318 citations, in 2025 at 7 and in 2026 at 1, so the impact axis is a meaningful stratification for papers with several years of citation history and a near-arbitrary one for the most recent cohorts. All typology results below are restricted to papers published up to 2023.

**Table 1** Corpus composition by year, and what the 90th citation percentile means in raw counts. *Read as:* the impact axis is only interpretable where a citation window has actually elapsed. Median citation count over the corpus is 5.

| Year | Papers | 90th pct = citations | Year | Papers | 90th pct = citations |
|---|---:|---:|---|---:|---:|
| 2016 | 9,058 | 318 | 2022 | 42,271 | 70 |
| 2017 | 13,512 | 308 | 2023 | 61,873 | 55 |
| 2018 | 21,553 | 223 | 2024 | 80,753 | 28 |
| 2019 | 26,009 | 177 | 2025 | 93,560 | 7 |
| 2020 | 33,088 | 126 | 2026 (partial) | 22,586 | 1 |
| 2021 | 38,244 | 102 | **Total** | **442,507** | |

## 4. Method

### 4.1 Temporal semantic neighbourhoods

Let $\mathcal{C}=\{p_1,\dots,p_N\}$ be the corpus. Each paper $p$ carries a unit-norm embedding $e_p\in\mathbb{R}^{d}$, a submission date $t_p$, a publication year $y_p$, a field $f_p$ and a citation count $c_p$. Semantic similarity is the cosine

$$s(p,q) \;=\; e_p^{\top} e_q .$$

Computing all pairwise similarities is quadratic in $N$, so neighbourhood features are computed against a fixed **anchor set** $\mathcal{A}$ of 15,000 papers drawn uniformly at random within each field. The anchor set serves as a random probe of the field's idea-space. It makes the computation linear in $N$ and, being drawn without reference to date or citations, is unbiased as a sample of the field. However, it is *not* unbiased as a sample of a given paper's future. The conditional pool $\mathcal{A}^{+}(p)$ shrinks as $p$ approaches the end of the corpus, so the top-$m$ estimator is taken over fewer candidates for recent papers. Within-year normalisation (Section 4.3) removes the resulting level effect but does not equalise estimator variance, which we treat as a limitation in Section 8. Write

$$\mathcal{A}^{-}(p)=\{q\in\mathcal{A}: t_q<t_p\}, \qquad \mathcal{A}^{+}(p)=\{q\in\mathcal{A}: t_q>t_p\}$$

for the anchors published before and after $p$, and $\mathcal{N}_k(p)\subset\mathcal{A}$ for the $k$ anchors most similar to $p$. Figure 1 illustrates the construction and the resulting typology.

![**Figure 1** (a) The temporal semantic neighbourhood of a focal paper *p*. Anchors published before *p* (open circles) support the *prior_nov* and *n_before* features; anchors published after *p* (filled circles) support *after_density*, *frac_after* and *wake_lag*. A paper that opened new ground has an empty region behind it and a dense region ahead of it. (b) The two axes and the four contribution types. Operationally the split is at the 0.77 percentile of the originator axis and the 0.90 percentile of the impact axis; the panel is schematic, and Fig. 2a shows the true distribution.](fig/fig1_method.png)

### 4.2 Features

Five features describe the neighbourhood of $p$ and use no citation information whatsoever.

**After-density** is the mean similarity to the $m=20$ nearest anchors published after $p$. This is the key quantity of the paper, and it asks whether the work that followed clustered *tightly* around $p$, as a family of follow-ups clusters around a template.

$$\mathrm{AD}(p) \;=\; \frac{1}{m}\sum_{q\,\in\,\mathrm{top}_m\,\mathcal{A}^{+}(p)} s(p,q)$$

**Fraction-after** is the share of $p$'s $k=40$ nearest anchors that appeared after it, a coarse measure of how early $p$ sits in its own region:

$$\mathrm{FA}(p) \;=\; \frac{1}{k}\bigl|\{q\in\mathcal{N}_k(p): t_q>t_p\}\bigr|$$

**Prior novelty** is one minus the mean similarity to the five nearest anchors published before $p$, and is high when $p$ has no close antecedents:

$$\mathrm{PN}(p) \;=\; 1-\frac{1}{5}\sum_{q\,\in\,\mathrm{top}_5\,\mathcal{A}^{-}(p)} s(p,q)$$

**Region maturity** is $\mathrm{NB}(p)=\bigl|\mathcal{A}^{-}(p)\bigr|$, the number of anchors that predate $p$. After within-year normalisation this becomes a within-year recency index and no longer a semantic quantity, and we retain it and report how it behaves.

**Wake lag** is computed against the *full* corpus instead of the anchor set. Let $\mathcal{K}_M(p)$ be the $M=50$ papers in $\mathcal{C}\setminus\{p\}$ most similar to $p$: the paper's *semantic clique*, its tightest conceptual company anywhere in the corpus. Then

$$\mathrm{WL}(p) \;=\; \operatorname{median}_{q\in\mathcal{K}_M(p)} y_q \;-\; y_p , \qquad \mathrm{FM}(p) \;=\; \frac{1}{M}\bigl|\{q\in\mathcal{K}_M(p): y_q>y_p\}\bigr| ,$$

where $\mathrm{WL}$ measures how far into the future the centre of mass of a paper's conceptual company lies, and $\mathrm{FM}$ (*first-mover*) is the share of that company published after it.

Four further features use the *citedness of a paper's neighbours* but never the paper's own citations: the mean, 90th percentile and maximum of $\log(1+c_q)$ over $\mathcal{N}_k(p)$ (`nbr_mean`, `nbr_p90`, `nbr_max`) and the mean over the after-neighbours (`after_cit`). They test whether "the wave it started became famous" adds anything to "a wave formed". A ninth feature, `lead_years`, represents a paper's position relative to the drift velocity of its topic cluster and estimates how many years it runs ahead of that trajectory. It is included as a deliberately elaborate contrast to the simple neighbourhood counts, and it is available for only 39% of the evaluation papers — a fact that turns out to matter (Section 6.3).

### 4.3 Within-year normalisation

Every feature above is temporally asymmetric. A paper from 2016 has almost the whole corpus published after it, and a paper from 2025 has almost none. Thus raw values are dominated by publication date. We convert each feature $X$ to a percentile rank **within its own publication year and field**,

$$r_X(p) \;=\; \frac{\bigl|\{q\in\mathcal{C}: y_q=y_p,\; f_q=f_p,\; X(q)\le X(p)\}\bigr|}{\bigl|\{q\in\mathcal{C}: y_q=y_p,\; f_q=f_p\}\bigr|} \;\in\;(0,1] ,$$

computed with midranks for ties and over non-missing values only, so that a paper is always compared with its own cohort. The field term acts as a partial topic control as well as a cohort control. Three families use slightly different reference populations, and the difference matters when figures are compared across sections. The anchor features and the impact axis are ranked within field × year over the full corpus; the clique features $\mathrm{WL}$ and $\mathrm{FM}$ are ranked within year over the full corpus; and the backward-density control of Section 6.4 is ranked within year against a random reference sample of 400 papers per year per field. Section 7.4 shows what happens when the step is omitted altogether. Omitting it is the difference between a result and an artefact.

### 4.4 The two axes and the typology

The **originator axis** in its basic form is the normalised after-density,

$$O_1(p) \;=\; r_{\mathrm{AD}}(p),$$

and in an experimental refined form it is the unweighted mean of the two best neighbourhood measurements, a blend with no fitted parameters:

$$O_2(p) \;=\; \tfrac{1}{2}\bigl(r_{\mathrm{AD}}(p) + r_{\mathrm{WL}}(p)\bigr).$$

The **impact axis** is the within-field-year percentile of the paper's own citation count, $I(p) = r_{c}(p)$. This is the only place where citations enter.

A note on the name. We call $O$ the *originator axis* because that is the role it is built to detect
and because the four-cell typology needs a label for the dimension. The quantity itself is a density
of later semantic neighbours, and Section 6.13 shows that a substantial part of it is explained by how
close a paper sits to the centre of its field's eventual vocabulary — which is not the same thing as
having originated anything. Readers who prefer the descriptive name may read *originator axis* as
*later-neighbourhood density* throughout without changing a single number.

Given thresholds $\theta_O$ and $\theta_I$, each paper receives one of four labels:

$$
\mathrm{type}(p)=
\begin{cases}
\text{conceptual earthquake}, & O(p)\ge\theta_O \;\wedge\; I(p)\ge\theta_I,\\[3pt]
\text{popular derivative}, & O(p)<\theta_O \;\wedge\; I(p)\ge\theta_I,\\[3pt]
\text{forgotten pioneer}, & O(p)\ge\theta_O \;\wedge\; I(p)<\theta_I,\\[3pt]
\text{ordinary}, & \text{otherwise.}
\end{cases}
$$

We set $\theta_I=0.90$ a priori (top decile of the paper's own year and field) and choose $\theta_O$ by maximising Youden's $J$ on the nominated set, giving $\theta_O = 0.772$ for $O_1$. Consequently, because $\theta_O$ is tuned on the same data used for evaluation, **every threshold-dependent number in this paper is optimistic**. Threshold-free numbers (AUC, ΔAUC) are not, and we lead with those.

## 5. Evaluation design

### 5.1 What counts as ground truth, and why it is weak

There is no established benchmark for contribution type, and no fame-blind human reference for it. We use two label sources, both LLM-derived, and the difference between them is itself one of our findings. Indeed, we describe their provenance in full, because the interpretation of every result depends on it.

**Nominated set (*n* = 140 in the main contrast).** Four independent language models, prompted separately and given no access to our features, scores or corpus, were asked to nominate from their own knowledge, first, the arXiv papers of 2016–2024 that redefined their field, judged by paradigm shift and explicitly not by citations, and second, heavily used but derivative works such as tools, benchmarks, datasets, variants and surveys. The raw nominations then went through a manual curation pass by the authors: every arXiv identifier was resolved and checked against the paper it was supposed to denote, misattributions and hallucinated identifiers were discarded, duplicates across models were merged, and items that did not in fact belong to the category they were nominated for were removed. Papers nominated in both categories were assigned to the originator category, and a third category of *underrated* papers was collected the same way, so that after matching to the corpus this yields 97 originator nominations, 45 derivative nominations and 27 underrated nominations. The main contrast restricts to those in the top impact decile, giving 96 against 44.

This set is best understood as a **machine-recalled, human-curated canon**: a consensus list of the period's most memorable papers, generated by recall and then cleaned by hand. The curation matters and we rely on it, since without it the set would contain non-existent identifiers and miscategorised papers, but what it removes is clerical error, not bias. But the set is not a human expert panel, and it remains fame-loaded by construction, because one cannot recall a canon without recalling reception. It does provide a division of *famous* papers into two roles, made by judges with no access to the measurement, which is the comparison this paper needs. It is materially weaker than the reference standards used in the disruption literature (Bornmann & Tekles, 2021, used *Physical Review Letters* editors), and replacing it is the first item of future work.

**Annotated set (*n* = 275).** To obtain labels outside the nominated set, we stratified 275 papers along both axes (high/low originator × high/low impact, plus the nominated papers) and had three independent language models label each as *originator* or *derivative* from title and abstract alone, with a one-line written rationale, blind to our features and to the stratum. Agreement was 95% unanimous, which, following Reidsma and Carletta (2008), we treat as correlated error and not as reliability, since the three annotators share a pretraining distribution. Because the sample is stratified on the score being evaluated, AUCs computed on it are within-stratum discrimination and not corpus rates, and they are marked as such wherever they appear.

The two sources differ in *task*, not in kind. One recalls names from memory, and the other classifies presented text. That difference is real and we use it, but neither is a human standard and neither is blind to fame. Section 6.7 quantifies the contamination in the annotated set, and Section 6.8 reports the consequences for the nominated set.

**Citation-frame standard (*n* = 4,607).** A third source, introduced in Section 6.14, is derived from the corpus itself rather than from any annotator. We locate the nominated and the highly-cited papers inside other papers' reference lists in 442,208 full texts, recover each one's in-text citation key, and classify the sentence around every in-text mention as framing the work as an origin or as an instrument. This is weak supervision of a different kind: noisier per item than either source above, far larger, and written by human researchers years before this study, so it carries none of the machine-annotator dependence that the other two do.

**Case studies.** For the forgotten-pioneer cell we use documented anticipation relationships, verified by hand: a paper whose idea reappears, later and more famously, in work that does not build on it.

### 5.2 Metrics and protocol

The primary metric is the area under the ROC curve for the binary contrast *originator nomination versus derivative nomination*, computed **within the top decile of cited papers**. The restriction is deliberate, and it does two things. It places both classes in the region where the citation count is nearly uninformative, so that the measurement is of the increment a citation-free instrument provides, and it holds crude topic popularity partly fixed.

Confidence intervals are percentile bootstrap intervals over papers (4,000 replicates, each statistic independently seeded). Endpoints carry a Monte Carlo error of roughly ±0.002 at this replicate count, so intervals for the same statistic quoted in different tables may differ in the third decimal. Comparisons between two scores are made with a *paired* bootstrap on the same resampled papers, and we report the **difference in AUC with its percentile interval** together with a one-sided bootstrap *p*-value, defined as the fraction of replicates in which the difference is not positive. We do not report the win-frequency as though it were a posterior probability of superiority. Trained models are logistic regressions evaluated **leave-one-field-out**, fitted on three arXiv categories and applied to the fourth. Pooling out-of-fold probabilities from four differently calibrated fold models can itself distort AUC, so we report both the pooled figure and the *n*-weighted mean of the per-fold AUCs, and draw conclusions only where the two agree.

One further protocol point deserves emphasis, because it is the obvious objection to our headline. The winning feature is the maximum of eleven candidate single-feature AUCs computed on the same 140 papers, which is selection on the evaluation set. We therefore also report a nested version, in which the best single feature is chosen *inside each training fold* and applied to the held-out field, and a max-statistic bootstrap interval that accounts for selection over all eleven candidates.

## 6. Results

### 6.1 The map

Figure 2a places the corpus and the nominated set on the two axes. The two nominated classes are indistinguishable on the impact axis, with median impact percentile 1.000 for originator nominations and 0.999 for derivative nominations, and clearly separated on the originator axis, with medians 0.927 and 0.712 (both over the full nominated classes, *n* = 97 and 45). The underrated nominations sit between them (originator 0.761, impact 0.986), which is itself informative and unflattering. The papers the judges call under-recognised sit at a median citation percentile of 0.986, only 7% fall below the impact threshold at all, and **none of the 27 falls in the forgotten-pioneer cell**. We return to this in Section 7.3.

Figure 2b shows the distributions that matter. Within the top decile of cited papers, the originator axis of the originator nominations piles up near 1, while derivative nominations spread across the whole range.

![**Figure 2** (a) The corpus (grey) and the nominated set on the two axes, with dashed lines for the operating thresholds; both nominated classes sit in the top band of the impact axis, so citations cannot separate them. (b) Within that top band the originator axis does: distribution of the originator axis for originator nominations (filled) and derivative nominations (outline).](fig/fig2_map.png)

### 6.2 A single untrained feature outperforms a trained model

Table 2 gives the single-feature AUCs we obtain on the main contrast. After-density leads at 0.758, followed by wake_lag (0.681), fraction-after (0.672) and first_mover (0.651). Notably, features built on neighbours' citedness are weak, `prior_nov` and `n_before` fall *below* chance in this contrast, and `lead_years`, the most elaborate feature in the set, is at chance and is missing for 61% of these papers.

**Table 2** Single-feature AUC, originator versus derivative nominations among top-decile-cited papers (*n* = 140: 96 versus 44). All features are within-field-year percentiles; 95% bootstrap CI in brackets; coverage is the share of the 140 papers for which the feature is observed rather than imputed. *Read as:* one citation-free feature outranks the citation count, and everything built on neighbours' citedness is at or below chance.

| Feature | Citation-free | Coverage | AUC | 95% CI |
|---|:---:|---:|---:|---|
| **after_density** | yes | 1.00 | **0.758** | [0.668, 0.838] |
| wake_lag | yes | 1.00 | 0.681 | [0.583, 0.766] |
| frac_after | yes | 1.00 | 0.672 | [0.576, 0.760] |
| first_mover | yes | 1.00 | 0.651 | [0.552, 0.747] |
| own citations (impact axis) | no | 1.00 | 0.635 | [0.531, 0.731] |
| after_cit | neighbours' citations | 1.00 | 0.610 | [0.508, 0.714] |
| lead_years | yes | **0.39** | 0.487 | [0.411, 0.566] |
| prior_nov | yes | 1.00 | 0.431 | [0.323, 0.544] |
| nbr_mean | neighbours' citations | 1.00 | 0.429 | [0.329, 0.538] |
| nbr_p90 | neighbours' citations | 1.00 | 0.422 | [0.318, 0.529] |
| n_before | yes | 1.00 | 0.417 | [0.314, 0.517] |
| nbr_max | neighbours' citations | 1.00 | 0.402 | [0.306, 0.505] |

In Table 3 we compare the untrained axis with trained models and with the citation baseline, reporting the paired difference instead of a bare ordering. Against both trained models the difference is clear and its interval excludes zero. Against the citation count the point estimate is large (+0.12), but the two-sided interval touches zero. The axis is therefore better than citations at the 5% level one-sided, and the difference is not established beyond doubt at *n* = 140.

**Table 3** Discrimination on the main contrast (*n* = 140), with paired ΔAUC against the untrained after-density axis. Pooled = AUC of pooled out-of-fold predictions; per-fold = *n*-weighted mean of the four per-fold AUCs. The point of the table is that the scores never fitted to anything come first on both accountings, and that training on more features costs accuracy instead of buying it.

| Score | AUC (pooled) | 95% CI | AUC (per-fold) | ΔAUC vs after_density | 95% CI of Δ | one-sided *p* |
|---|---:|---|---:|---:|---|---:|
| after_density $O_1$ (untrained) | **0.758** | [0.668, 0.838] | **0.764** | — | — | — |
| Originator axis $O_2$ (untrained blend) | 0.778 | [0.693, 0.855] | — | +0.020 | [−0.053, +0.097] | 0.309 |
| Nine-feature logistic (trained, LOFO) | 0.664 | [0.564, 0.756] | 0.705 | −0.094 | [−0.177, −0.015] | 0.011 |
| Four-feature logistic (trained, LOFO) | 0.640 | [0.542, 0.733] | 0.730 | −0.118 | [−0.197, −0.045] | 0.001 |
| Own citation count | 0.635 | [0.531, 0.731] | 0.619 | −0.123 | [−0.249, +0.005] | 0.030 |

![**Figure 3** Discrimination between originator and derivative nominations among top-decile-cited papers. Points are AUCs, bars are 95% bootstrap intervals. The two untrained scores outperform both trained models and the citation baseline.](fig/fig3_discrimination.png)

Three checks make the comparison harder to dismiss.

*Selection.* After-density is the maximum of eleven candidates on this set, and choosing the best single feature *inside each training fold* and applying it to the held-out field selects `after_density` in all four folds and yields the identical AUC of 0.758 (per-fold mean 0.764). A max-statistic bootstrap that accounts for selection over all eleven candidates gives an interval of [0.683, 0.839]. The lead is not manufactured by choosing the winner after the fact.

*Pooling.* Pooled out-of-fold AUC understates the trained models, because four fold models with different calibrations are being ranked against one another. On the per-fold accounting the trained models improve to 0.705 and 0.730 and the citation baseline falls to 0.619. However, the ordering is unchanged and the untrained percentile remains first at 0.764. We report both because only conclusions that survive both are safe.

*Contested nominations.* Nineteen papers in the contrast were nominated in *both* categories by different judges (BERT, GPT-3, ViT, PPO, Mask R-CNN, RAG and similar), and our construction assigns them all to the originator class. Removing them entirely leaves AUC 0.746 (95% CI 0.650–0.831) on the remaining 121 papers.

Finally, greedy forward selection over all eleven features under the same protocol picks `after_density` first and reaches 0.690 with one feature, 0.742 with two, 0.755 with three and a plateau of 0.762 with four or five. A search permitted to select on the evaluation set therefore only draws level with an untrained percentile that required no search at all.

### 6.3 Importance is not usefulness

Why does a trained model with strictly more information do worse? Figure 4 answers in two ways.

Panel (a) plots each feature's mean absolute SHAP value against its standalone AUC. Two provenance notes are needed. First, the SHAP values come from a gradient-boosting fit over the same nine features and not from the logistic models of Table 3, because tree explainers give exact Shapley values and the qualitative pattern is what matters here. Second, that fit is run on the full nominated set of 142 papers instead of the 140-paper top-decile contrast, so panel (a) pairs importances from the larger set with standalone AUCs from the contrast. The two quantities are related but not interchangeable, and one feature breaks the relationship badly. `lead_years` has the third-highest SHAP value (0.726, behind only `after_density` and `frac_after`) yet is at chance on its own (0.487), contributes nothing out of fold, and is observed for only 39% of these papers, the remainder being filled with the sample median. The fitted model leans hard on a feature that is 61% a constant. SHAP reports how heavily a model *leans*. On roughly 140 examples with nine correlated inputs, a model can lean heavily on nothing at all.

Panel (b) plots the change in leave-one-field-out AUC when each feature is removed. Removing `after_density` costs 0.072, while removing `frac_after`, `prior_nov`, `nbr_mean` or `nbr_p90` *improves* the model. This is the critical signature of overfitting at small sample size, and it is the mechanism behind Table 3.

![**Figure 4** (a) Model-attributed importance (mean |SHAP|, gradient-boosting fit) against standalone usefulness (AUC alone); `lead_years` is weighted heavily by the model, is useless alone, and is observed for only 39% of the sample. (b) Out-of-fold AUC lost when each feature is removed from the nine-feature model; four features have negative cost, i.e. the model is better without them.](fig/fig4_importance.png)

The practical recommendation is narrow but general, and it is not specific to this dataset. In small-*n* scientometric settings, attribution methods should be reported *alongside* leave-one-out ablations, standalone performance and feature coverage, never in place of them.

### 6.4 Two controls: the forward half, and the genre of the negative class

Still, two alternative explanations of Table 2 need to be excluded before the axis can be read as a role indicator.

**Is it just density?** The axis might record how crowded a paper's subfield later became, and no role at all, because in a corpus that grew by an order of magnitude over the period, papers in booming areas will have dense forward neighbourhoods whether or not they originated anything. The control is to compute the identical statistic on the *earlier* half of the same neighbourhood, so we drew a fresh anchor set, using a different random seed from the one used elsewhere, which doubles as a replication under anchor resampling. We then computed, with the same estimator, the same $m=20$ and within-year normalisation against a reference sample of 400 papers per year per field,

$$\mathrm{BD}(p) \;=\; \frac{1}{m}\sum_{q\,\in\,\mathrm{top}_m\,\mathcal{A}^{-}(p)} s(p,q), \qquad \mathrm{DD}(p) \;=\; \mathrm{AD}(p)-\mathrm{BD}(p).$$

**Is it just genre?** The derivative nominations are a mixture: 17 of the 44 are benchmarks, datasets, libraries, metrics or position reports (PyTorch, TensorFlow, XGBoost, OpenAI Gym, GLUE, SQuAD, BERTScore and similar) and 27 are method variants (DistilBERT, ALBERT, EfficientNet, MobileNetV2, TD3, SAC and similar). In practice, a benchmark paper may have a thin forward neighbourhood simply because the papers that *use* it are written in a different register, not because it originated nothing, so splitting the contrast isolates the harder comparison.

**Table 4** Controls on the main contrast. In short, the density statistic discriminates only when it is computed on the future side of the paper, and it survives, with a smaller margin, when the easy negatives are removed.

| Control | AUC | 95% CI | *n* |
|---|---:|---|---:|
| **Forward versus backward density** (fresh anchor draw) | | | |
| After-density, within-year percentile | 0.730 | [0.640, 0.812] | 139 |
| Before-density, within-year percentile | 0.550 | [0.437, 0.663] | 139 |
| After minus before, within-year percentile | 0.701 | [0.608, 0.784] | 139 |
| After-density, *raw* (not normalised) | 0.734 | [0.646, 0.815] | 139 |
| Before-density, *raw* (not normalised) | 0.697 | [0.606, 0.787] | 139 |
| **Genre of the negative class** | | | |
| Against resource negatives only (benchmarks, libraries, data) | 0.818 | [0.704, 0.915] | 113 |
| Against method-variant negatives only | 0.720 | [0.607, 0.824] | 123 |
| Citation baseline on the same two contrasts | 0.689 / 0.601 | — | |

Four readings follow, and the third is the one that changed how we describe the mechanism. First, the main result replicates under a fresh anchor draw and a different percentile reference (0.730 against 0.758). Second, the backward density is at chance at 0.550, with an interval containing 0.5, although the two quantities correlate at *r* = 0.78 across 17,789 scored papers. The discriminating quantity is the small asymmetric residual, not the level of density. Third, the explicit difference $\mathrm{DD}$ scores 0.701, *below* after-density alone. The backward term carries no signal and subtracting it adds noise, so the correct description of the mechanism is that the forward term alone carries the information, and not that a difference does. Fourth, the genre split is real but not fatal. The axis is easier against resources (0.818) than against method variants (0.720), yet on the harder contrast it still exceeds the citation baseline on the same papers (0.601) by a substantial margin. Median originator percentile is 0.927 for originator nominations, 0.732 for method variants and 0.516 for resources.

One further observation belongs here because it qualifies our own fifth contribution. Raw before-density scores 0.697 and normalises to 0.550, but raw *after*-density scores 0.734 and normalises to 0.730. The paper's central feature is thus the one temporally asymmetric quantity in the set that is largely unaffected by normalisation, because it is a bounded mean of cosines and not a count or a lag. The normalisation lesson of Section 7.4 applies to the features around it, not to it.

### 6.5 Stability across fields

In Table 5 we break the contrast down by arXiv category, and the measurement is stable in the three well-populated fields and uninformative in `cs.AI`, where only twelve nominated papers survive the top-decile restriction and the sample is too small to interpret.

**Table 5** Per-field AUC on the main contrast. *Read as:* the measurement holds in the three well-populated fields and is uninterpretable in cs.AI.

| Field | *n* | originator noms. | $O_1$ (after_density) | $O_2$ (blend) | own citations |
|---|---:|---:|---:|---:|---:|
| cs.CL | 47 | 30 | 0.800 | 0.835 | 0.685 |
| cs.CV | 37 | 26 | 0.846 | 0.843 | 0.629 |
| cs.LG | 44 | 30 | 0.729 | 0.755 | 0.564 |
| cs.AI | 12 | 10 | 0.500 | 0.400 | 0.525 |

Overall, the blend $O_2$ is higher in cs.CL (0.800 → 0.835) and cs.LG (0.729 → 0.755) and marginally lower in cs.CV (0.846 → 0.843). Pooled, its advantage over $O_1$ is +0.020 with a 95% interval of [−0.053, +0.097] (Table 3), so we report it as a robustness check and not as an improvement, and use $O_1$ wherever the typology is applied.

### 6.6 What happens outside the nominated set

In Table 6 we track the same originator axis across three label regimes. Against the nominated set it reaches 0.758, and against LLM annotations *of those same nominated papers* it reaches 0.796, but this is agreement between two LLM-derived label sources, not external validation; and against LLM annotations of a stratified open sample it falls to 0.415, with an interval that excludes chance in the wrong direction.

**Table 6** The originator axis under three label regimes, with bootstrap intervals. The axis tracks the machine-recalled canon and fails outside it, and the right-hand column shows that the open-sample labels are themselves tracking citations.

| Label regime | *n* | positives | AUC of originator axis | AUC of citation count |
|---|---:|---:|---|---|
| Nominated set (originator vs derivative) | 140 | 96 | 0.758 [0.668, 0.838] | 0.635 [0.531, 0.731] |
| LLM annotations, nominated slice | 55 | 39 | 0.796 [0.652, 0.910] | 0.598 [0.420, 0.762] |
| LLM annotations, open sample, top decile | 110 | 14 | 0.390 [0.226, 0.568] | 0.517 [0.330, 0.708] |
| LLM annotations, open sample | 220 | 18 | 0.415 [0.281, 0.552] | 0.694 [0.587, 0.794] |

However, a gap of this size has two candidate explanations. Either the method works only on famous papers, or the labels work only on famous papers, and Section 6.7 shows the second is demonstrably true, which means the gap is a joint measurement and cannot be read as the method's accuracy. Note already the right-hand column. On the open sample the *citation count* predicts the annotators' verdicts at 0.694 while the geometry predicts them at 0.415.

### 6.7 The annotators are not blind to fame

Three independent probes point the same way.

*Their own rationales.* Among the 57 papers labelled *originator*, **47.4%** of the rationales supporting the verdict explicitly invoke influence, adoption, foundational status or state-of-the-art performance ("influential model family", "foundational policy-gradient method", "widely built upon"). These are statements about reception, not about the text in front of the annotator.

*The knowledge cutoff.* Splitting the open sample by year (Fig. 5b) separates papers the annotators could have memorised from papers they could not. For papers up to 2023, the citation count predicts the annotator's label at AUC 0.821. For papers from 2025 onward, past the annotators' knowledge cutoff and where only the text is available, that falls to 0.523, i.e. chance. The signal the annotators used in the familiar era was recognition, not text, which is the graded-popularity recall documented by Mallen et al. (2023) and Kandpal et al. (2023) appearing in a scientometric task.

*Agreement with the nominating judges follows fame.* On the nominated slice, the annotators agree with the nominators on 93.5% of originator nominations (*n* = 31), which are the most famous papers in the set, on 66.7% of derivative nominations (*n* = 15), and on 55.6% of the *underrated* nominations (*n* = 9). Agreement decreases monotonically with fame, exactly as a fame-driven judge would behave.

![**Figure 5** (a) The originator axis under four label regimes of decreasing curation. (b) Fame audit of the LLM labels on the open sample: for papers in the annotators' familiar era, citations predict their verdicts far better than geometry does; past the knowledge cutoff, both collapse.](fig/fig5_weak_labels.png)

Nonetheless, the post-cutoff subset is too small to settle the question of method quality on its own (65 papers, 4 positives), but what it does settle is that the open-sample figure of 0.415 is a joint measurement of the method *and* of a contaminated label source.

### 6.8 The four cells, measured three ways

Typologies of this kind are usually evaluated against the same set used to place the thresholds, which produces a table that looks strong and means little. We therefore give three evaluations side by side in Table 7, and the trend across the columns is the result.

**Table 7** Per-class performance under three evaluations. Left: the construction-style evaluation, in which the "ordinary" row is supplied by 200 papers sampled from the 10th–50th citation percentiles and therefore cannot fail. Middle: against all 275 LLM annotations, which include the 55 nominated papers. Right: against the 220 annotations *outside* the nominated set. Thresholds are tuned on the nominated set throughout, so all three columns are optimistic. Every cell that depends on recognising originators degrades as the evaluation gets harder, and the two cells defined by the *absence* of originator-like geometry hold up.

| Class | P / R / F1 (construction) | P / R / F1 (all 275) | P / R / F1 (non-nominated 220) |
|---|---|---|---|
| Ordinary | 1.00 / 0.81 / 0.89 | 0.95 / 0.51 / 0.66 | 0.95 / 0.50 / 0.65 |
| Popular derivative | 0.56 / 0.64 / 0.60 | 0.77 / 0.50 / 0.61 | 0.84 / 0.48 / 0.61 |
| Conceptual earthquake | 0.83 / 0.75 / 0.79 | 0.39 / 0.68 / 0.50 | 0.09 / 0.36 / 0.14 |
| Forgotten pioneer | 0.09 / 1.00 / 0.16 | 0.02 / 0.25 / 0.04 | 0.02 / 0.25 / 0.03 |

Two cells survive, *ordinary* at precision 0.95 and *popular derivative* at 0.77–0.84, and both are defined by the *absence* of a dense forward neighbourhood, which is the easier half of the problem. The *conceptual earthquake* cell falls from 0.83 to 0.39 to 0.09 as the evaluation moves away from the nominated set. Part of that fall is label contamination, since the annotators under-credit exactly the non-famous originators the geometry is best placed to find, and part is a base-rate effect, since only 14 of the 220 non-nominated papers are labelled originators at all. We cannot separate the two with the data we have, and we therefore claim nothing stronger than a floor for that cell outside the canon.

The *forgotten pioneer* cell is a different matter, and we do not regard its precision of 0.02 as a measurement of anything, because four positives cannot support a precision estimate. Section 7.3 argues that this is not a sampling problem that more annotation would fix.

### 6.9 Cell purity and case studies

We also ask, for each predicted cell, what share of its members the annotators call originators (Table 8). The ordering is right, and the earthquake cell is the purest at roughly seven times the rate of the ordinary cell, but no cell is clean and the best is under one half. The figures are computed on a sample stratified by the score being evaluated and are therefore within-stratum, not corpus rates.

**Table 8** Share of papers in each predicted cell that the annotators label *originator*, on the stratified sample of 275. *Read as:* the cells are ordered correctly, but even the best of them is under one half pure.

| Predicted cell | *n* | share labelled originator |
|---|---:|---:|
| Conceptual earthquake | 92 | 39.1% |
| Popular derivative | 73 | 23.3% |
| Ordinary | 57 | 5.3% |
| Forgotten pioneer | 53 | 1.9% |

The forgotten-pioneer cell is best assessed through cases, and Table 9 lists papers that the originator axis scores highly and that are documented anticipations, in the sense that their central idea reappears later, more visibly, in work that does not build on them.

**Table 9** Anticipation case studies: papers whose central idea reappeared later and more visibly in work that does not build on them. *Orig.* and *Impact* are within-field-year percentiles; *cell* is the quadrant the paper falls in today at $\theta_O = 0.772$. The axis ranks most documented anticipations highly, but a hard threshold catches only four of the seven vindicated cases, and it misses entirely the one whose idea was re-derived in different vocabulary (last row).

| Paper (year) | What it prefigured | Orig. | Impact | Cell today |
|---|---|---:|---:|---|
| *Later vindicated by citations* | | | | |
| VQ-VAE (2017) | discrete image tokens → VQGAN, DALL·E, visual tokenisers | 0.93 | 1.00 | earthquake |
| Trajectory Transformer (2021) | RL as sequence modelling → Decision Transformer | 0.89 | 1.00 | earthquake |
| ConVIRT (2020) | contrastive image–text objective → CLIP | 0.84 | 0.99 | earthquake |
| Attend, Infer, Repeat (2016) | object "slots" → Slot Attention | 0.84 | 0.93 | earthquake |
| Scene Representation Networks (2019) | coordinate scene representation → NeRF | 0.69 | 0.99 | popular deriv. |
| Image Transformer (2018) | transformers for images → iGPT, ViT | 0.69 | 0.99 | popular deriv. |
| Stand-Alone Self-Attention (2019) | attention as the primary vision operator → ViT | 0.67 | 0.99 | popular deriv. |
| *Still uncited relative to what they prefigured* | | | | |
| MOTS … Few-Shot (2020) | tracking unseen categories → open-vocabulary MOT | 0.99 | 0.08 | forgotten |
| Trojaning Language Models (2020) | generative-trigger backdoors in language models | 0.99 | 0.05 | forgotten |
| Meaningful Models (2016) | interpretability through concepts → TCAV | 0.96 | 0.32 | forgotten |
| What You Need is Retrieval (2020) | retrieval pre-training for language models → RETRO | 0.94 | 0.20 | forgotten |
| Unbounded Cache (2017) | nearest-neighbour search over hidden states → *k*NN-LM | 0.84 | 0.72 | forgotten |
| Deep Perm-Set Net (2018) | detection as set prediction → DETR | 0.16 | 0.46 | ordinary |

The last row is the informative failure. Deep Perm-Set Net proposed detection-as-set-prediction two years before DETR made it standard, and the originator axis scores it at 0.16 — the method misses it entirely, because the follow-on wave formed around DETR's formulation rather than around its own text. Semantic wake density detects ideas whose *phrasing* propagated, and an idea re-derived in different language is invisible to it. Three of the seven vindicated cases also fall below the operating threshold, which is a useful corrective to the upper block. The axis ranks them well, but a hard cut at 0.772 would not have flagged them.

### 6.10 Comparison with published text-based indicators

Section 2.2 credits two published measures that also read importance off text. We can reimplement both on our corpus, and Table 10 runs them against our own axis on the identical 140 papers, with paired bootstrap differences.

Kelly, Papanikolaou, Seru and Taddy (2021) score a document by its textual similarity to what came before and to what came after. We follow their construction with TF-IDF vectors instead of embeddings, on exactly the same anchor design, the same $m=20$ and the same within-field-year normalisation as our own features, so the comparison isolates the representation and not the design around it. This gives a backward similarity, a forward similarity and their ratio. Arts, Melluso and Veugelers (2025) define novelty as the introduction of new terms and impact as their later reuse. We take title and abstract unigrams and bigrams with corpus frequency at least 20, determine each term's first appearance by scanning the corpus in date order, and score a paper by the number of terms it introduces, by how many later papers reuse those terms, and by reuse per introduced term.

**Table 10** Published text-based indicators reimplemented on this corpus and run on the main contrast (*n* = 140; the two Kelly similarity rows are defined for 139 of them), with paired ΔAUC against the after-density axis. All scores are within-field-year percentiles, and a positive Δ means after-density is ahead. The after-density row is recomputed here under this script's own bootstrap seed, which is why its interval differs from Table 3 in the third decimal. The bottom row is the citation baseline, repeated from Table 3 for reference.

| Indicator | AUC | 95% CI | ΔAUC vs after_density | 95% CI of Δ | one-sided *p* |
|---|---:|---|---:|---|---:|
| **after_density (this paper)** | **0.758** | [0.672, 0.841] | — | — | — |
| Arts et al., reuse per introduced term | 0.717 | [0.623, 0.800] | +0.041 | [−0.065, +0.155] | 0.225 |
| Arts et al., total reuse of introduced terms | 0.688 | [0.593, 0.778] | +0.070 | [−0.034, +0.178] | 0.097 |
| Arts et al., count of new terms introduced | 0.652 | [0.551, 0.747] | +0.106 | [−0.003, +0.217] | 0.028 |
| Kelly et al., forward/backward similarity ratio | 0.648 | [0.551, 0.741] | +0.110 | [−0.001, +0.220] | 0.026 |
| Kelly et al., forward similarity | 0.640 | [0.537, 0.743] | +0.118 | [+0.031, +0.213] | 0.004 |
| Kelly et al., backward similarity | 0.501 | [0.393, 0.608] | +0.258 | [+0.142, +0.374] | 0.000 |
| Own citation count | 0.635 | [0.531, 0.731] | +0.123 | [−0.005, +0.249] | 0.030 |

Three things follow, and only one of them flatters us.

First, the ranking is ours by a margin that is real at the bottom of the table and not at the top, since against Kelly forward similarity the paired difference is +0.118 with an interval clear of zero (*p* = 0.004) and against the raw new-term count it is +0.106 (*p* = 0.028). However, against the strongest competitor, Arts-style reuse per introduced term, the difference is +0.041 with an interval that comfortably contains zero (*p* = 0.225). On these labels and at this sample size, our axis and a well-specified term-reuse measure are indistinguishable. We therefore do not claim to beat the Arts family, only to match it while using a different signal.

Second, the two families disagree about where the information sits, and the disagreement is informative. The Arts measures score how widely a paper's *vocabulary* was taken up, and the after-density axis scores how tightly later work clusters around the paper's *position*. That these reach 0.717 and 0.758 on the same contrast, while the raw novelty half of the Arts construction (new terms introduced, without reuse) reaches only 0.652, points the same way as our own ablations. A role is discriminated by the shape of the response, not by the novelty of the paper considered alone.

Third, Kelly backward similarity lands at 0.501, which is chance to three decimals and an independent replication of the control in Section 6.4, obtained with a different representation (TF-IDF instead of embeddings), a different estimator and a different implementation. The forward half of a text neighbourhood carries the signal and the backward half carries none, and this now holds across two unrelated ways of measuring it. It is the most robust finding in the paper.

The comparison has one limit worth stating. Importantly, both reimplementations are ours, run on abstracts, and neither author group tuned them for this task. Kelly et al. worked on patents and Arts et al. on full publication text with a different and more comprehensive vocabulary construction. A reimplementation can always be argued to be a weakened version of the original. Table 10 supports the claim that after-density is competitive with the published alternatives under a common protocol. It does not support the claim that those alternatives are worse in their own settings.

### 6.11 The disruption index on these papers

The comparison in Table 10 covers the text-based family. The citation-graph family is represented by
the disruption index itself, which we now run on the same nominated papers. Each paper was resolved
through Semantic Scholar to a DOI and then to an OpenAlex work, its reference list retrieved, and its
citers paged to a cap of 1,000, counting how many of them cite none of its references and how many
cite at least one and at least five. We report $\mathrm{DI}_{\neg k}=(n_i-n_j)/(n_i+n_j)$, the CD
index with the $n_k$ term omitted, since $n_k$ needs the citers of every reference of every focal
paper and is not affordable at this scale. Omitting it rescales the index but leaves it
rank-comparable, which is all an AUC needs.

Coverage is the story, so we give it first. Of 169 nominated papers, 154 resolved to an OpenAlex work
and 125 of the 140-paper contrast received a score. Within those 125, **37% have no indexed
references at all**, and 47% had their citer list truncated at the cap. A focal paper with an empty
reference list has $n_j=0$ by construction, so its index is $+1$ whatever the paper did. We did not introduce this defect. It is the failure mode Holst et al. (2026) identify as driving a substantial part of the measured disruption decline, and it reappears here in a preprint-heavy corpus where
OpenAlex reference coverage is thin.

**Table 11** The disruption index on the main contrast, in two coverage regimes. Left: all papers
that received a score. Right: only those with at least one indexed reference, where the index is
actually defined by a comparison. ΔAUC is after-density minus the row, so positive means
after-density is ahead.

| Score | All scored (*n* = 125) | With references (*n* = 79) |
|---|---|---|
| $\mathrm{DI}_{\neg k}$, *L* = 1 | 0.622 [0.522, 0.720] | 0.473 [0.345, 0.605] |
| $\mathrm{DI}_{\neg k}$, *L* = 5 | 0.598 [0.495, 0.701] | 0.445 [0.318, 0.578] |
| after_density | 0.752 [0.660, 0.838] | 0.771 [0.662, 0.866] |
| own citation count | 0.631 [0.517, 0.733] | 0.621 [0.486, 0.740] |
| ΔAUC vs $\mathrm{DI}_{\neg k}$, *L* = 1 | +0.130 [−0.006, +0.270], *p* = 0.03 | +0.298 [+0.127, +0.458], *p* < 0.001 |
| ΔAUC vs $\mathrm{DI}_{\neg k}$, *L* = 5 | +0.151 [+0.012, +0.294], *p* = 0.018 | +0.321 [+0.148, +0.492], *p* < 0.001 |

The two columns disagree, and the disagreement is the finding. On everything that received a score
the index reaches 0.622, which is about the level of the citation count. Restricted to papers where
it is a real comparison rather than an artefact of an empty reference list, it falls to 0.473 and
0.445, both intervals straddling or below chance, while after-density is unmoved at 0.771. The
index's apparent signal on the left-hand column is therefore carried by the zero-reference records.

We want to be careful about what this does and does not show. It is not evidence that the CD index
fails in the settings it was built for; Wu et al. (2019) and Park et al. (2023) computed it on
journal literature with dense, well-indexed reference lists, and Bornmann and Tekles (2021) found
that some of its variants do track editor-designated milestones. The showing is narrower than that, and for our purposes more useful. On arXiv preprints in 2016–2024, with the reference coverage a public
citation index actually provides, a reimplemented disruption index does not separate originator
nominations from derivative nominations, and a citation-free geometric percentile does. That is the
condition under which a graph-free instrument was proposed in Section 1, and it is now measured instead of asserted.

![**Figure 6** Every competing indicator on the main contrast, with 95% bootstrap intervals. Blue is the axis proposed here, black the text-based reimplementations of Section 6.10, red the disruption index of Section 6.11 in its two coverage regimes, grey the citation baseline. Filled marker: the measure this paper proposes. The dashed line is chance. *Read as:* one measure is clear of the citation baseline and one, Kelly backward similarity, is exactly at chance, which is the control the construction predicts.](fig/fig6_indicators.png)

Three caveats bound the comparison. The omitted $n_k$ term makes this a variant of the index and not
the index; the 1,000-citer cap truncates 47% of the papers, and truncation correlates with fame; and
the 79-paper subset is small enough that its intervals are wide. A version computed on a complete
citation graph with full reference coverage might behave differently, and we would expect it to.

### 6.12 Sensitivity: the encoder, the neighbourhood, and prospective use

Three design choices could each be carrying the result rather than the construct. The encoder defines
the space, the anchor sample and the neighbourhood size define "nearby", and the neighbourhood runs to
the end of the corpus. We vary all three.

Figure 7 collects all three analyses, and the tables below give the numbers.

**The encoder.** The axis is a geometric statistic computed in one embedding space, and text-based and
citation-based views of a field are known to diverge (Xie & Waltman, 2025; Constantino et al., 2025).
We recomputed it end to end under five alternatives, holding every other step fixed, which means the
same 15,000-paper anchor set per field, the same $m=20$, the same within-field-year percentile and
74,976 texts embedded per model. Two of the five are general-purpose commercial encoders, one of them the
model used throughout, re-embedded from scratch so that the row also serves as a reproduction check.
One is a small general-purpose sentence encoder with no scientific pretraining. The remaining two,
SPECTER and SciNCL, are scientific document encoders trained to place a paper near the papers that
cite it.

**Table 12** The originator axis recomputed under six encoder configurations on the main contrast
(*n* = 140). ΔAUC is the axis as shipped minus the axis under the row, so a positive value means the
shipped configuration is ahead. The last column is the Spearman correlation between the two axes over
the same papers, which says whether the encoders rank papers the same way at all.

| Encoder | dim | AUC | 95% CI | ΔAUC | 95% CI of Δ | *p* | *ρ* with shipped axis |
|---|---:|---:|---|---:|---|---:|---:|
| OpenAI `text-embedding-3-small` (shipped) | 1536 | **0.758** | [0.668, 0.838] | — | — | — | — |
| OpenAI `text-embedding-3-small`, re-embedded | 1536 | 0.746 | [0.658, 0.831] | +0.012 | [−0.009, +0.034] | 0.136 | 0.972 |
| OpenAI `text-embedding-3-large` | 3072 | 0.740 | [0.656, 0.818] | +0.018 | [−0.035, +0.072] | 0.262 | 0.844 |
| all-MiniLM-L6-v2 | 384 | 0.679 | [0.585, 0.770] | +0.079 | [+0.004, +0.153] | 0.019 | 0.685 |
| SciNCL | 768 | 0.635 | [0.540, 0.731] | +0.123 | [+0.014, +0.227] | 0.013 | 0.466 |
| SPECTER | 768 | 0.512 | [0.418, 0.613] | +0.246 | [+0.127, +0.357] | <0.001 | 0.255 |

The encoders split into two groups, and the split is not by size. The general-purpose models land at 0.758, 0.746 and 0.740 with paired intervals containing zero and rank correlations of 0.97 and 0.84, so a different model of the same kind, and a fresh anchor draw, reproduce the figure within noise. Below them AUC and rank agreement fall together and monotonically: 0.679 at *ρ* = 0.685, then 0.635 at *ρ* = 0.466, then chance at *ρ* = 0.255. SPECTER does not merely score lower, it stops measuring the same thing.

We offer the ordering as a conjecture, not a result. The two encoders at the bottom are the two trained to place a document near the documents that cite it, which is to say trained on the very future the axis reads; an objective that folds a paper's reception into its representation would blunt a forward-time asymmetry. The confound is that our weakest general-purpose model is also our smallest, so capacity and objective are not separated here. Table 12 supports only the narrower and sufficient point: within the family of general semantic encoders the number is stable, and citation-supervised encoders should not be used for this measurement.

**The neighbourhood.** The two free parameters of the construction are the anchor sample size and the
neighbourhood size $m$. We recomputed the axis over the full cross-product of three anchor sizes
(5,000, 15,000, 50,000), five neighbourhood sizes ($m \in \{5, 10, 20, 40, 80\}$) and three random
anchor draws, that is 45 independent recomputations of the whole pipeline. The AUC ranges from 0.656
to 0.778 with a median of 0.744, and the published setting sits at 0.758, close to the middle of that
range rather than at its top. Seed-to-seed variation at fixed anchor size and $m$ is small, with a median
standard deviation over three draws of 0.009 and a largest of 0.033.

A cell's score is predicted by neither $m$ on its own (Spearman 0.72 across the fifteen anchor-by-$m$ combinations) nor the anchor count on its own (−0.52), but by their ratio, the *fraction of the field's later literature the neighbourhood covers*: Spearman 0.91. The measurement improves smoothly as the neighbourhood widens and flattens once it covers roughly half a percent of the field, so the parameter that matters is a single interpretable quantity and the construction is not perched on a tuned pair of values.

**Prospective use.** Every result so far is retrospective, because the neighbourhood extends to the
end of the corpus. A practical instrument would have to work at a fixed horizon. We therefore
truncated each paper's neighbourhood to anchors published within $W$ years of it and recomputed the
axis, comparing each truncated version against the untruncated one on exactly the same papers.

**Table 13** The axis computed from a truncated forward window of $W$ years, against the untruncated
axis on the identical surviving papers. Δ is untruncated minus truncated, so positive means
information is lost by truncating; *p* is the one-sided bootstrap probability that the truncated
version is not worse. The sample shrinks with $W$ because a paper needs $W$ years of corpus after it
to be scored at all.

| $W$ | *n* | anchors in window (median) | AUC truncated | 95% CI | AUC untruncated, same papers | Δ | 95% CI of Δ | *p* | *ρ* with untruncated |
|---:|---:|---:|---:|---|---:|---:|---|---:|---:|
| 1 year | 140 | 1,260 | 0.664 | [0.563, 0.762] | 0.744 | +0.080 | [+0.009, +0.156] | 0.013 | 0.699 |
| 2 years | 139 | 2,804 | 0.725 | [0.635, 0.814] | 0.750 | +0.026 | [−0.029, +0.082] | 0.190 | 0.811 |
| 3 years | 123 | 4,086 | 0.731 | [0.636, 0.820] | 0.740 | +0.009 | [−0.038, +0.056] | 0.361 | 0.892 |
| 5 years | 91 | 6,846 | 0.730 | [0.624, 0.830] | 0.741 | +0.012 | [−0.030, +0.059] | 0.317 | 0.935 |

One year is genuinely too short: at $W=1$ the axis falls to 0.664 and the loss relative to the full window is +0.080 with an interval clear of zero (*p* = 0.013). From two years on the loss is small and indistinguishable from zero, the curve is flat from $W=2$ to $W=5$ at about 0.73, and the rank correlation with the untruncated axis climbs from 0.81 to 0.94. A semantic wake takes about two years to form and does not sharpen much afterwards. The axis therefore cannot forecast, though neither is it purely historical: it is available roughly two to three years after publication, early enough for a retrospective portfolio review and far too late for triage of new submissions. Two accounting caveats belong with Table 13. The raw truncated density is computable at $t+W$, but its within-field-year percentile needs the whole publication-year cohort to reach $t+W$, so the normalised score arrives at the end of the publication year plus $W$; and each row is paired within itself because the surviving sample and the class balance shift with $W$, from 96 originators of 140 at $W=1$ to 50 of 91 at $W=5$.

### 6.13 What the axis is measuring: centrality in the field's later vocabulary

There is a deflationary reading of everything above, and it is the strongest objection we know how to
raise against our own result. A paper scores highly on after-density if the field's later work sits
close to it. That happens when a paper opened a direction. It also happens when a paper simply
*happened to be written in what became the field's standard idiom*, which is a property of the
paper's position, not of its influence, and which founders and fluent followers can share. On this
reading the axis is a centrality measure with a time index on it, and the word "originator" is doing
work the arithmetic does not support.

We tested this directly by building the centrality measures the objection implies and running them
against our axis. For each paper $p$ in field $f$ and year $y$, all as within-field-year percentiles
over the full 442,507-paper corpus:

- $C_1 = \cos(p, \text{centroid of } f \text{ in year } y)$, leave-one-out. How typical the paper
  was of its field *at the time*. This uses no future information at all.
- $C_2 = \cos(p, \text{centroid of } f \text{ in years } y{+}3 \dots y{+}5)$. How close the paper
  sits to where the field went. This is the deflationary account in its strongest form.
- $C_3 = C_2 - C_1$. Drift towards the future centre: how much *more* central the paper became.

**Table 14** Global centrality controls on the main contrast (*n* = 140), and what survives them.
Upper block: each measure on its own. Middle block: the axis with the centrality component removed,
under a linear and a non-parametric residualisation, both fitted on the 245,440 corpus papers that
carry no gold label. Lower block: a leave-one-field-out logistic model with and without the axis. The
$p$ column in the middle block is the one-sided bootstrap probability that the residual is at or below
chance.

| Score | AUC | 95% CI | note |
|---|---:|---|---|
| after_density (this paper) | **0.758** | [0.672, 0.841] | — |
| $C_2$, future centrality | 0.723 | [0.625, 0.813] | Δ vs axis +0.035 [−0.056, +0.130], *p* = 0.22 |
| $C_1$, contemporaneous centrality | 0.693 | [0.596, 0.784] | Δ vs axis +0.065 [−0.037, +0.169], *p* = 0.11 |
| $C_3$, drift towards the future centre | 0.553 | [0.443, 0.658] | interval contains chance |
| after_density residualised on $C_1, C_2$, linear | 0.607 | [0.494, 0.711] | *p* = 0.030 |
| after_density residualised on $C_1, C_2$, 10×10 grid | 0.692 | [0.599, 0.780] | *p* < 0.001 |
| after_density residualised on $C_1$ only | 0.638 | [0.538, 0.738] | *p* = 0.005 |
| $C_1 + C_2$, logistic, leave-one-field-out | 0.678 | [0.576, 0.774] | — |
| $C_1 + C_2 +$ after_density, logistic, LOFO | 0.700 | [0.602, 0.792] | Δ from adding the axis +0.022 [−0.015, +0.060], *p* = 0.12 |

The objection lands, and it lands partly.

It lands in the sense that $C_2$ reaches 0.723 against our 0.758, and the paired difference of +0.035
has an interval from −0.056 to +0.130. At this sample size the two are not distinguishable. A referee
who built the future-centroid cosine in an afternoon would obtain most of our number, and we would
have no basis for claiming otherwise. Corpus-wide the two are strongly related. Over the 245,608
papers where $C_2$ is defined, its rank correlation with the axis is 0.589, and a linear fit of the
axis on $C_1$ and $C_2$ explains $R^2 = 0.349$ of its variance. The axis is, in substantial part, a
centrality measure.

It lands only partly because of what happens after the centrality component is removed. Fitting the
relationship on the quarter-million corpus papers that carry no gold label, and scoring the 140
contrast papers with the residual, gives 0.607 under a linear fit and 0.692 under a non-parametric
10×10 quantile-grid fit, both above chance with the interval excluding it. Against $C_1$ alone, which
contains no future information whatever, the residual is 0.638. So there is a component of the axis
that is not field-typicality, contemporaneous or eventual, and that component carries signal on its
own. We report the linear and non-parametric residuals together because they bracket the answer rather
than agree, since a linear residual in rank space removes more than the shared component when the
relationship is curved, and 0.607 should be read as a floor, 0.692 as the better estimate.

Two further readings deserve to be stated because they cut in opposite directions and we cannot settle
between them. Residualising on $C_2$ is arguably too strict, because for a genuine originator part of
$C_2$ *is an effect of the paper*: the field's later centre of gravity moved towards it. Controlling
for a mediator of the mechanism under test removes signal that belongs to the mechanism. But $C_2$ can
equally be read as a competing explanation rather than a mediator, and on that reading the strictness
is exactly right. The difference in kind between the measures is not in dispute. $C_1$ and
$C_2$ are cosines to a single global centroid, while after-density is the mean cosine to twenty
individually nearest later papers. Residualisation therefore leaves "this paper has a tight later
family" over and above "this paper is written in the field's eventual idiom", a narrower claim than
the one the word *originator* invites.

We repeated the whole block on the 102 contrast papers published in 2021 or earlier, where the
$y{+}3\dots y{+}5$ window is complete rather than truncated by the corpus boundary. The picture is the
same or slightly stronger. The axis reaches 0.765, $C_1$ and $C_2$ both reach 0.70, $C_3$ is at chance
at 0.483, and the non-parametric residual is 0.718 (95% CI 0.614–0.814, *p* < 0.001).

![**Figure 7** The robustness block of Sections 6.12 and 6.13. (a) The axis under six encoder configurations, with the Spearman correlation to the shipped axis at the right of each row; general encoders cluster at the top, citation-supervised ones fall away. (b) The 45-cell anchor-by-neighbourhood grid, collapsed onto the one quantity that predicts a cell's score, the share of the field the neighbourhood covers; bars are the spread over three anchor draws. (c) The axis computed from a forward window of $W$ years against the untruncated axis on the same surviving papers; the band is the truncated bootstrap interval and $n$ falls from 140 to 91 as $W$ grows. (d) The vocabulary-centrality controls and what survives them. Dashed lines are chance.](fig/fig7_robustness.png)

We therefore withdraw the unqualified gloss. The axis should be described as *later-neighbourhood
density*, which is what it computes, and read as evidence that a paper sits at the centre of a tight
family of subsequent work. Whether that family exists because the paper caused it or because the paper
guessed the idiom correctly is not settled by any measurement in this paper, and Sections 7.1 and 8
are written accordingly. We can say that the measurement is not reducible to field typicality,
that it is cheap and citation-free, and that the deflationary alternative is itself a usable indicator
which we would encourage others to report alongside it.

### 6.14 A reference standard with no language model in it

Everything above is conditional on labels that came from language models. This section removes that
dependence for one evaluation, using a signal that has been sitting in the corpus the whole time.

When researchers cite a paper they say, in the sentence around the citation, what they take the paper
to be. Sometimes it is an origin — *first proposed*, *seminal*, *inspired by*, *since the introduction
of*, *pioneered* — and sometimes it is an instrument — *we use*, *as a baseline*, *we compare
against*, *we fine-tune*. Reading that distinction off text is the citation-function task (Teufel et
al., 2006; Valenzuela et al., 2015; Jurgens et al., 2018; Cohan et al., 2019), and it maps closely
onto the distinction our typology is built on. The attraction here is provenance. Every one of those
sentences was written by a working researcher, in a paper of their own, for their own reasons, years
before this study existed. No model of ours, and no model of anyone's, is in that loop.

**Extraction.** For each nominated paper we locate its title inside other papers' reference lists in
the 442,208 full texts of the corpus, read backwards from the title to the reference entry to recover
the paper's in-text citation key — numeric (`[72]`) or author-year (`Vaswani et al. (2017)`) —
find that key in the body outside the reference list, and classify the sentence it sits in. The
classifier is a lexicon of the frames above, applied only within 120 characters of the citation
marker so that a cue stays attached to the reference it belongs to, with citations bundling more than
three works, formula fragments and float captions discarded. This yields 529,323 resolved
citing-paper-to-cited-paper links and 626,738 in-text mentions across 210,994 citing papers, and 128
of the 159 nominated papers receive at least one framed mention. A paper's score is the share of its
citing papers that frame it as an origin at least once.

The rule set is coarse and we measured how coarse. A random sample of 64 framed mentions was checked
by hand against the sentence it came from, asking whether the frame really attaches to *that*
reference: 32 of 40 origin-framed mentions and 23 of 24 instrument-framed mentions were correct,
giving 0.80 and 0.96 precision and roughly 0.91 over the sampled mixture. The dominant error is a cue
that belongs to a neighbouring reference in the same sentence, which is unrelated to which paper is
being scored, so it should attenuate the measurement rather than tilt it. The coded sample is
released.

**Do human citing authors agree with the language models?** Table 15 answers this on the nominated
set directly.

**Table 15** Citation framing against the nominated labels, on the 99 nominated papers in the main
contrast that have at least ten framed citing papers (65 originator nominations, 34 derivative). The
axis and the citation count are computed on the same 99 papers, so all four rows are comparable. The
last column is the paired difference against the framing score.

| Score | AUC | 95% CI | Δ vs framing | *p* |
|---|---:|---|---:|---:|
| Citation framing, share of citers framing the paper as an origin | **0.838** | [0.748, 0.919] | — | — |
| Citation framing, share of *mentions* framing it as an origin | 0.823 | [0.730, 0.907] | — | — |
| after_density (this paper) | 0.794 | [0.697, 0.883] | +0.044 [−0.078, +0.168] | 0.249 |
| Own citation count | 0.650 | [0.531, 0.763] | +0.188 [+0.045, +0.331] | 0.006 |

They agree substantially. Papers the language models nominated as originators are framed as origins by
39% of their citing papers; papers nominated as derivatives, by 21%. The separation is 0.838 and it is
stable to how the score is defined (0.823 on mentions rather than citers) and to the minimum evidence
required (0.836 at twenty framed citers). This does not make the nominations correct, and it does not
remove the fame loading of Section 6.7, because a paper that is famous for opening a direction will be
framed as one. It does establish that the nominations are not an artefact of one machine's
opinion: they are recoverable, at this level, from the prose of tens of thousands of independent human
authors, and any reader can recompute the recovery from the released code.

Two further readings of Table 15 matter. Our axis reaches 0.794 on the same papers, and the paired
difference against the human framing score is +0.044 with an interval spanning zero, so on this
subset a geometric statistic computed from abstracts and dates is not distinguishable from reading
what thousands of citing authors wrote. And the two are only weakly related to each other, Spearman
0.341 over the same papers, so they are two different measurements that agree on the labels rather
than one measurement counted twice.

**A standard built only from framing.** The stronger use is to discard the nominations altogether.
We ran the same extraction over every corpus paper published between 2016 and 2021 that is in the top
citation decile of its field-year and has at least 50 citations — 14,149 papers, of which 13,208
receive a score after the nominated papers are removed — giving 2,989,195 citing links. Among papers
with enough evidence to estimate a framing rate, we take the top and bottom terciles as the two
classes. The result is a contrast of several thousand papers whose labels contain no language model,
no author of this paper, and no citation count.

**Table 16** The originator axis and the citation count against a reference standard built only from
how human authors frame these papers. Terciles of the framing rate, among top-decile-cited papers of
2016–2021, with the nominated papers excluded. ΔAUC is the axis minus the citation count.

| Minimum evidence | *n* | median framed mentions | after_density | 95% CI | citation count | ΔAUC | 95% CI of Δ | *p* |
|---|---:|---:|---:|---|---:|---:|---|---:|
| ≥ 5 framed citers | 6,462 | 23 | 0.566 | [0.552, 0.579] | 0.465 | +0.100 | [+0.082, +0.119] | <0.001 |
| ≥ 10 framed citers | 4,607 | 32 | 0.576 | [0.560, 0.592] | 0.459 | +0.117 | [+0.095, +0.140] | <0.001 |
| ≥ 20 framed citers | 2,685 | 55 | 0.592 | [0.570, 0.613] | 0.467 | +0.124 | [+0.097, +0.154] | <0.001 |
| ≥ 30 framed citers | 1,735 | 77 | 0.592 | [0.565, 0.619] | 0.471 | +0.121 | [+0.083, +0.157] | <0.001 |
| ≥ 50 framed citers | 909 | 128 | 0.593 | [0.556, 0.629] | 0.487 | +0.106 | [+0.052, +0.159] | <0.001 |
| ≥ 80 framed citers | 465 | 200 | 0.628 | [0.578, 0.678] | 0.516 | +0.112 | [+0.035, +0.187] | 0.002 |

The level is modest and the comparison is not. At the working threshold the axis reaches 0.576 with an
interval from 0.560 to 0.592, and the citation count on the identical papers reaches 0.459, which is
*below* chance: among equally well-cited papers, the ones human authors treat as origins are cited
slightly less, not more. The paired difference is +0.117 with an interval from +0.095 to +0.139. This
is the comparison the paper exists to make, and here it is made on labels that no model produced.

Four checks bound the reading.

*It is not an age or field effect.* Repeating the tercile split *within* each field-year cell, which
removes both by construction, gives 0.569 (95% CI 0.553–0.586) against 0.455 for citations, and the
median publication year of the two classes is 2019 in both.

*It is not a tail artefact.* Across quintiles of the framing rate, from a median of 0.116 to 0.551,
the median axis percentile rises 0.655, 0.738, 0.768, 0.766, 0.769 while the median citation
percentile falls slightly, 0.967 to 0.959. The relationship is monotone, it flattens in the upper
half, and the corpus-wide rank correlation is 0.114 for the axis against −0.074 for citations. The
framing rate is also close to independent of how many citers a paper has (0.084), so it is not a
disguised popularity count.

*The level is set by label noise.* The bottom rows of Table 16 are the informative ones. As the
minimum evidence rises from 23 to 200 framed mentions per paper, and the framing rate is therefore
estimated more precisely, the AUC rises monotonically from 0.566 to 0.628 while the sample falls from
6,462 to 465. That is the signature of a real association attenuated by measurement error in the
label, and it means 0.576 should be read as a floor rather than as the size of the effect.

*It is weaker in one field.* By field the axis reaches 0.626 in `cs.LG`, 0.597 in `cs.CL`, 0.540 in
`cs.AI` and 0.529 in `cs.CV`, against a citation baseline between 0.41 and 0.47 everywhere. In
computer vision the axis is barely above chance on this standard, which is consistent with Section
6.5 in direction but sharper, and we have no explanation for it that we can test here.

This section establishes something narrower than a validation of the typology and wider than
anything else in the paper. It does not show that the axis is accurate; 0.576 is a weak separation by any
standard. It shows that on a reference standard assembled from three million citing sentences written
by human researchers, with no model of ours in the label, a citation-free geometric percentile carries
information about a paper's role that the citation count does not carry at all. Section 8 no longer
lists label provenance as an unaddressed limitation, only as a limitation that one of our evaluations
escapes.

## 7. Discussion

### 7.1 What the two axes buy, and what is new

The contribution is not a better novelty score. It is the separation of two things that citation counts fuse: *being first* and *being used*. The empirical content is that these are separable, retrospectively, from text and dates alone, in the region where they are hardest to separate — among the papers everyone cites. That the citation count reaches 0.635 in that region while a single geometric percentile reaches 0.758 is the argument in one comparison, with the caveat that at *n* = 140 the paired interval for that particular difference just touches zero.

Thus the measure is a graph-free analogue of the disruption family. It asks a related question, whether the field's subsequent work clustered around this paper or around its predecessors, and answers it with semantic proximity and dates instead of citation links. This buys applicability in three settings where the graph is unavailable or unhelpful: preprints and other non-indexed literature, recent work where citation networks have not formed, and evaluations in which using reception to measure contribution would be circular.

On priority we are explicit. Forward textual similarity as an importance signal is established (Kelly et al., 2021; Arts et al., 2025), and we adopt it instead of claiming it. The new part is the treatment, and it has four components. The forward term is used alone and untrained and still beats a fitted combination; it is evaluated within an impact-matched stratum, which makes the comparison a role comparison and not a fame comparison; the backward control isolates the temporal asymmetry as the operative mechanism; and the genre split bounds how much of the result is the easy contrast between papers and artefacts. Sections 6.10 and 6.11 now supply the head-to-head that the first version of this work lacked, with a qualified outcome. We are ahead of the Kelly construction, level with the Arts construction, and ahead of a reimplemented disruption index on this corpus, though that last comparison says more about reference coverage for preprints than about the index in the literature it was built for.

One thing the two axes do *not* buy is the interpretation the word *originator* suggests, and Section 6.13 is where we give that up. A cosine to the field's future centroid, which contains no notion of priority at all, scores 0.723 where we score 0.758. The residual analysis says a component of our measurement is not field-typicality and carries signal on its own, but the reading the arithmetic supports is *this paper sits at the centre of a tight family of later work*, with the question of why left open. That is still the separation we claimed, since we do not measure being first and neither do we measure being used, and it is a weaker and more defensible statement than the one we began with.

### 7.2 Why the simplest version wins

The single-feature result runs against a strong default: build a feature set, fit a model. With 140 labelled examples and nine correlated inputs, the fitted model spends its capacity on noise. Four of its nine features have negative out-of-fold value, and the feature it leans on third-hardest is at chance alone and 61% imputed. The untrained percentile cannot overfit *the labels*, because nothing is fitted to them. However, it can still be favoured by a selection effect, which is why Section 6.2 reports the nested and max-statistic versions.

There is, in addition, a corollary for the field. Small-*n* label sets are the norm in contribution-type research, since designated-paper sets of one or two hundred are typical (Bornmann & Tekles, 2021). In that regime the reporting convention should be: single-feature baselines first, model-based results second, attribution methods only in the company of leave-one-out ablations and coverage figures, and every model comparison reported as a paired difference with an interval. An earlier analysis of this same dataset by the present authors reported the fitted model as the headline result; the correction is one of the findings of this paper.

### 7.3 The forgotten pioneer cannot be validated by hindsight

The fourth cell motivates the whole exercise, since a means of finding work that was right too early is the practical goal, and it is the one cell we cannot evaluate. The reason is structural, not statistical.

Yet to validate the cell one needs papers that are *genuinely* originators and *genuinely* unrecognised, but any judge asked to certify such a paper is a judge with hindsight, and both of our judges use reception as evidence. The nominating models, asked for under-recognised work, returned 27 papers with a median citation percentile of 0.986, of which **none** falls in the forgotten-pioneer cell and 52% fall below the originator threshold. Asked to name the overlooked, a hindsight judge names the moderately famous. The annotating models invoke influence in nearly half of their originator rationales and lose all discriminative power past their knowledge cutoff. A judge who could reliably certify an unrecognised originator would, in that act, be recognising it.

Consequently the cell should claim something different. We propose that it be reported as a **candidate generator**, evaluated by precision at *k* with human adjudication of a fixed shortlist, and confirmed by an external criterion that does not depend on a judge's opinion. The natural criterion is **reinvention**, meaning that the candidate's central idea reappears in a later, well-cited paper that does not cite it; this is checkable from text and from the citation graph, it requires nobody to declare a paper important, and it is exactly the pattern in Table 9.

A second, independent limit applies to this cell and cannot be removed by better labels. Within a 2016–2026 window, a forgotten pioneer is not distinguishable from a sleeping beauty that has not yet woken (van Raan, 2004; Ke et al., 2015; Glänzel et al., 2003), so a truthful name for the cell is *not yet recognised*, and the only real test is re-measurement at a longer horizon against a beauty-coefficient baseline.

### 7.4 A normalisation trap, in both directions

Any feature defined by "what came after" grows mechanically with a paper's age. Ignoring this manufactures results, and in the course of this study it manufactured them in both directions. We collect the cases in Table 17, each computed on a single fixed subset so that the raw and normalised figures are directly comparable.

**Table 17** The same features, raw and normalised within publication year, on identical subsets. On the nominated set the raw statistic hides a real signal, and on the open sample it invents one. Neither error survives normalisation, and the paper's own headline feature, shown last, is the one quantity in the set that is insensitive to the correction.

| Subset | Feature | AUC, raw | AUC, normalised | *n* |
|---|---|---:|---:|---:|
| Nominated set (originator vs derivative) | wake_lag | 0.360 | **0.681** | 140 |
| Nominated set (originator vs derivative) | first_mover | 0.448 | **0.651** | 140 |
| LLM annotations, open sample, top decile | wake_lag | 0.656 | **0.449** | 110 |
| LLM annotations, open sample, top decile | first_mover | 0.661 | **0.533** | 110 |
| Nominated set, backward density (§6.4) | before_density | 0.697 | **0.550** | 139 |
| Nominated set, forward density (§6.4) | after_density | 0.734 | 0.730 | 139 |

*False negatives.* On the nominated set, raw wake lag gives AUC 0.360, apparently a strong *anti*-signal, as if originators were followed sooner than derivatives. The explanation is era composition, since originator nominations in this set have median year 2020 and derivative nominations 2018, and the raw feature largely reads that difference. Normalised within year, the same feature is the second-best single predictor at 0.681. Raw first-mover behaves the same way, with 0.448 becoming 0.651.

*False positives.* On the open high-impact sample the direction reverses. Raw wake lag gives 0.656 and raw first-mover 0.661, both of which we initially read as a genuine second signal operating outside the nominated set. Normalised, they are 0.449 and 0.533, at or below chance. The era confound now runs the other way, since fame-loaded labels prefer older papers and older papers mechanically score higher on both raw statistics. The intervals on these two rows are wide (roughly ±0.17 at *n* = 110 with 14 positives), so the individual numbers should not be over-read, and the pattern across all five rows is the point. The backward-density control is the third instance, with 0.697 collapsing to 0.550, and it is the one where failing to normalise would have led us to the wrong conclusion about the mechanism itself.

By contrast, the last row of Table 17 is the qualification. After-density is a bounded mean of cosine similarities rather than a count or a lag, and it barely moves under normalisation (0.734 → 0.730). The trap applies to the counts and lags around it, and knowing which of your features is exposed is part of the lesson.

### 7.5 Practical use

Our instrument is cheap. Embedding the 442,507-paper corpus cost approximately two US dollars of API time, the neighbourhood features are a single pass against a 15,000-paper anchor set, and a query against the resulting index runs in about 100 milliseconds. There is no training step and no citation graph. This makes the axis usable as a *contextual retrieval* device instead of an evaluation instrument. Given a topic, one can rank its papers by originator score to surface the works a wave formed around, and filter by impact percentile to look specifically in the low-recognition corner. A public browser over the full corpus is provided for this purpose.

Nevertheless, we would not recommend the axis as an evaluation instrument for individual papers or people. Among the cells that carry a positive claim, precision against held-out labels reaches 0.84 for popular derivative and 0.09–0.39 for conceptual earthquake. The *ordinary* cell reaches 0.95, but that cell is defined by falling below both thresholds and asserts nothing about a paper beyond its being unremarkable on two axes. The blind spot, namely ideas re-derived in different language as in the DETR case, is systematic and not random, and the impact axis is uninterpretable for papers younger than about three years (Table 1).

## 8. Limitations and threats to validity

**Label provenance is the dominant limitation, for two of the three label sources.** The nominated and annotated sets both originate with language models. The nominated set was manually curated by the authors, with identifiers checked, misattributions removed and categories verified, which makes it clean but not neutral — it is a machine-recalled canon and is fame-loaded by construction. The annotated set is fame-contaminated by our own measurement, and its 95% unanimity reflects shared pretraining and not independent confirmation (Reidsma & Carletta, 2008). We report no *κ* or *α* against a fame-blind human reference because no such reference exists for this task. Every result in Section 6 except those of Section 6.14 should be read as discrimination with respect to weak, correlated, hindsight-loaded labels. The comparisons *between* methods, which are run on identical labels, are more trustworthy than the absolute levels. Section 6.14 escapes the dependence but not the weakness: its labels are human-authored and machine-free, and they are also coarse, since the frame classifier is a lexicon with 0.80 precision on origin frames, and the separation it supports is only 0.576.

**The disruption index is computed in a weakened form.** Section 6.11 runs it, but with the $n_k$ term omitted, with citer lists capped at 1,000 and truncated for 47% of the papers, and on a corpus where 37% of the scored papers have no indexed references. The comparison is therefore against what a public citation index can deliver for arXiv preprints, not against the index as computed on well-indexed journal literature, and it should not be read as evidence about the latter.

**Genre confound is bounded, not removed.** Section 6.4 shows the axis is easier against resource papers than against method variants (0.818 versus 0.720), and we coded genre from titles by keyword, which is coarse, so the harder contrast still rests on 27 negatives.

**Threshold tuning.** $\theta_O$ maximises Youden's *J* on the nominated set, so every precision, recall and *F*₁ figure in the paper is optimistic. AUC and ΔAUC are threshold-free and unaffected.

**Estimator and sampling.** Neighbourhood features are computed against a random 15,000-paper anchor set per field. The conditional pool $\mathcal{A}^{+}(p)$ shrinks for recent papers, so the top-20 estimator has higher variance there, and within-year normalisation corrects the level but not the variance. The annotated sample is stratified on the score being evaluated, so AUCs on it are within-stratum figures and not corpus rates. Citation counts are one Semantic Scholar snapshot with known gaps.

**Impact axis validity.** The 90th within-year percentile corresponds to 318 citations in 2016 and 7 in 2025 (Table 1). Therefore typology assignments for papers younger than roughly three years are not meaningful, and we exclude them from all reported results.

**Domain and representation.** All results come from four computer-science arXiv categories, embedded from title and abstract. Section 6.12 ablates the encoder. Within the family of general-purpose encoders the figure is stable (0.758, 0.746 and 0.740, rank correlations 0.97 and 0.84), but under encoders trained on the citation graph it falls to 0.635 and to chance, and SPECTER correlates with the reported axis at only ρ = 0.255. The reported level is therefore conditional on using a general semantic encoder, and we do not claim representation-independence. The mechanism also assumes follow-on work is lexically recognisable as such, and the Deep Perm-Set Net case shows what happens when it is not.

**The axis is under-identified.** Section 6.13 is the strongest objection we can raise against our own reading, and it is only partly answered. A global future-centrality cosine matches our axis to within bootstrap noise, corpus-wide the two correlate at 0.589, and a linear fit of the axis on contemporaneous and future centrality explains 35% of its variance. A component survives residualisation — 0.692 non-parametrically, 0.607 linearly, 0.638 against contemporaneous centrality alone — but no measurement in this paper separates *the field moved towards this paper because of it* from *this paper was written in the idiom the field adopted*. We name the quantity for what it computes and leave the causal reading open.

**Small subgroups.** The `cs.AI` breakdown rests on twelve papers and should not be interpreted.

**Generalisation.** Additionally, the gap between 0.758 on the nominated set and 0.415 on the open sample is unresolved. We have shown the labels are contaminated. We have *not* shown the method is unaffected.

## 9. Conclusion

A paper's role in the movement of its field leaves a geometric trace: the region of idea-space around it is empty before and crowded after. Measured as the mean similarity to the twenty nearest papers published afterwards within a fixed random probe of its field, expressed as a percentile within the paper's own year and field, that trace separates originator nominations from derivative nominations at AUC 0.758 among the papers everyone cites. That is above the citation count (0.635; ΔAUC +0.12, one-sided *p* = 0.03), above trained models over four and nine features (ΔAUC +0.12 and +0.09, both intervals excluding zero), above a reimplemented Kelly-style forward similarity (0.640), level with a reimplemented Arts-style term-reuse measure (0.717, Δ +0.04 with an interval containing zero), and above a disruption index computed from OpenAlex, which reaches 0.622 overall but 0.473 once the papers with no indexed references are removed. The feature is selected first in every fold, it replicates under a fresh anchor draw and under a second general-purpose encoder, it survives removal of the contested nominations, it holds against the harder half of the negative class, and it is stable across a 45-cell grid of its two free parameters. Its backward counterpart is at chance under two independent implementations, so the discriminating quantity is the temporal asymmetry of the neighbourhood and not its density. Truncating the neighbourhood to a two-year forward window costs nothing measurable, so the measurement is available a few years after publication rather than only at the end of the record. No citation information enters it at any point.

The same study shows the limits, and two of them are severe. The first is interpretive. A cosine to the field's *future* centroid, a measure with no notion of priority in it at all, reaches 0.723 against our 0.758 on the same papers, and we cannot distinguish the two. Removing that component leaves 0.692, so the axis is not merely field-typicality, but it is not origination either, and we name it for what it computes: the density of a paper's later semantic neighbourhood. The second is evaluative. Two of the four contribution types survive evaluation outside the nominated set, and both are defined by the *absence* of originator-like geometry; the conceptual-earthquake cell degrades sharply as the evaluation moves away from the canon; and the forgotten-pioneer cell cannot be validated by any retrospective judge, because retrospective judges use reception as evidence, a claim we support by showing that judges asked for under-recognised work return papers in the top 1.4% of citations.

On the problem that motivated the strongest objection to this work, the label source, we have made one move rather than a promise. Section 6.14 builds a reference standard out of how human authors frame these papers in the sentences where they cite them, recovered from three million citing links in full texts that were written before this study began, and it contains no language model anywhere. Human framing recovers the machine nominations at 0.838, and on the framing-only standard the axis reaches 0.576 where the citation count reaches 0.459, below chance. The level is weak and the comparison is not, and the fact that the comparison sharpens as the framing rate is estimated more precisely says the weakness is in the label rather than in the association.

Three lines of work follow. A frame classifier trained rather than written by hand, which would lift the ceiling that Section 6.14 runs into. A repeat of the indicator comparison on a citation graph with full reference coverage, which is the one thing Section 6.11 could not obtain. And an experiment that separates the two readings of the axis we could not separate here, by testing whether a paper's later neighbourhood forms around it in fields where the same idea appeared twice in different vocabularies. Until then the claim is narrow and, we think, worth making: within the crowd of papers everyone cites, the ones a wave formed around are visible from text and dates alone, without asking who was cited, and human citing authors and this geometry agree about which ones they are.

## Data and code availability

Every number and figure in this paper is regenerated from the corpus by the accompanying scripts:
`paper_stats.py` (main statistics), `paper_stats2.py` (paired differences, nested selection, genre and
contested-nomination controls, coverage, label-regime intervals), `control_before_after.py`
(backward-density control), `baselines_text.py` (Kelly- and Arts-style reimplementations of Section
6.10), `fetch_cd.py` and `cd_score.py` (the disruption index of Section 6.11),
`ablation_embeddings.py` and `ablation_openai_large.py` (the encoder ablation of Section 6.12),
`robustness_grid.py` (the 45-cell anchor-and-neighbourhood grid and the truncated-window analysis of
Section 6.12), `vocab_centrality.py` (the centrality controls of Section 6.13), `frames_meta.py`,
`citation_frames.py`, `citation_frames_open.py` and `citation_frames_eval.py` (the citation-frame
analysis of Section 6.14), `backward_analysis.py` (SHAP
values and ablation), `metrics4.py` (construction-style evaluation) and `paper_figs.py` (figures). The
label files, the nomination rationales used in the fame audit of Section 6.7, the per-paper
citation-frame table and the hand-coded audit sample behind the precision figures of Section 6.14 are
released with the code. An interactive browser over the full
corpus, exposing all axes and the four-class labels as filters, is available at
https://kindyak.github.io/publications-novelty-detection.

One reproducibility note belongs here rather than in a footnote. The feature files shipped with this
paper were produced by a version of `pioneer_v3.py` that created its random generator once per batch
of fields rather than once per field, so a field processed second in a batch drew its 15,000 anchors
from an advanced generator state. The released script seeds per field. Re-deriving the axis from the
raw embeddings with the per-field seed reproduces the shipped values exactly in `cs.CL` and `cs.LG`
and at Pearson *r* = 0.970 and 0.982 in `cs.CV` and `cs.AI`, the two fields that were processed
second; the discrepancy is one anchor resample and is bounded by the seed-to-seed variation reported
in Section 6.12, whose median across the grid is 0.009 AUC. We report it because a reader who runs the
released script will get numbers that differ in the third decimal from the shipped parquet files, and
should know why.

## Declarations

**Author contributions.** *[To be completed on submission in CRediT terms. The corresponding author
designed the study, implemented the pipeline and the evaluation, and wrote the manuscript.]*

**Funding.** *[To be completed on submission.]*

**Institutional review board statement.** Not applicable. This study analyses published scientific
documents and citation metadata and involves no human participants or animals.

**Informed consent statement.** Not applicable.

**Data availability statement.** All source metadata is public, namely arXiv listings and abstracts, Semantic
Scholar citation records and OpenAlex reference records. Derived feature tables, the label files and
the analysis code are released as described above. The embedding vectors are derived from a commercial
API and are released as the aggregate statistics used in the paper rather than as raw vectors.

**Conflicts of interest.** The authors declare no conflict of interest.

**Use of artificial intelligence.** This declaration is unusually load-bearing here, because language
models are part of the object of study and not only a writing aid, so we separate the two roles.

*As a measurement component.* The reference labels evaluated in this paper were produced by large
language models, in the two modes described in Section 5.1, namely nomination from parametric memory and
classification of presented title and abstract. The authors then curated the nominated set manually,
checking every identifier, removing misattributions, resolving papers nominated under two categories
and dropping items that did not belong in the category claimed. Sections 6.7, 7.3 and 8 report what we
were able to measure about the resulting bias rather than assert that curation removed it. Document
embeddings were computed with commercial embedding models, named in Section 3 and ablated in Section
6.12.

*As a writing aid.* The authors used a large language model while preparing the manuscript, for code
review, for drafting and revising prose, and for checking the internal consistency of numbers between
text, tables and the underlying result files. Every analysis was specified, executed and verified by
the authors against the released scripts, and every number reported in the paper was read back from a
result file rather than taken from generated text. The authors take full responsibility for the
content of the manuscript, including all claims, numbers and citations.
