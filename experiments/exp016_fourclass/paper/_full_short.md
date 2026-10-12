# Who Started the Wave? Mapping Scientific Contribution Roles Beyond Citations to Find Candidate Wave-Forming Papers

**Kirill Yakunin**^1^ · **Rustam Mussabayev**^1,2^ · **Alexander Krassovitskiy**^1,2^

^1^ Laboratory for Analysis and Modeling of Information Processes, Institute of Information and
Computational Technologies, Almaty 050010, Kazakhstan

^2^ AI Research Lab, Satbayev University, Almaty 050013, Kazakhstan

\* Correspondence: yakuninkirill671@gmail.com

## Abstract

Citation counts measure scientific reception but do not distinguish the roles papers play in the development of a field. We find that these roles leave a temporal semantic signature that can be recovered from text and publication time alone, without a citation graph. Using 442,507 arXiv papers from four computer-science fields, we introduce later-neighbourhood density, a simple cohort-normalised measure of a paper's semantic wake: its similarity to the nearest subsequently published papers, ranked within publication year and field. We first evaluate the measure against a weakly supervised reference set assembled from LLM-agent nominations followed by manual curation. Within the top citation decile, this single untrained statistic separates nominated originators from influential derivative works with AUC 0.758, compared with 0.635 for citation count, and outperforms trained multi-feature models. The signal is specifically temporal rather than a generic property of semantic density: the corresponding backward-looking statistic is near chance, while the forward measure becomes stable after roughly two years of subsequent literature. Under a common evaluation protocol, later-neighbourhood density matches the strongest reimplemented text-based indicator and remains informative where citation-based disruption measures are limited by incomplete reference coverage. To test whether the result depends on machine-generated labels, we construct a second reference standard from nearly three million citing links, using how researchers themselves frame cited work as an origin or an instrument. The two standards agree strongly (AUC 0.838). On 4,607 papers labelled from citation framing alone, later-neighbourhood density again separates these roles (AUC 0.576), whereas citation count performs below chance (0.459). Crossing the semantic-wake axis with conventional citation impact yields a four-cell typology of conceptual earthquakes, popular derivatives, forgotten pioneers, and ordinary papers. A substantial share of the signal is explained by proximity to the vocabulary a field later adopts, revealing an interpretive confound for forward-looking semantic indicators and motivating a deliberately non-causal reading. The resulting framework provides a simple and scalable way to map scientific contribution roles and surface papers around which subsequent research waves formed.

**Keywords** scientometrics · science of science · scientific contribution roles · citation-free indicators · semantic neighbourhoods · research evaluation

## 1. Introduction

Bibliometric evaluation rests on the citation count, a quantity that measures *reception* and is routinely read as a proxy for *contribution*. Within the top decile of cited machine-learning papers one finds, side by side, the paper that introduced the transformer architecture and papers that supplied a widely used software library, a benchmark dataset, or a careful empirical comparison. All are heavily cited, and only some changed what the field went on to do. Citation impact is multidimensional, and collapsing it to a count discards the dimension that matters most for the history of ideas [1].

Existing instruments for separating these roles are built on the citation graph. The disruption index and its relatives ask whether a paper's citers go on to cite its predecessors. A consolidating paper's audience keeps citing what came before, a disruptive paper's audience does not [2–3]. However, they inherit three properties of the graph they are computed on. They need a reasonably comprehensive citation network, they need enough elapsed time for that network to form, and they are only as good as the coverage of the underlying index, a dependence that a decade of critique has made concrete [4–6]. For preprints, for very recent work, for poorly indexed literatures, and for any evaluation in which using reception to measure contribution would be circular, a graph-based instrument is either unavailable or question-begging.

This paper asks a narrower question: **how much of a paper's role can be read off the geometry of its semantic neighbourhood in time, using no citation information at all?**

The intuition takes one sentence. If a paper opened a line of work, the region of idea-space around it should be *empty before it and crowded after it*, whereas if a paper consolidated or applied an idea that was already forming, the region should be crowded on both sides. Turning that into a measurement requires care about a single confound, namely that older papers necessarily have more of the corpus published after them, which we handle by expressing every temporally asymmetric quantity as a percentile within its own publication year and field.

We do not forecast, and forecasting citation impact from content is in any case a mature subarea with well-documented ceilings [7–8]. Our purpose is diagnostic, on the *identification* side of the distinction Park and Yi [9] draw between identifying what a paper was and predicting what it will become. The intended use follows. A research-evaluation office or a literature-mapping tool has to answer questions of the form *which of these well-cited papers actually started something* on corpora where the citation graph is thin, recent or beside the point, and an indicator that needs neither a graph nor a trained model can be recomputed over a whole field for the price of an embedding pass. That makes it a filter over a large corpus rather than a verdict on a single paper, and Section 7.4 states where we would and would not use it.

A word on evidence, before any result. No benchmark of contribution type exists, so the axis is
evaluated against two reference standards of different origin, and we report what each can and
cannot support. The first is machine-generated. Four language models, working independently as agents,
each surveyed one field of the arXiv record, drawing both on what they already knew of it and on what
they retrieved and read, and returned two lists: the papers that redefined the field, and the heavily
used but derivative works of the same period. The authors then resolved and curated every nomination by
hand. The second is human-authored and contains no model at all: a paper is labelled by how the
researchers who cite it describe its role in the sentence where the citation appears, read off three
million citing links in the corpus's own full texts. The first leans towards well-known papers, since
any list of what mattered is partly a record of what was noticed, and the second does not, which is why
the paper reports both. Section 5.1 says where each comes from, and throughout, discrimination is reported as the area under the ROC curve (AUC), the probability that a randomly drawn originator scores above a randomly drawn derivative, where 0.5 is chance. Differences between two scores are always reported as a paired difference with an interval rather than as a bare ordering.

We make four contributions.

1. **A citation-free indicator of contribution type, and a typology built on it.** We define a family
of temporal-neighbourhood features, identify which one carries the signal, and cross it with a
conventional impact axis to obtain four interpretable contribution types (Section 4). It needs no
citation graph, no training and no labels, costs one embedding pass over a corpus, and truncating
the forward window shows it is stable from a two-year horizon onwards, so it is computable a few
years after publication rather than only at the end of the record (Section 6.7).

2. **A methodological result for small-*n* contribution research.** One untrained within-year
percentile outperforms trained models over four and nine features, with paired ΔAUC intervals that
exclude zero, and it is selected first in every leave-one-field-out fold (Section 6.2). Designated
reference sets in this literature run to dozens or low hundreds of papers, and in that regime a fitted
model over correlated inputs spends its capacity on noise while attribution methods report it as
importance. We give the diagnostic that shows this happening and the reporting convention that
avoids it (Section 7.1).

3. **A head-to-head benchmark of the competing indicator families, and a confound that applies to all
of them.** Text-based and graph-based measures of contribution type are usually reported on
different corpora against different standards. We reimplement the measures of Kelly, Papanikolaou, Seru and Taddy [10] and of Arts, Melluso and Veugelers [11], together with a disruption index from OpenAlex. All of them are
run all of them against ours on the same nominated papers, where the two text measures reach 0.640
and 0.717 on all 140 and the disruption index reaches 0.622 on the 125 it can score, falling to 0.473
on the 79 with indexed references
(Section 6.6). Separately, the backward half of a semantic neighbourhood is at chance (AUC 0.550
against 0.730) although the two halves correlate at *r* = 0.78, so what carries the signal in this
family of measures is temporal asymmetry and not density (Section 6.4). The confound is that a
single cosine to where a field's vocabulary later went reaches 0.723 against our 0.758, a
difference we cannot distinguish from zero. It applies to any indicator built on forward textual
similarity, ours included, and we quantify what survives it (Section 6.4).

4. **A reference standard for contribution type that contains no language model, released with the
paper.** The labels are extracted by a rule-based pipeline from 2,989,195 citing links in
442,208 full texts, with hand-audited precision of 0.80 on origin frames and 0.96 on instrument
frames. It scores 4,607 papers, it is independent of any model's opinion, and it can be used to
validate other novelty and disruption indicators, not only ours. On it the axis reaches 0.576
against 0.459 for the citation count, and it agrees with the machine-generated nominations at 0.838
while correlating with our axis at only 0.341 (Section 6.8).

## 2. Related work

### 2.1 Measuring the *type* of a contribution from the citation graph

The instrument closest to ours is the disruption (CD) index, introduced by Funk and Owen-Smith [2] for patents and brought into scientometrics by Wu, Wang and Evans [3]. It partitions the citers of a focal work into those who cite it alone, those who cite it together with its references, and those who cite only its references, and summarises the balance in a single number, positive when a work eclipses its own antecedents and negative when it is cited alongside them. Its construct, *opening a direction* versus *developing one*, is the construct we address, and Park, Leahey and Funk [12] applied it to 45 million papers and 3.9 million patents to argue that science has become less disruptive over time.

The substantial subsequent literature is a critique of the instrument rather than of the finding, and it is instructive for anyone proposing an alternative. The index depends on the citation window, is biased by citation inflation as reference lists grow, suffers truncation and exclusion bias in its patent versions, and can be driven substantially by records with zero backward references [4–6,13–14]; Leibel and Bornmann [15] survey the resulting variants, and Ruan et al. [16] question what the index measures at all. Convergent validity against non-citation evidence has been modest. Variants have been ranked against F1000Prime peer tags [17] and against milestone papers designated by *Physical Review Letters* editors [18], and researchers' own assessments of their groundbreaking work do not track disruption scores at all [19]. Two things follow. First, ranking indicator variants against a small designated set is the accepted evaluation design here, and Section 6.6 follows it. Second, we make no temporal-trend claim of any kind, because within-year normalisation forecloses exactly the inference on which the disruption literature has been most contested.

### 2.2 Novelty from text and embeddings

A parallel tradition measures novelty as unusual recombination of prior work. Uzzi, Mukherjee, Stringer and Jones [20] scored journal-pair co-citation frequencies against a degree-preserving null and crossed tail novelty with median conventionality, giving the field its original two-by-two typology of papers and a direct ancestor of our grid. Variants followed for first-time journal pairs [21], keyword pairs [22] and moves in a chemical-entity graph [23], alongside evidence that novelty is *penalised*, in randomised grant evaluation [24] and in careers [25]. Embedding methods then replaced the discrete "has this pair been seen before?" test with continuous distance [26]; Shibayama and Wang [27] made the analogous move on the citation graph, and Bornmann et al. [28] tested the discrete indicators against F1000Prime peer tags.

Most relevant here, two lines abandon the citation graph entirely and define both novelty *and* importance from text. Kelly, Papanikolaou, Seru and Taddy [10] measure a patent's importance as its textual similarity to *subsequent* documents, and Arts, Melluso and Veugelers [11] measure novel ideas in publication text and report that novel papers have more intellectual neighbours published after them; Arts, Hou and Gomez [29] provide the corresponding patent-text data. Because the priority relation is close, we state it directly. **The idea that forward textual similarity carries information about a work's importance is not ours. It is Kelly et al.'s and Arts et al.'s, and we build on it.** Our own addition is the treatment around it. The forward term is used *alone and untrained*, it is normalised within publication year and field, and it is evaluated *within a stratum matched on impact*, which is what turns an importance proxy into a role indicator. Section 6.6 runs both families head-to-head against ours on the same 140 papers. Zhao and Zhang [30] review the wider family of novelty measures and conclude that the measures are heterogeneous and their validity unsettled for want of a common ground-truth corpus, which is the context in which any single figure in this literature, ours included, should be read.

### 2.3 Prediction and field mapping

Two adjacent literatures bound the problem. The first is the forward problem, predicting citation counts from content, which is mature and produces the field's sharpest negative results, since per-paper predictions from mechanistic models can be worse than naive extrapolation [31–32], the apparent predictive power of cumulative indicators is substantially autocorrelation [7], and the gap between explanation and prediction is systemic [8]. The target is lossy in any case, since delayed recognition — sleeping beauties and the beauty coefficient [33–34] — establishes that a citation count at a fixed window is a non-monotone readout of a paper's eventual standing, which bears directly on our fourth cell (Sections 7.2 and 8). We do not forecast.

Field mapping supplies the representations we work in: bibliometric maps place documents through relational proxies such as co-citation and direct citation [35–37], whereas representation learning distils the citation graph into a text encoder, as in SPECTER and SciNCL [38–39]. Both are ablated in Section 6.7, and the closest precedent for our design is Tshitoyan et al. [40], who evaluate embedding neighbourhoods built from historical time slices strictly against the future. Two recent comparisons bear on the encoder choice. Text-based and citation-based maps of a field overlap only weakly [41], and graph embeddings recover disciplinary structure better than text, though text does remarkably well given how much less information it uses [42]. This literature assigns a paper a *position*, or else predicts a *field-level* event. It does not assign a time-asymmetric *role* read off the paper's own future neighbourhood.

### 2.4 Weak supervision, language model labels and citation function

One of our two label sources comes from language models, so this literature is method and not background. LLM judges are known to carry position and presentation biases [43–44], and agreement with humans varies sharply by property, so a judge must be validated per task rather than assumed [45]. In scientometrics specifically, ChatGPT's research-quality scores were found insufficiently accurate for evaluation [46], and GPT-4 feedback on papers overlaps human reviewers at roughly reviewer–reviewer rates yet is systematically generic [47]. Zero-shot LLM annotation can beat crowdworkers [48], but such labels are best treated as *partial* labels requiring human validation [49]. The contamination literature explains why ours behave as they do. Memorisation grows with duplication in the training corpus [50] and parametric recall is graded by entity popularity [51–52], so a model asked which papers defined a field between 2016 and 2024 answers partly out of that popularity-graded memory, whatever else it consults, and Section 5.1 draws the consequence. Weak supervision supplies the machinery for noisy labels [53] together with the decisive caveat that random annotator disagreement is benign whereas *systematic* disagreement is learnable and inflates measured performance [54].

Two consequences therefore shape our design. The first is that agreement among models drawn from similar pretraining data is correlated error rather than independent confirmation, so the nominated set is treated as one label source and not as four. The second is that the mechanism by which label bias inflates measured performance requires a *learner* that can absorb the bias, so we keep the headline score untrained, and a fixed percentile of publication-time geometry has no capacity to absorb anything. This does not make the labels good, but it closes one specific route by which bad labels flatter a method.

A second, independent source of labels is the text that already exists. Citation-function analysis classifies what a citing sentence *does* [55–58]. The attraction for our problem is that a citing sentence is written by a working researcher, in their own paper, without being asked anything by us, and that framing a work as an origin rather than as an instrument is close to the distinction our typology is built on. Building on this, Section 6.8 assembles a reference standard from framing alone.

### 2.5 Position of this work

The disruption family answers the role question but needs the citation graph. The text-novelty family works from text but scores novelty or importance instead of role, and the mapping family assigns positions instead of roles. None of them evaluates a role indicator *within a stratum matched on impact*, which is the only comparison whose answer cannot be a restatement of how much a paper was cited.

## 3. Data

**Corpus.** We use all arXiv papers in the four computer-science categories `cs.CL`, `cs.CV`, `cs.LG` and `cs.AI` from 2016 to early 2026: 442,507 papers (`cs.LG` 161,664; `cs.CV` 146,136; `cs.CL` 72,236; `cs.AI` 62,471). For each paper we retain the title, the abstract, the first-version submission date and a citation count.

**Representation.** We embed the title and abstract concatenated and truncated to 1,200 characters with the OpenAI `text-embedding-3-small` encoder (*d* = 1536) and *L*²-normalise, so that the inner product of two embeddings is their cosine similarity. Section 6.7 repeats everything under five other encoders.

**Citations.** Citation counts come from the Semantic Scholar Academic Graph [59] in a single snapshot, and they enter the method in exactly one place, the impact axis, and are never used to compute the originator axis. Their known incompleteness constitutes a limitation we return to in Section 8.

Table 1 shows the composition by year together with a quantity that matters for interpreting the impact axis, namely the raw citation count at the 90th percentile of each year. All typology results below are restricted to papers published up to 2023.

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

Every feature below needs two things for a paper $p$: which papers are semantically nearest to it, and whether those papers came before or after it. Instead each paper is compared only with a fixed **anchor set** $\mathcal{A}$ of 15,000 papers drawn uniformly at random within its field: 15,000 cosines per paper, from which the nearest anchors before $p$ and the nearest anchors after $p$ are read off directly. Both this size and the neighbourhood size below are free parameters, and Section 6.7 recomputes everything over a grid of them. The anchor set is drawn once per field and reused for every paper in it, which makes it a **fixed yardstick** as well as a computational shortcut. Being drawn without reference to date or citations, the sample is unbiased as a sample of the field. However, it is *not* unbiased as a sample of a given paper's future. The conditional pool $\mathcal{A}^{+}(p)$ shrinks as $p$ approaches the end of the corpus, so the top-$m$ estimator is taken over fewer candidates for recent papers. Within-year normalisation (Section 4.3) removes the resulting level effect but does not equalise estimator variance, which we treat as a limitation in Section 8. Write

$$\mathcal{A}^{-}(p)=\{q\in\mathcal{A}: t_q<t_p\}, \qquad \mathcal{A}^{+}(p)=\{q\in\mathcal{A}: t_q>t_p\}$$

for the anchors published before and after $p$, and $\mathcal{N}_k(p)\subset\mathcal{A}$ for the $k$ anchors most similar to $p$. Figure 1 illustrates the construction and the resulting typology.

![**Figure 1** (a) The temporal semantic neighbourhood of a focal paper *p*. Anchors published before *p* (open circles) support the backward-looking features of Section 4.2, and anchors published after *p* (filled circles) support the forward-looking ones, chief among them later-neighbourhood density. A paper that opened new ground has an empty region behind it and a dense region ahead of it. (b) The two axes and the four contribution types. Operationally the split is at the 0.77 percentile of the originator axis and the 0.90 percentile of the impact axis; the panel is schematic, and Figure 2a shows the true distribution.](fig/fig1_method.png)

### 4.2 Features

Six features describe the neighbourhood of $p$ and use no citation information whatsoever. The last two are defined together, so five definitions follow.

**Later-neighbourhood density** (`after_density` in the released code) is the mean similarity to the $m=20$ nearest anchors published after $p$, with $m$ varied from 5 to 80 in Section 6.7. This is the key quantity of the paper. It asks whether the work that followed clustered *tightly* around $p$, as a family of follow-ups clusters around a template. We call that cluster the paper's **semantic wake**, and the term is used in that sense throughout.

$$\mathrm{LND}(p) \;=\; \frac{1}{m}\sum_{q\,\in\,\mathrm{top}_m\,\mathcal{A}^{+}(p)} s(p,q)$$

**Fraction-after** (`frac_after`) is the share of $p$'s $k=40$ nearest anchors that appeared after it, a coarse measure of how early $p$ sits in its own region:

$$\mathrm{FA}(p) \;=\; \frac{1}{k}\bigl|\{q\in\mathcal{N}_k(p): t_q>t_p\}\bigr|$$

**Prior novelty** (`prior_nov`) is one minus the mean similarity to the five nearest anchors published before $p$, and is high when $p$ has no close antecedents:

$$\mathrm{PN}(p) \;=\; 1-\frac{1}{5}\sum_{q\,\in\,\mathrm{top}_5\,\mathcal{A}^{-}(p)} s(p,q)$$

**Region maturity** (`n_before`) is $\mathrm{NB}(p)=\bigl|\mathcal{A}^{-}(p)\bigr|$, the number of anchors that predate $p$. After within-year normalisation this becomes a within-year recency index and no longer a semantic quantity, and we retain it and report how it behaves.

**Wake lag** (`wake_lag`) is computed against the *full* corpus instead of the anchor set. Let $\mathcal{K}_M(p)$ be the $M=50$ papers in $\mathcal{C}\setminus\{p\}$ most similar to $p$: the paper's *semantic clique*, its tightest conceptual company anywhere in the corpus. Then

$$\mathrm{WL}(p) \;=\; \operatorname{median}_{q\in\mathcal{K}_M(p)} y_q \;-\; y_p , \qquad \mathrm{FM}(p) \;=\; \frac{1}{M}\bigl|\{q\in\mathcal{K}_M(p): y_q>y_p\}\bigr| ,$$

where $\mathrm{WL}$ measures how far into the future the centre of mass of a paper's conceptual company lies, and $\mathrm{FM}$ (`first_mover`) is the share of that company published after it.

Four further features use the *citedness of a paper's neighbours* but never the paper's own citations. Three of them summarise $\log(1+c_q)$ over the $k$ nearest anchors $\mathcal{N}_k(p)$ — its mean (`nbr_mean`), its 90th percentile (`nbr_p90`) and its maximum (`nbr_max`) — and the fourth is the same mean taken over the after-neighbours only (`after_cit`). Together they test whether "the wave it started became famous" adds anything to "a wave formed". An eleventh feature, `lead_years`, represents a paper's position relative to the drift velocity of its topic cluster and estimates how many years it runs ahead of that trajectory. It is included as a deliberately elaborate contrast to the simple neighbourhood counts, and it is available for only 39% of the evaluation papers — a fact that turns out to matter (Section 6.2).

### 4.3 Within-year normalisation

Every feature above is temporally asymmetric. A paper from 2016 has almost the whole corpus published after it, and a paper from 2025 has almost none. Thus raw values are dominated by publication date. We convert each feature $X$ to a percentile rank **within its own publication year and field**,

$$r_X(p) \;=\; \frac{\bigl|\{q\in\mathcal{C}: y_q=y_p,\; f_q=f_p,\; X(q)\le X(p)\}\bigr|}{\bigl|\{q\in\mathcal{C}: y_q=y_p,\; f_q=f_p\}\bigr|} \;\in\;(0,1] ,$$

computed with midranks for ties and over non-missing values only, so that a paper is always compared with its own cohort. The field term acts as a partial topic control as well as a cohort control. Three families use slightly different reference populations, and the difference matters when figures are compared across sections. The anchor features and the impact axis are ranked within field × year over the full corpus. The clique features $\mathrm{WL}$ and $\mathrm{FM}$ are ranked within year over the full corpus, and the backward-density control of Section 6.4 is ranked within year against a random reference sample of 400 papers per year per field.

### 4.4 The two axes and the typology

**One quantity, and what it is called.** Everything in this paper rests on a single number, and the names below all refer to it:

- **later-neighbourhood density** is the raw statistic of Section 4.2: the mean cosine similarity from
a paper to the twenty semantically nearest papers published *after* it.
- the **later-neighbourhood density percentile** is that same statistic ranked within the paper's own
publication year and field. Every number reported in this paper is in this form; the released code
calls the column `after_density`.
- the **originator axis** is not a further quantity. It is the same percentile, named for the role it
is being used to detect when it serves as one of the two dimensions of the typology.

Where the distinction between the raw statistic and its percentile does not matter, we write
*later-neighbourhood density* for both.

In its basic form the axis is simply the later-neighbourhood density percentile, $$O_1(p) \;=\; r_{\mathrm{LND}}(p),$$

and in an experimental refined form it is the unweighted mean of the percentiles of the two strongest single features on the nominated set, later-neighbourhood density and wake lag (Table 2, AUC 0.758 and 0.681). It is a blend with no fitted parameters, each term weighted one half:

$$O_2(p) \;=\; \tfrac{1}{2}\bigl(r_{\mathrm{LND}}(p) + r_{\mathrm{WL}}(p)\bigr),$$

where $r_{\mathrm{WL}}$ is the within-field-year percentile of wake lag, the gap in years between a paper and the median year of its semantic clique (Section 4.2). Because the two were chosen by their standing on the same nominated set that the axis is evaluated on, $O_2$ is reported as a robustness check and never as the headline.

The **impact axis** is the within-field-year percentile of the paper's own citation count, $I(p) = r_{c}(p)$. This is the only place where citations enter.

A warning about the word *originator*. We use it because that is the role the axis is built to detect
and because the typology needs a name for its dimension, but the quantity itself is only a density of
later semantic neighbours, and Section 6.4 shows that a substantial part of it is explained by how
close a paper sits to the centre of its field's eventual vocabulary. That is why the descriptive name
leads, and a reader may use it throughout.

The typology is a cut of each axis at one value. Write $\theta_O$ for the cut on the originator axis and $\theta_I$ for the cut on the impact axis, both of them percentiles. Given the two, each paper receives one of four labels:

$$
\mathrm{type}(p)=
\begin{cases}
\text{conceptual earthquake}, & O(p)\ge\theta_O \;\wedge\; I(p)\ge\theta_I,\\[3pt]
\text{popular derivative}, & O(p)<\theta_O \;\wedge\; I(p)\ge\theta_I,\\[3pt]
\text{forgotten pioneer}, & O(p)\ge\theta_O \;\wedge\; I(p)<\theta_I,\\[3pt]
\text{ordinary}, & \text{otherwise.}
\end{cases}
$$

In words, a *conceptual earthquake* is heavily cited and has a dense later neighbourhood. A *popular
derivative* is heavily cited and does not. A *forgotten pioneer* has the neighbourhood without the
citations. And *ordinary* is everything else. Only the first two are claims about famous papers, and
Sections 6.5, 7.2 and 7.4 report how far each of the four can be trusted.

We set $\theta_I=0.90$ a priori, the top decile of the paper's own year and field. For $\theta_O$ we take the threshold that maximises Youden's $J$, the gap between the share of originator nominations the threshold catches and the share of derivative nominations it wrongly catches, which gives $\theta_O = 0.772$ for $O_1$. Consequently, because $\theta_O$ is chosen on the same data used for evaluation, **every threshold-dependent number in this paper is optimistic**. Threshold-free numbers (AUC, ΔAUC) are not, and we lead with those.

## 5. Evaluation design

### 5.1 What counts as ground truth, and why it is weak

There is no established benchmark for contribution type, and no fame-blind human reference for it. We
say where our label sources come from in full, because the interpretation of every result
depends on it. Two terms recur from here on. The **main contrast** is the paper's headline
evaluation, originator nominations against derivative nominations, restricted to papers in the top
decile of citations for their own field and year. That restriction is what makes it a comparison of
roles rather than of fame.

**Nominated set (*n* = 140 in the main contrast).** Four general-purpose language models — GPT-5.6, Claude Opus 5,
Qwen-3.8-Max and Kimi-K3 — were run as agents in June 2026, one per arXiv category,
working separately and with no access to our features, scores or corpus. Each worked
over the arXiv record of 2016–2024 for its own field, drawing on what it knew of that literature and on
what it retrieved and read, and returned two identified lists, one of papers that redefined the field, judged by paradigm shift and explicitly not by citation counts, and one of heavily used but derivative works of the same period, such as tools, benchmarks, datasets, variants and surveys. A manual curation
pass by the authors followed. Every arXiv identifier was resolved and checked against the paper it was
supposed to denote, misattributions and identifiers that did not exist were discarded, duplicates
across agents were merged, and items that did not belong to the category they were nominated for were
removed. Papers
nominated in both categories were assigned to the originator category, and a third category of
*underrated* papers was collected the same way, so that after matching to the corpus this yields 97
originator nominations, 45 derivative nominations and 27 underrated nominations. The main contrast restricts to those in the top impact decile, giving 96 against 44. That restriction discards one paper from each class and no more, because the models nominate famous work almost exclusively — the same fact that makes the *underrated* category useless as a source of low-impact originators, which Section 7.2 takes up. It is a restriction on the evaluation and not on the method: the typology is assigned to every paper in the corpus, and the forgotten-pioneer cell lies below the impact threshold by definition.

The set is not
a human expert panel, and it leans towards well-known work by construction: a paper cannot be put on a
list of what redefined a field without someone having noticed that it did. It does provide a division of *famous* papers
into two roles, made with no access to the measurement, which is the comparison this paper needs.

**Citation-frame standard (*n* = 4,607).** The second source, introduced in Section 6.8, is derived
from the corpus itself rather than from any annotator. We locate the nominated and the highly-cited papers
inside other papers' reference lists in 442,208 full texts, recover each one's in-text citation key,
and classify the sentence around every in-text mention as framing the work as an origin or as an
instrument. This is weak supervision of a different kind, noisier per item than the nominations and far larger, and written by human researchers years before this study, so that it carries none of the machine dependence the nominated set does. The *n* quoted here is the size of the contrast it
supports at the working evidence threshold; Section 6.8 reports five other thresholds.

**Case studies.** For the forgotten-pioneer cell we use documented anticipation relationships, verified by hand: a paper whose idea reappears, later and more famously, in work that does not build on it.

### 5.2 Metrics and protocol

The primary metric is the area under the ROC curve (AUC) for the binary contrast *originator nomination versus derivative nomination*, computed **within the top decile of cited papers**. The restriction is deliberate, and it does two things. It places both classes in the region where the citation count is nearly uninformative, so that the measurement is of the increment a citation-free instrument provides, and it holds crude topic popularity partly fixed.

Confidence intervals are percentile bootstrap intervals over papers (4,000 replicates, each statistic independently seeded). Comparisons between two scores are made with a *paired* bootstrap on the same resampled papers, and we report the **difference in AUC with its percentile interval** together with a one-sided bootstrap *p*-value, defined as the fraction of replicates in which the difference is not positive. Trained models are $L_2$-regularised **logistic regressions** evaluated leave-one-field-out (LOFO in the tables), fitted on three arXiv categories and applied to the fourth. Pooling out-of-fold probabilities from four differently calibrated fold models can itself distort AUC, so we report both the pooled figure and the *n*-weighted mean of the per-fold AUCs, and draw conclusions only where the two agree.

## 6. Results

### 6.1 The map

Figure 2a places the corpus and the nominated set on the two axes. The two nominated classes are
indistinguishable on the impact axis, with median impact percentile 1.000 for originator nominations
and 0.999 for derivative nominations, and clearly separated on the originator axis, with medians 0.927
and 0.712 (over the full nominated classes, *n* = 97 and 45). The underrated nominations sit between
them (originator 0.761, impact 0.986), which is itself informative and unflattering. Figure 2b shows the distribution that matters. Within the top decile of
cited papers the originator axis of the originator nominations piles up near 1, while derivative
nominations spread across the whole range.

![**Figure 2** (a) The corpus (grey) and the nominated set on the two axes, with dashed lines for the operating thresholds; both nominated classes sit in the top band of the impact axis, so citations cannot separate them. (b) Within that top band the originator axis does, showing the distribution of the originator axis for originator nominations (filled) and derivative nominations (outline).](fig/fig2_map.png)

Some named papers make the scale concrete before the aggregates arrive. *Attention Is All You Need*, BERT
and GPT-3 each score 0.99 on the originator axis at impact percentile 1.000, so all three land in the
conceptual-earthquake cell. PyTorch scores 0.01, OpenAI Gym 0.08, MobileNetV2 0.20, XGBoost 0.40 and
EfficientNet 0.45, every one at impact 0.99 or above, so all five land in the popular-derivative cell, Two nominated derivatives sit on the wrong side of the threshold, DistilBERT at 0.98
and ALBERT at 0.93, and they show the axis's characteristic failure. A well-executed compression of
BERT is followed by exactly the kind of tightly clustered work the statistic rewards, and nothing in
the geometry says whether that cluster formed because the paper led it or because the paper was an
early member of it.

### 6.2 A single untrained feature outperforms a trained model

Table 2 gives the single-feature AUCs we obtain on the main contrast. Later-neighbourhood density leads at 0.758, followed by `wake_lag` (0.681), `frac_after` (0.672) and `first_mover` (0.651). Features built on neighbours' citedness are weak, `prior_nov` and `n_before` fall *below* chance in this contrast, and `lead_years`, the most elaborate feature in the set, is at chance and is missing for 61% of these papers.

**Table 2** Single-feature AUC, originator versus derivative nominations among top-decile-cited papers (*n* = 140: 96 versus 44). All features are within-field-year percentiles; 95% bootstrap CI in brackets. Coverage is the share of the 140 papers for which the feature is observed rather than imputed. *Read as:* one citation-free feature outranks the citation count, and the best feature built on neighbours' citedness reaches only 0.610.

| Feature | Citation-free | Coverage | AUC | 95% CI |
|---|:---:|---:|---:|---|
| **later-neighbourhood density** | yes | 1.00 | **0.758** | [0.668, 0.838] |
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

In Table 3 we compare the untrained axis with trained models and with the citation baseline, reporting the paired difference instead of a bare ordering. Against both trained models the difference is clear and its interval excludes zero. Against the citation count the axis leads by 0.123, but the two-sided interval touches zero.

**Table 3** Discrimination on the main contrast (*n* = 140), with paired ΔAUC against the untrained later-neighbourhood density axis. Pooled = AUC of pooled out-of-fold predictions. Per-fold = *n*-weighted mean of the four per-fold AUCs. The point of the table is that the scores never fitted to anything come first on both accountings, and that training on more features costs accuracy instead of buying it. The *p* is the bootstrap probability that the ordering shown is the wrong way round.

| Score | AUC (pooled) | 95% CI | AUC (per-fold) | ΔAUC (row − axis) | 95% CI of Δ | one-sided *p* |
|---|---:|---|---:|---:|---|---:|
| later-neighbourhood density alone, $O_1$ (untrained) | **0.758** | [0.668, 0.838] | **0.764** | — | — | — |
| the same blended with wake lag, $O_2$ (untrained) | 0.778 | [0.693, 0.855] | — | +0.020 | [−0.053, +0.097] | 0.309 |
| Nine-feature logistic (trained, LOFO) | 0.664 | [0.564, 0.756] | 0.705 | −0.094 | [−0.177, −0.015] | 0.011 |
| Four-feature logistic (trained, LOFO) | 0.640 | [0.542, 0.733] | 0.730 | −0.118 | [−0.197, −0.045] | 0.001 |
| Own citation count | 0.635 | [0.531, 0.731] | 0.619 | −0.123 | [−0.249, +0.005] | 0.030 |

Three further checks then make the comparison harder to dismiss. On *selection*, later-neighbourhood density is the maximum of eleven candidates on this set, but choosing the best single
feature *inside each training fold* and applying it to the held-out field selects later-neighbourhood density in
all four folds and yields the identical 0.758 (per-fold mean 0.764), and a max-statistic bootstrap that re-selects the winner inside every replicate gives [0.683, 0.839], wider at the top for exactly that reason. Greedy forward selection permitted to
search on the evaluation set only draws level, at a plateau of 0.762. On the per-fold accounting they improve to 0.705 and
0.730 and the citation baseline falls to 0.619, but the ordering is unchanged and the untrained
percentile remains first at 0.764. On *contested nominations*, nineteen papers in the contrast were
nominated in *both* categories by different nominating models (BERT, GPT-3, ViT, PPO, Mask R-CNN, RAG
and similar) and our construction assigns them all to the originator class. Removing them entirely
leaves 0.746 [0.650, 0.831] on the remaining 121 papers.

Why does a trained model with strictly more information do worse? Because it spends its capacity on
noise. Removing `frac_after`, `prior_nov`, `nbr_mean` or `nbr_p90` *improves* the leave-one-field-out
AUC while removing later-neighbourhood density costs 0.072, and the feature the fitted model leans on third-hardest by mean absolute SHAP value, `lead_years`, is at chance on its own (0.487) and is observed for only 39% of these
papers, the rest being filled with the sample median.

### 6.3 Stability across fields

In Table 4 we break the contrast down by arXiv category, and the measurement is stable in the three well-populated fields and uninformative in `cs.AI`, where only twelve nominated papers survive the top-decile restriction and the sample is too small to interpret.

**Table 4** Per-field AUC on the main contrast. *Read as:* the measurement holds in the three well-populated fields and is uninterpretable in cs.AI.

| Field | *n* | originator noms. | $O_1$ (density percentile) | $O_2$ (blend) | own citations |
|---|---:|---:|---:|---:|---:|
| cs.CL | 47 | 30 | 0.800 | 0.835 | 0.685 |
| cs.CV | 37 | 26 | 0.846 | 0.843 | 0.629 |
| cs.LG | 44 | 30 | 0.729 | 0.755 | 0.564 |
| cs.AI | 12 | 10 | 0.500 | 0.400 | 0.525 |

### 6.4 Three alternative explanations

Three alternative explanations of Table 2 are critical and have to be excluded before the axis can be read as a role indicator. Each asks whether something other than a paper's role could produce the same number. The first two are answered cleanly and the third is not.

**Is it just density?** The axis might record how crowded a paper's subfield later became, and no role at all, because in a corpus that grew by an order of magnitude over the period, papers in booming areas will have dense forward neighbourhoods whether or not they originated anything. The control is to compute the identical statistic on the *earlier* half of the same neighbourhood, so we drew a fresh anchor set, using a different random seed from the one used elsewhere, which doubles as a replication under anchor resampling. The backward density is computed with the same estimator, the same $m=20$ and the same within-year
normalisation against a reference sample of 400 papers per year per field,

$$\mathrm{BD}(p) \;=\; \frac{1}{m}\sum_{q\,\in\,\mathrm{top}_m\,\mathcal{A}^{-}(p)} s(p,q), \qquad \mathrm{DD}(p) \;=\; \mathrm{LND}(p)-\mathrm{BD}(p).$$

**Is it just genre?** The second alternative explanation is about what the negative class is made of rather than about the axis. The derivative nominations are a mixture of two kinds of paper. Seventeen of the 44 are *resources*, that is benchmarks, datasets, libraries, metrics and position reports (PyTorch, TensorFlow, XGBoost, OpenAI Gym, GLUE, SQuAD, BERTScore and similar), and 27 are *method variants* (DistilBERT, ALBERT, EfficientNet, MobileNetV2, TD3, SAC and similar). The two are written about differently. An axis that separated registers rather than roles would therefore do well against resources and badly against method variants, and splitting the negative class in two tests exactly that. Table 5 reports both controls.

**Table 5** The first two controls on the main contrast. *Upper block:* the axis and its backward twin, both recomputed from a fresh anchor draw, which is why the axis reads 0.730 here and not the 0.758 of Table 3; that difference is anchor-resampling noise and doubles as a replication (*n* = 139, one originator nomination having no scorable backward neighbourhood). *Lower block:* the reported axis of Table 3, with the same 96 originator nominations in every row and only the negative class split, 17 resources against 27 method variants, which is why the *n* of this block do not sum to 139. The citation-count rows are point estimates on the same papers.

| Control | AUC | 95% CI | *n* |
|---|---:|---|---:|
| **Forward versus backward** | | | |
| Our axis (later-neighbourhood density) | 0.730 | [0.640, 0.812] | 139 |
| The identical statistic computed *backwards* | 0.550 | [0.437, 0.663] | 139 |
| **Genre of the negative class** | | | |
| Our axis against resource negatives only | 0.818 | [0.704, 0.915] | 113 |
| Citation count on the same contrast | 0.689 | — | 113 |
| Our axis against method-variant negatives only | 0.720 | [0.607, 0.824] | 123 |
| Citation count on the same contrast | 0.601 | — | 123 |

**Neither alternative explanation survives, and the first fails decisively.** Run backwards, the identical statistic
is at chance, 0.550 with an interval containing 0.5, even though the forward and backward versions
correlate at *r* = 0.78 across 17,789 scored papers. Two details refine that. Subtracting the backward term outright rather than ignoring it
gives 0.701, *below* the forward term alone, so the backward term carries no signal and subtracting it
only adds noise; and the whole comparison replicates under a fresh anchor draw and a different
percentile reference, 0.730 against the 0.758 of Table 3.

The genre split is real but not fatal. The axis is easier against resources (0.818) than against method
variants (0.720), so register does contribute. But on the harder contrast it still exceeds the citation
count on the very same papers (0.720 against 0.601) by a wide margin, which a register detector would
not. Median originator percentile is 0.927 for originator nominations, 0.732 for method variants and
0.516 for resources: the ordering is the one the construct predicts, not the one genre alone would
give.



#### Is it just the field's later vocabulary?
There is a deflationary reading of everything above, and it is the strongest objection we know how to
raise against our own result. A paper scores highly on later-neighbourhood density if the field's later
work sits close to it. That happens when a paper opened a direction. It also happens when a paper
simply *happened to be written in what became the field's standard idiom*, which is a property of
position, not of influence, and which founders and fluent followers can share. On this reading the axis
is a centrality measure with a time index on it, and the word "originator" is doing work the arithmetic
does not support.

**The competing measure.** To test the objection we built the measure it implies. Both are expressed as within-field-year percentiles over the
full 442,507-paper corpus, so they are on the same scale.

- **Contemporaneous centrality** is the cosine between the paper and the centroid of its own field in
its own publication year, computed leaving the paper itself out. It uses no information from the
future whatever, and it asks whether a paper was written in the ordinary language of its field at the
time.
- **Future centrality** is the cosine between the paper and the centroid of the same field over the
years $y{+}3$ to $y{+}5$. This is the deflationary account in its strongest form, and it asks whether
a paper was written in the language the field went on to adopt.

**Table 6** Global centrality controls on the main contrast (*n* = 140). Upper block. Each measure on
its own. Lower block. Our axis with the centrality component removed, by the within-cell ranking
described below, against the 245,440 corpus papers that carry no nomination. The *p* quoted in the note column of the lower block is the one-sided bootstrap probability that the residual is at or below chance.

| Score | AUC | 95% CI | note |
|---|---:|---|---|
| later-neighbourhood density percentile (this paper) | **0.758** | [0.672, 0.841] | — |
| future centrality | 0.723 | [0.625, 0.813] | Δ vs axis +0.035 [−0.056, +0.130], *p* = 0.22 |
| contemporaneous centrality | 0.693 | [0.596, 0.784] | Δ vs axis +0.065 [−0.037, +0.169], *p* = 0.11 |
| centrality drift, future minus contemporaneous | 0.553 | [0.443, 0.658] | interval contains chance |
| axis with both centralities removed | 0.692 | [0.599, 0.780] | *p* < 0.001 |
| axis with future centrality removed | 0.693 | [0.600, 0.783] | *p* < 0.001 |
| axis with contemporaneous centrality removed | 0.711 | [0.619, 0.799] | *p* < 0.001 |

*Overlap.* Over the 245,608 papers where future centrality is defined, its rank correlation with the
axis is $\rho = 0.589$, and a linear fit of the axis on both centralities accounts for $R^2 = 0.349$ of
the axis's variance. The two measures share a great deal.

*Head to head.* Future centrality reaches AUC 0.723 against our 0.758, a paired difference of +0.035
whose interval runs from −0.056 to +0.130. At this sample size **the two are not distinguishable**.

*Removal.* The remaining question is whether our axis is nothing *but* that overlap. We answer it by
comparing each paper only with papers whose vocabulary is equally typical. The 245,440 corpus papers
that carry no nomination — never a labelled paper — are cut into a grid of ten bins of contemporaneous
centrality by ten bins of future centrality, so that one cell holds papers alike in how ordinary their
language was at the time and in how close it came to where the field went. Each of the 140 contrast
papers is placed in its cell and scored by its **rank inside that cell** on later-neighbourhood density.
That within-cell rank is the **residual**: the part of a paper's later neighbourhood that the typicality
of its vocabulary does not account for. It assumes nothing about the shape of the relationship, which a
regression would. Table 6 asks whether the residual still separates originator from derivative
nominations.

It does. Removing both centralities leaves AUC 0.692, removing future centrality alone leaves 0.693, and
removing contemporaneous centrality alone leaves 0.711, so the future term does all of the removal's
work and the contemporaneous term adds little. A stricter variant, a least-squares regression of the
axis on the two centralities whose prediction is subtracted outright, gives 0.607, 0.609 and 0.638; it
removes more than the shared component wherever the relationship is curved, so we read those as
floors.

The reading is therefore split. The papers that our nominators call originators are, systematically,
papers whose vocabulary the field went on to adopt, and that fact explains a large share of our headline
number. But it does not explain all of it: after a deliberately strict
removal, the ranking still separates originator from derivative nominations at 0.692, and it separates
them on the part of the axis that centrality cannot predict.

Two further readings guard against reading too much into any of it. The last row of the upper block is
a fourth candidate indicator rather than a step in the test above. *Centrality drift*, a paper's future
centrality minus its contemporaneous centrality, is the most natural way to ask "did this paper move
towards where the field went?", and it is at chance (0.553, interval containing 0.5). How far a paper
drifts towards its field's centre says nothing about whether it was an originator, which is worth
recording because it is a plausible-sounding indicator that does not work. Separately, repeating the
whole block on the 102 contrast papers published in 2021 or earlier, where the $y{+}3$ to $y{+}5$ window
is complete rather than truncated by the corpus boundary, gives the same picture or slightly stronger.
The axis reaches AUC 0.765, both centralities reach 0.70, drift is at chance at 0.483, and the residual
is 0.718 [0.613, 0.811], *p* < 0.001. Back on the full 140, a leave-one-field-out logistic model over the two centralities reaches 0.678 and adding the axis to it reaches 0.700, a gain we cannot distinguish from zero.

Whether removing future centrality is too strict we cannot settle. For a genuine originator, part of the
field's later vocabulary *is an effect of the paper*, and controlling for a consequence removes signal
that belongs to the mechanism; on a competing-explanation reading the strictness is exactly right. What
the two measurements are is not in dispute, and they differ in kind and not only in level, which is why
a residual of this sort means anything at all.

### 6.5 The four cells

Table 7 scores the four cells twice, once against each of the paper's two reference standards, so that no cell is measured only by the construction that defined it. On the **nominated set**, the *ordinary* row is filled out with 200 papers sampled from the 10th to 50th citation percentiles, so that row cannot fail. On the **citation-frame standard** of Section 6.8, which contains no language model, a paper's true cell is fixed by how the researchers citing it describe its role and by its own citation percentile. In both columns the predicted cell comes from the thresholds of Section 4.4.

**Table 7** Per-class precision, recall and $F_1$ against each reference standard. Left: the nominated set together with the sampled negatives. Right: the citation-frame standard, 4,607 papers, none of them nominated. The thresholds were fitted on the nominated set, so both columns are optimistic. The citation-frame standard needs citing sentences to read, so it can only reach the heavily cited row. Support on the left is 97 originator nominations, 45 derivative nominations, four hand-checked anticipations below the impact threshold and 200 papers sampled from the 10th to 50th citation percentiles; on the right it is 2,305 origin-framed against 2,302 instrument-framed papers, so chance precision in the right-hand column is 0.50.

| Class | P / R / $F_1$ on the nominated set | P / R / $F_1$ on the citation-frame standard |
|---|---|---|
| Ordinary | 1.00 / 0.81 / 0.89 | not testable |
| Popular derivative | 0.56 / 0.64 / 0.60 | 0.546 / 0.606 / 0.575 |
| Conceptual earthquake | 0.83 / 0.75 / 0.79 | 0.558 / 0.496 / 0.525 |
| Forgotten pioneer | 0.09 / 1.00 / 0.16 (*n* = 4) | not testable |

That is the level the top row of the typology supports once the machine-generated labels are taken out of the evaluation. It is a real separation, resting on 4,607 papers instead of 140 and on sentences written by researchers years before this study, but a modest one. Section 6.8 reports the attenuation analysis that bounds how much of the modesty is label noise.

The *forgotten pioneer* cell is a different matter. A paper belongs in it precisely when few researchers cite it, so there are few citing sentences to read. The standard that rescues the top row therefore cannot reach it: its pool was restricted at the outset to papers in the top citation decile of their field and year with at least fifty citations, so no paper below that line was ever scored. The left-hand column rests on four hand-verified anticipations that still sit below the impact threshold, and those four were picked for scoring high on the originator axis, so the recall of 1.00 is a definition rather than a measurement and the precision of 0.09 is a property of the sampling design. Section 7.2 argues that no retrospective standard would do better.

Hand-checked anticipations show the characteristic failure. Deep Perm-Set Net, which proposed detection-as-set-prediction two years before DETR made it standard, scores 0.16 on the axis, because the follow-on wave formed around DETR's formulation rather than around its own text. Later-neighbourhood density detects ideas whose *phrasing* propagated, and an idea re-derived in different language is invisible to it.

### 6.6 Comparison with published indicators

Three published indicators were reimplemented on this corpus and run on the same nominated papers, which makes the comparison a like-for-like one on three measurement traditions at once. Table 8 gives the two text-based families on all 140; the disruption index is reported below, where only 125 of them can be scored. Kelly, Papanikolaou,
Seru and Taddy [10] score a document by its textual similarity to what came before and to what came
after, which we follow with TF-IDF vectors on the same anchor design, the same $m=20$ and the same
within-field-year normalisation as our own features. Arts, Melluso and Veugelers [11] define novelty
as the introduction of new terms and impact as their later reuse, which we compute from title and
abstract unigrams and bigrams dated by first appearance in the corpus. For the citation-graph family we
resolve each paper through Semantic Scholar to an OpenAlex [60] work and report
$\mathrm{DI}_{\neg k}=(n_i-n_j)/(n_i+n_j)$, the CD index with the $n_k$ term omitted, since that term needs the citers of every reference of every focal paper and is not affordable at this scale; omitting it rescales the index but leaves it rank-comparable.

**Table 8** Published indicators reimplemented on this corpus and run on the main contrast
(*n* = 140; the Kelly backward and ratio rows are defined for 139 of them). All scores are within-field-year
percentiles, and a positive Δ means our axis is ahead. The citation baseline is repeated from Table 3.

| Indicator | AUC | 95% CI | ΔAUC vs the axis | 95% CI of Δ | one-sided *p* |
|---|---:|---|---:|---|---:|
| **later-neighbourhood density (this paper)** | **0.758** | [0.672, 0.841] | — | — | — |
| Arts et al., reuse per introduced term | 0.717 | [0.623, 0.800] | +0.041 | [−0.067, +0.150] | 0.233 |
| Arts et al., total reuse of introduced terms | 0.688 | [0.593, 0.778] | +0.070 | [−0.040, +0.175] | 0.104 |
| Arts et al., count of new terms introduced | 0.652 | [0.551, 0.747] | +0.106 | [−0.001, +0.216] | 0.025 |
| Kelly et al., forward/backward similarity ratio | 0.648 | [0.551, 0.741] | +0.114 | [+0.001, +0.228] | 0.025 |
| Kelly et al., forward similarity | 0.640 | [0.537, 0.743] | +0.118 | [+0.026, +0.216] | 0.006 |
| Kelly et al., backward similarity | 0.501 | [0.393, 0.608] | +0.261 | [+0.137, +0.382] | 0.000 |
| Own citation count | 0.635 | [0.531, 0.731] | +0.123 | [−0.005, +0.249] | 0.030 |

Three results follow, and only one flatters us. The ranking is ours, and the margin is real against the weaker entries but not against the strongest. Kelly forward similarity reaches 0.640 and the raw count
of new terms 0.652, both paired differences clear of zero, while Arts-style reuse per introduced term
reaches 0.717 and the paired difference of +0.041 has an interval that comfortably contains zero
(*p* = 0.233), so we claim to match the Arts family and would not claim to beat it. Second, Kelly backward
similarity lands at 0.501, chance to three decimals, which replicates the control of Section 6.4 under
a different representation, estimator and implementation. The forward half of a text neighbourhood
carries the signal and the backward half carries none, across two unrelated ways of measuring it. Both text reimplementations are ours and run on abstracts, whereas Kelly et al. worked on patents and Arts et al. on full text with a larger vocabulary, so the comparison supports competitiveness under a common protocol rather than any claim that either measure is worse in its own setting.
Third, the disruption index is a coverage story: **37% of the scored papers have no indexed references
at all** and 47% had their citer lists truncated at a cap of 1,000, and a paper with an empty reference list has
$n_j = 0$ by construction, so its index is $+1$ whatever the paper did — the failure mode Holst et al. [6] identify as partially driving the measured disruption decline, a magnitude the original authors contest [14]. Across all 125 scored
papers the index reaches 0.622, about the level of the citation count, but restricted to the 79 where
it is a real comparison it falls to 0.473 at the one-reference threshold and to 0.445 at the stricter five-reference one, while our axis on those same 79 is unmoved at 0.771, a paired difference of +0.298 [+0.127, +0.458]. But this is not evidence that the CD index fails where it was built to work, since Wu et al. [3]
and Park et al. [12] computed it on journal literature with dense reference lists.

### 6.7 Sensitivity: the encoder, the neighbourhood, and prospective use

Three design choices could each be carrying the result rather than the construct: the encoder, the size of the neighbourhood, and the fact that the neighbourhood runs to the end of the corpus. We vary all three; panels (a) to (c) of Figure 3 collect the results, and panel (d) carries the vocabulary-centrality controls of Section 6.4.

**The encoder.** The axis is a geometric statistic computed in one embedding space, and text- and
citation-based views of a field are known to diverge [41–42]. We recomputed it end to end under five
further configurations, holding every other step fixed. They are the model used throughout, re-embedded from scratch with a fresh anchor draw, which makes that row a reproduction check; a larger commercial
encoder from the same family; a small general-purpose sentence encoder with no scientific pretraining;
and SPECTER and SciNCL, two scientific document encoders trained to place a paper near the papers that
cite it. Table 9 reports all six.

**Table 9** The originator axis recomputed under six encoder configurations on the main contrast
(*n* = 140), everything else held fixed: the same 15,000-paper anchor set per field, the same $m=20$,
and the same within-field-year percentile, computed for the recomputed rows against a fixed reference sample of 400 papers per field and year rather than the full cohort; 74,976 texts embedded per model. ΔAUC is the reported axis minus
the axis under the row, so a positive value means the reported configuration is ahead. The last column
is the Spearman correlation between the two axes over the same papers, which says whether the encoders
rank papers the same way at all.

| Encoder | dim | AUC | 95% CI | ΔAUC | 95% CI of Δ | *p* | *ρ* with reported axis |
|---|---:|---:|---|---:|---|---:|---:|
| OpenAI `text-embedding-3-small` (reported) | 1536 | **0.758** | [0.668, 0.838] | — | — | — | — |
| OpenAI `text-embedding-3-small`, re-embedded | 1536 | 0.746 | [0.658, 0.831] | +0.012 | [−0.009, +0.034] | 0.136 | 0.972 |
| OpenAI `text-embedding-3-large` | 3072 | 0.740 | [0.656, 0.818] | +0.018 | [−0.035, +0.072] | 0.262 | 0.844 |
| all-MiniLM-L6-v2 | 384 | 0.679 | [0.585, 0.770] | +0.079 | [+0.004, +0.153] | 0.019 | 0.685 |
| SciNCL | 768 | 0.635 | [0.540, 0.731] | +0.123 | [+0.014, +0.227] | 0.013 | 0.466 |
| SPECTER | 768 | 0.512 | [0.418, 0.613] | +0.246 | [+0.127, +0.357] | <0.001 | 0.255 |

The encoders split into two groups, and the split is not by size. The notable case is SPECTER, which does not merely score lower but stops measuring the
same thing. That the two at the bottom are the two trained on the very future the axis reads is
suggestive, but our weakest general-purpose model is also our smallest, so capacity and objective are
not separated here. The sufficient point is narrower: within the family of general semantic encoders
the number is robust, and citation-supervised encoders should not be used for this measurement.

**The neighbourhood.** Two numbers define what counts as "nearby": how many anchors a field is
represented by, and how many of the nearest later anchors are averaged, which is the neighbourhood size
$m$ of Section 4.2. We recomputed the axis over the full cross-product of three anchor sizes
(5,000, 15,000, 50,000), five neighbourhood sizes ($m \in \{5, 10, 20, 40, 80\}$) and three random
anchor draws, that is 45 independent recomputations of the whole pipeline. The AUC ranges from 0.656
to 0.778 with a median of 0.744, and the grid's own recomputation of the published setting — 15,000 anchors, seed 0, $m=20$ — lands on 0.744, exactly that median; the 0.758 reported throughout comes from the shipped anchor draw of the reproducibility note and sits above 32 of the 45 cells. Seed-to-seed variation has a median standard deviation of 0.009. A cell's score is predicted better by the ratio of the two, the *fraction of the field's later literature the neighbourhood covers* (Spearman 0.91), than by either on its own (0.72 for $m$, −0.52 for the anchor count), and the measurement appears to flatten once that fraction reaches roughly half a percent. The construction is therefore not perched on a tuned pair of values. Nor is it an artefact of the anchor approximation: an exact search over a whole field reproduces the figure once the neighbourhood covers a comparable share of it, 0.750 against 0.758, a paired difference of −0.009 [−0.060, +0.042], at the 200 nearest later papers.

**Prospective use.** Every result so far is retrospective, because the neighbourhood extends to the end
of the corpus, whereas a practical instrument would have to work at a fixed horizon. Truncating each
paper's neighbourhood to anchors published within $W$ years and comparing against the untruncated axis
on the identical surviving papers, one year is too short: at $W=1$ the axis falls to 0.664
[0.563, 0.762] against 0.744 untruncated on the same 140 papers (*p* = 0.013). From two years on the
loss is indistinguishable from zero — 0.725 at $W=2$, 0.731 at $W=3$, 0.730 at $W=5$ — and the rank
correlation with the untruncated axis climbs from 0.811 to 0.935. A semantic wake takes about two years
to form and does not sharpen much afterwards, so the axis cannot forecast but is not purely historical
either. One accounting caveat belongs here. The raw truncated density is computable at $t+W$, but its within-field-year percentile
needs the whole publication-year cohort to reach $t+W$, so the normalised score arrives at the end of
the publication year plus $W$.

![**Figure 3** The robustness block. Panels (a) to (c) belong to Section 6.7 and panel (d) to Section 6.4. (a) The axis under six encoder configurations, with the Spearman correlation to the axis reported in this paper at the right of each row; general encoders cluster at the top, citation-supervised ones fall away. (b) The 45-cell anchor-by-neighbourhood grid, collapsed onto the one quantity that predicts a cell's score, the share of the field the neighbourhood covers; bars are the spread over three anchor draws. (c) The axis computed from a forward window of $W$ years against the untruncated axis on the same surviving papers; the band is the truncated bootstrap interval and $n$ falls from 140 to 91 as $W$ grows. (d) The vocabulary-centrality controls and what survives them. Dashed lines are chance.](fig/fig7_robustness.png)

### 6.8 A reference standard with no language model in it

The second reference standard is human-authored and contains no language model at any point. It is
built from a signal that has been sitting in the corpus all along.

**Extraction.** For each paper we locate its title inside other papers' reference lists in the 442,208
full texts of the corpus, read backwards from the title to the reference entry to recover the paper's
in-text citation key — numeric (`[72]`) or author-year (`Vaswani et al. (2017)`) — find that key in
the body outside the reference list, and classify the sentence it sits in with a lexicon of the frames
above, applied only within 120 characters of the citation marker so that a cue stays attached to the
reference it belongs to, with citations bundling more than three works, formula fragments and float
captions discarded. Of the 199 nominations, before matching to the corpus, 159 have a title distinctive enough to search for reliably. The search yields 529,323 resolved citing-to-cited links and 626,738 in-text mentions across
210,994 citing papers, and 128 of the 159 receive at least one classifiable mention.

A **framed mention** is one in-text citation whose sentence the classifier assigns to either frame, and a paper's **framing rate** is the share of its citing papers that frame it as an origin at least once, counting *citing papers* rather than mentions so that a paper repeating "we use X" twenty times counts once. The rule set is coarse and we measured how coarse. On a random sample of 64 framed mentions checked by
hand, 32 of 40 origin frames and 23 of 24 instrument frames really attach to the reference being
scored, giving 0.80 and 0.96 precision. The dominant error is a cue belonging to a neighbouring
reference in the same sentence, which is unrelated to which paper is being scored and should attenuate
the measurement rather than tilt it. The coded sample is released.

**Table 10** Citation framing against the nominated labels, on the 99 nominated papers in the main
contrast that have at least ten framed citing papers (65 originator nominations, 34 derivative). The
axis and the citation count are computed on the same 99 papers, so all four rows are comparable. The fourth column is the paired difference against the framing score of the first row, with its one-sided bootstrap *p* beside it; the two framing rows are variants of the same score and are not compared with each other.

| Score | AUC | 95% CI | Δ vs framing | *p* |
|---|---:|---|---:|---:|
| Citation framing, share of citers framing the paper as an origin | **0.838** | [0.748, 0.919] | — | — |
| Citation framing, share of *mentions* framing it as an origin | 0.823 | [0.730, 0.907] | — | — |
| later-neighbourhood density (this paper) | 0.794 | [0.697, 0.883] | +0.044 [−0.078, +0.168] | 0.249 |
| Own citation count | 0.650 | [0.531, 0.763] | +0.188 [+0.045, +0.331] | 0.006 |

They agree substantially. Papers the language models nominated as originators are framed as origins by
39% of their citing papers, and papers nominated as derivatives by 21%. The separation is 0.838, and it
is stable to how the score is defined (0.823 on mentions rather than citers) and to the minimum
evidence required (0.836 at twenty framed citers). However, this does not make the nominations correct, and it
does not remove the tilt towards well-known work described in Section 5.1, because a paper famous for opening a direction will
be framed as one. Nevertheless, it does establish that the nominations are recoverable, at this level, from the prose of tens of thousands of independent human authors rather than being an artefact of one machine's opinion. Two further readings matter. Our axis reaches 0.794 on the same papers, and the paired difference against the framing score is +0.044 with an interval spanning zero, so a geometric statistic computed from abstracts and dates is not distinguishable here from reading what thousands of citing authors wrote. And the two are only weakly related, Spearman 0.341, so they are two different measurements that agree on the labels rather than one counted twice.

**Labels from framing alone.** The framing signal also supports a contrast that uses no nominations
at all. The same extraction was run over every corpus paper published between 2016 and 2021 that is in the top
citation decile of its field-year and has at least 50 citations — 14,149 papers, of which 13,208
receive a score once the nominated papers are removed — giving 2,989,195 citing links. Among papers
with enough evidence to estimate a framing rate, we take the top and bottom terciles as the two
classes. The result is a contrast of several thousand papers whose labels contain no language model,
no author of this paper, and no citation count.

**Table 11** The originator axis and the citation count against a reference standard built only from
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

The level is modest and the comparison is not, and the bottom rows of Table 11 are the informative
ones. At the working threshold the axis reaches 0.576 [0.560,
0.592] and the citation count on the identical papers reaches 0.459, which is *below* chance, since
among equally well-cited papers the ones human authors treat as origins are cited slightly less, not
more. The paired difference is +0.117 [+0.095, +0.140]. This is the comparison the paper exists to
make, and here it is made on labels that no model produced.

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

## 7. Discussion

### 7.1 What the two axes buy, and what is new

The contribution is not a better novelty score. It is the separation of two things that citation counts
fuse, *being first* and *being used*, in the region where they are hardest to separate — among the
papers everyone cites. That the citation count reaches 0.635 there while a single geometric percentile
reaches 0.758 is the argument in one comparison, with the caveat that at *n* = 140 the paired interval
for that difference just touches zero. The measure is a graph-free analogue of the disruption family, asking whether the field's subsequent work clustered around this paper or around its predecessors, and
answers with semantic proximity and dates instead of citation links, which is what makes it available
in the three settings named in Section 1.

One thing the two axes do *not* buy is the interpretation the word *originator* suggests, and Section
6.4 is where we give that up. The arithmetic supports only *this paper sits at the centre of a tight
family of later work*, with the question of why left open. That is still the separation we claimed,
because the axis measures neither of the two things directly and yet tells them apart, but it is a
weaker and more defensible statement than the one we began with.

The reporting convention should be: single-feature baselines first, model-based results second,
attribution methods only in the company of leave-one-out ablations and coverage figures, and every
model comparison reported as a paired difference with an interval. An earlier analysis of this dataset
by the present authors reported the fitted model as the headline result, and the correction is one of
the findings of this paper.

### 7.2 The forgotten pioneer cannot be validated by hindsight

The fourth cell motivates the whole exercise, since a means of finding work that was right too early is
the practical goal, and it is the one cell we cannot evaluate. The reason is structural, not
statistical. To validate the cell one needs papers that are *genuinely* originators and *genuinely*
unrecognised, but any judge asked to certify such a paper is a judge with hindsight, and both of our
judges use reception as evidence. The nominating models, asked for under-recognised work, returned 27
papers whose median standing on the *impact* axis — which is nothing but their own citation count,
ranked within field and year — is 0.986, so half of them are in the top 1.4% of cited papers. **None**
falls in the forgotten-pioneer cell and 52% fall below the originator threshold. Asked to name the overlooked, a hindsight judge names
the moderately famous. The citing sentences that make up the second standard cannot help either, since
a paper nobody cites generates none. A judge who could reliably certify an unrecognised originator
would, in that act, be recognising it.

Therefore the cell should claim something different. We propose that it be reported as a **candidate
generator**, evaluated by precision at *k* with human adjudication of a fixed shortlist, and confirmed
by an external criterion that does not depend on a judge's opinion. The natural criterion is
**reinvention**: the candidate's central idea reappears in a later, well-cited paper that does not cite
it. The cell is otherwise empty of content, so Table 12 gives what the axis puts there, hand-checked.

**Table 12** Papers whose central idea reappeared later and more visibly in work that does not build on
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
failure mode of Section 6.5: an idea re-derived in different vocabulary, which the axis misses entirely. The hand-checked shortlist holds thirteen such papers and the table shows seven; four of the thirteen fall below $\theta_O$, so the axis puts nine of thirteen on the right side of the cut and misses four in the same way.

That is all this cell holds: a short list of plausible candidates, none of them confirmed by anything
except our own reading of the two papers side by side. The reinvention criterion, by contrast, is checkable from text and from the citation graph, it requires nobody to declare a paper
important, and it is exactly the pattern of the anticipation cases in Section 6.5. A second, independent limit applies to this cell and cannot be removed by better labels. Within a 2016–2026
window a forgotten pioneer is not distinguishable from a sleeping beauty that has not yet woken [33–34], so a truthful name for the cell is *not yet recognised*, and the only
real test is re-measurement at a longer horizon against a beauty-coefficient baseline.

### 7.3 A normalisation trap, in both directions

One methodological result generalises beyond this paper. A temporally asymmetric feature that is not
normalised within publication year manufactures findings in both directions, because older papers
necessarily have more corpus published after them. On the nominated labels wake lag and first-mover share looked strongly *anti*-predictive raw (0.360 and 0.448) and became good predictors once ranked within
field-year (0.681 and 0.651), while the backward-density control moved the other way, from 0.697 to
0.550, that is from apparent signal to none. Consequently the direction of the artefact depends on the age composition of the
comparison, so neither sign is safe to report unnormalised. Any indicator built on a forward or
backward window should be ranked within publication year and field before it is interpreted.

### 7.4 Practical use

Our instrument is cheap, and the anchor set of Section 4.1 is why. Scoring a paper does not mean comparing it with the other 442,506; it means comparing it with a fixed random sample of 15,000 papers from its field, the same sample for every paper, which is what keeps the cost linear and the scores comparable. Embedding the whole corpus cost approximately two US dollars of API time, the neighbourhood features are one pass against that sample, and a query against the resulting index runs in about 100 milliseconds. There is no training step and no citation graph. This makes the axis usable as a *contextual retrieval* device instead of an evaluation instrument. Given a topic, one can rank its papers by originator score to surface the works a wave formed around, and filter by impact percentile to look specifically in the low-recognition corner. A public browser over the full corpus is provided for this purpose.

However, we would not recommend the axis as an evaluation instrument for individual papers or people. Against the standard that contains no model, the two cells that carry a positive claim about a famous paper reach precision 0.56 for conceptual earthquake and 0.55 for popular derivative, which is useful for ranking a corpus and far too weak for a verdict on one paper. The *ordinary* cell is the cleanest of the four, but it is defined by falling below both thresholds and asserts nothing about a paper beyond its being unremarkable on two axes. The blind spot, namely ideas re-derived in different language as in the DETR case, is systematic rather than random and is a serious restriction on use, and the impact axis is uninterpretable for papers younger than about three years (Table 1).

## 8. Limitations and threats to validity

**Where the labels come from is the dominant limitation for the machine-generated standard.** The nominated set was assembled by language models. Manual curation made it clean but not neutral, since checking identifiers and removing misattributions removes clerical error rather than bias, and the set still leans towards work that was noticed. Agreement among four models drawn from similar pretraining data is correlated error and not independent confirmation [54]. We report no *κ* or *α* against a fame-blind human reference because no such reference exists for this task. Every result in Section 6 except those of Section 6.8 should be read as discrimination with respect to weak, hindsight-loaded labels. The comparisons *between* methods, run on identical labels, are more trustworthy than the absolute levels. Section 6.8 escapes the dependence but not the weakness, since its frame classifier is a lexicon with 0.80 precision on origin frames and the separation it supports is only 0.576.

**The axis is under-identified.** Section 6.4 is the strongest objection we can raise against our own reading, and it is only partly answered. A single global cosine to the field's future centroid matches our axis to within bootstrap noise, corpus-wide the two correlate at $\rho = 0.589$, and a linear fit of the axis on both centralities accounts for 35% of its variance. Discrimination survives removing them — AUC 0.692 [0.599, 0.780] when each paper is ranked only against papers of equally typical vocabulary and 0.607 [0.494, 0.711] under the stricter regression, an interval that reaches chance — but no measurement here separates *the field moved towards this paper because of it* from *this paper was written in the idiom the field adopted*. We name the quantity for what it computes and leave the causal reading open.

**Generalisation is unresolved.** The gap between 0.758 on the 140 nominated papers and 0.576 on the 4,607 papers of the citation-frame standard is real. Part of it is label noise, which Section 6.8 bounds but does not remove, and part may be that the nominated papers are the easy cases. We cannot separate the two. Relatedly, $\theta_O$ maximises Youden's *J* on the nominated set, so every precision, recall and *F*₁ figure in the paper is optimistic, though AUC and ΔAUC are threshold-free and unaffected. The `cs.AI` breakdown rests on twelve papers and should not be interpreted.

**Domain and representation.** All results come from four computer-science arXiv categories, embedded from title and abstract. Section 6.7 ablates the encoder. The figure is stable within the family of general-purpose encoders and falls to chance under SPECTER, which correlates with the reported axis at only ρ = 0.255. The reported level is therefore conditional on using a general semantic encoder, and we do not claim representation-independence. The mechanism also assumes follow-on work is lexically recognisable as such, and the Deep Perm-Set Net case in Section 6.5 shows what happens when it is not.

**Estimator, sampling and impact axis.** Neighbourhood features are computed against a random 15,000-paper anchor set per field. The conditional pool shrinks for recent papers, so the top-20 estimator has higher variance there, and within-year normalisation corrects the level but not the variance. Citation counts are one Semantic Scholar snapshot with known gaps. The 90th within-year percentile corresponds to 318 citations in 2016 and 7 in 2025 (Table 1), so typology assignments for papers younger than roughly three years are not meaningful and are excluded from all reported results.

## 9. Conclusion

A paper's role in the movement of its field leaves a geometric trace. The region of idea-space around
it is empty before and crowded after. Measured as the mean similarity to the twenty nearest papers
published afterwards within a fixed random anchor sample of its field, and expressed as a percentile
within the paper's own year and field, that trace separates originator from derivative nominations at
AUC 0.758 among the papers everyone cites. That is above the citation count (0.635, one-sided
*p* = 0.03), above trained models over four and nine features, above a reimplemented Kelly-style forward
similarity (0.640), level with a reimplemented Arts-style term-reuse measure (0.717), and above a
disruption index computed from OpenAlex, which reaches 0.622 overall but 0.473 once the papers with no
indexed references are removed. The feature is selected first in every fold, replicates under a fresh
anchor draw and a second general-purpose encoder, and is stable across a 45-cell grid of its two free
parameters. Its backward counterpart is at chance under two independent implementations, so the
discriminating quantity is the temporal asymmetry of the neighbourhood and not its density. No citation
information enters at any point.

Two limits are severe. The first is interpretive. A single cosine to the field's *future* centroid, a
measure with no notion of priority in it at all, reaches 0.723 against our 0.758 on the same papers, and
we cannot distinguish the two. Removing it leaves 0.692, so the axis is not merely field-typicality, but
it is not origination either, and we name it for what it computes. The second is evaluative. Two of the four contribution types survive evaluation outside the nominated set. Both lie above the impact threshold, which is likely the reason: they are the only cells with enough citing sentences to read. the forgotten-pioneer cell cannot be validated by any
retrospective judge, because retrospective judges use reception as evidence — a claim we support by
showing that models asked for under-recognised work return papers in the top 1.4% of citations.

Where the labels come from is the other standing objection to this work, and the second reference standard
answers it with evidence rather than with a promise. It is assembled from how human authors frame these
papers in the sentences where they cite them, recovered from three million citing links in full texts
written before this study began, and it contains no language model anywhere. Human framing recovers the
machine nominations at 0.838, and on the citation-frame standard the axis reaches 0.576 where the
citation count reaches 0.459, below chance. However, the level is weak and the comparison is not, and the fact
that the comparison sharpens as the framing rate is estimated more precisely says the weakness is in the
label rather than in the association.

Until a frame classifier is trained rather than written by hand, a citation graph with full reference
coverage is available, and an experiment separates the two readings of the axis, the claim stays narrow
and, we think, worth making. Within the crowd of papers everyone cites, the ones a wave formed around
are visible from text and dates alone, without asking who was cited, and human citing authors and this
geometry agree about which ones they are.

## Data and code availability

The code, the derived feature tables for all
442,507 papers, both reference standards, the hand-coded audit sample behind the precision figures
of Section 6.8 and one result file per analysis are at
https://github.com/KindYAK/contribution-typology, where `verify_numbers.py` re-reads every headline
figure out of the result files and checks that it is still the number this paper prints.

One reproducibility note belongs here. The feature files released with this paper were produced by a
version of the feature script that created its random generator once per batch of fields rather than
once per field, so a field processed second in a batch drew its 15,000 anchors from an advanced
generator state. The released script seeds per field. Re-deriving the axis from the raw embeddings with
the per-field seed reproduces the released values exactly in `cs.CL` and `cs.LG` and at Pearson
*r* = 0.970 and 0.982 in `cs.CV` and `cs.AI`. The discrepancy is one anchor resample and is bounded by
the seed-to-seed variation reported in Section 6.7, whose median across the grid is 0.009 AUC.

## Declarations

**Author contributions.** Conceptualization, K.Y., R.M. and A.K.; methodology, K.Y.; software, K.Y.; validation,
K.Y. and A.K.; formal analysis, K.Y.; data curation, K.Y.; writing — original draft preparation, K.Y.;
writing — review and editing, K.Y., R.M. and A.K.; visualization, K.Y.; supervision, R.M.; project administration,
K.Y. All authors discussed the results and have read and agreed to the published version of the
manuscript.

**Funding.** This research was funded by the Science Committee of the Ministry of Science and Higher Education of the Republic of Kazakhstan (grant no. AP23486904).

**Institutional review board statement.** Not applicable. This study analyses published scientific
documents and citation metadata and involves no human participants or animals.

**Informed consent statement.** Not applicable.

**Data availability statement.** All source metadata is public, namely arXiv listings and abstracts, Semantic
Scholar citation records and OpenAlex reference records. Derived feature tables for all 442,507 papers, both reference standards, the hand-coded audit sample behind the precision figures of Section 6.8, one result file per analysis and `verify_numbers.py` are at https://github.com/KindYAK/contribution-typology. The embedding vectors are derived from a commercial
API and are released as the aggregate statistics used in the paper rather than as raw vectors.

**Conflicts of interest.** The authors declare no conflict of interest.

**Use of artificial intelligence.** This declaration is load-bearing here, because language models are
part of the object of study and not only a writing aid, so we separate the two roles. *As a measurement
component*, one of the two reference standards evaluated in this paper was produced by large language
models run as agents over the arXiv record, as described in Section 5.1. The authors then curated that
set manually, checking every identifier, removing
misattributions and dropping items that did not belong in the category claimed, and Sections 5.1, 7.2
and 8 state what curation does and does not remove rather than assert that it removed the bias. The
second standard contains no language model at all. Document embeddings were computed with commercial embedding models,
named in Section 3 and ablated in Section 6.7. *As a writing aid*, the authors used a large language
model for code review, for drafting and revising prose, and for checking the internal consistency of
numbers between text, tables and the underlying result files. Every analysis was specified, executed
and verified by the authors against the released scripts, and every number reported in the paper was
read back from a result file rather than taken from generated text. The authors take full
responsibility for the content of the manuscript, including all claims, numbers and citations.

## References

1. Bu, Y., Waltman, L., Huang, Y. (2021). A multidimensional framework for characterizing the citation impact of scientific publications. Quantitative Science Studies, 2(1), 155-183. https://doi.org/10.1162/qss_a_00109

2. Funk, R. J., Owen-Smith, J. (2017). A Dynamic Network Measure of Technological Change. Management Science, 63(3), 791-817. https://doi.org/10.1287/mnsc.2015.2366

3. Wu, L., Wang, D., Evans, J. A. (2019). Large teams develop and small teams disrupt science and technology. Nature, 566(7744), 378-382. https://doi.org/10.1038/s41586-019-0941-9

4. Bornmann, L., Tekles, A. (2019). Disruption index depends on length of citation window. El Profesional de la Informacion, 28(2). https://doi.org/10.3145/epi.2019.mar.07

5. Petersen, A. M., Arroyave, F., Pammolli, F. (2024). The disruption index is biased by citation inflation. Quantitative Science Studies, 5(4), 936-953. https://doi.org/10.1162/qss_a_00333

6. Holst, V., Algaba, A., Tori, F., Wenmackers, S., Ginis, V. (2026). Dataset artefacts can partially drive the measured decline in disruption. Nature, 656(8127), E7-E13 (Matters Arising). https://doi.org/10.1038/s41586-026-10787-y

7. Penner, O., Pan, R. K., Petersen, A. M., Kaski, K., Fortunato, S. (2013). On the predictability of future impact in science. Scientific Reports, 3, 3052. https://doi.org/10.1038/srep03052

8. Clauset, A., Larremore, D. B., Sinatra, R. (2017). Data-driven predictions in the science of science. Science, 355(6324), 477-480. https://doi.org/10.1126/science.aal4217

9. Park, G., Yi, S. (2026). Prediction of high-impact research: a historical review and research opportunities. Scientometrics, 131(6), 4001-4047. https://doi.org/10.1007/s11192-026-05660-8

10. Kelly, B., Papanikolaou, D., Seru, A., Taddy, M. (2021). Measuring technological innovation over the long run. American Economic Review: Insights, 3(3), 303-320. https://doi.org/10.1257/aeri.20190499

11. Arts, S., Melluso, N., Veugelers, R. (2025). Beyond citations: Measuring novel scientific ideas and their impact in publication text. The Review of Economics and Statistics (advance publication, 1-33). https://doi.org/10.1162/rest_a_01561

12. Park, M., Leahey, E., Funk, R. J. (2023). Papers and patents are becoming less disruptive over time. Nature, 613(7942), 138-144. https://doi.org/10.1038/s41586-022-05543-x

13. Macher, J. T., Rutzer, C., Weder, R. (2024). Is there a secular decline in disruptive patents? Correcting for measurement bias. Research Policy, 53(5), 104992. https://doi.org/10.1016/j.respol.2024.104992

14. Park, M., Leahey, E., Funk, R. J. (2026). Reply to: Dataset artefacts can partially drive the measured decline in disruption. Nature, 656(8127), E14-E21. https://doi.org/10.1038/s41586-026-10788-x

15. Leibel, C., Bornmann, L. (2024). What do we know about the disruption index in scientometrics? An overview of the literature. Scientometrics, 129(1), 601-639. https://doi.org/10.1007/s11192-023-04873-5

16. Ruan, X., Lyu, D., Gong, K., Cheng, Y., Li, J. (2021). Rethinking the disruption index as a measure of scientific and technological advances. Technological Forecasting and Social Change, 172, 121071. https://doi.org/10.1016/j.techfore.2021.121071

17. Bornmann, L., Devarakonda, S., Tekles, A., Chacko, G. (2020). Are disruption index indicators convergently valid? The comparison of several indicator variants with assessments by peers. Quantitative Science Studies, 1(3), 1242-1259. https://doi.org/10.1162/qss_a_00068

18. Bornmann, L., Tekles, A. (2021). Convergent validity of several indicators measuring disruptiveness with milestone assignments to physics papers by experts. Journal of Informetrics, 15(3), 101159. https://doi.org/10.1016/j.joi.2021.101159

19. Leibel, C., Tekles, A., Aksnes, D. W., Bornmann, L. (2026). Is groundbreaking research disruptive? The covariation of disruption indices with researchers' self-assessments. Quantitative Science Studies, 7, 521-542. https://doi.org/10.1162/qss.a.462

20. Uzzi, B., Mukherjee, S., Stringer, M., Jones, B. (2013). Atypical combinations and scientific impact. Science, 342(6157), 468-472. https://doi.org/10.1126/science.1240474

21. Wang, J., Veugelers, R., Stephan, P. (2017). Bias against novelty in science: A cautionary tale for users of bibliometric indicators. Research Policy, 46(8), 1416-1436. https://doi.org/10.1016/j.respol.2017.06.006

22. Lee, Y.-N., Walsh, J. P., Wang, J. (2015). Creativity in scientific teams: Unpacking novelty and impact. Research Policy, 44(3), 684-697. https://doi.org/10.1016/j.respol.2014.10.007

23. Foster, J. G., Rzhetsky, A., Evans, J. A. (2015). Tradition and innovation in scientists' research strategies. American Sociological Review, 80(5), 875-908. https://doi.org/10.1177/0003122415601618

24. Boudreau, K. J., Guinan, E. C., Lakhani, K. R., Riedl, C. (2016). Looking across and looking beyond the knowledge frontier: Intellectual distance, novelty, and resource allocation in science. Management Science, 62(10), 2765-2783. https://doi.org/10.1287/mnsc.2015.2285

25. Hofstra, B., Kulkarni, V. V., Munoz-Najar Galvez, S., He, B., Jurafsky, D., McFarland, D. A. (2020). The diversity-innovation paradox in science. Proceedings of the National Academy of Sciences, 117(17), 9284-9291. https://doi.org/10.1073/pnas.1915378117

26. Shibayama, S., Yin, D., Matsumoto, K. (2021). Measuring novelty in science with word embedding. PLOS ONE, 16(7), e0254034. https://doi.org/10.1371/journal.pone.0254034

27. Shibayama, S., Wang, J. (2020). Measuring originality in science. Scientometrics, 122, 409-427. https://doi.org/10.1007/s11192-019-03263-0

28. Bornmann, L., Tekles, A., Zhang, H. H., Ye, F. Y. (2019). Do we measure novelty when we analyze unusual combinations of cited references? A validation study of bibliometric novelty indicators based on F1000Prime data. Journal of Informetrics, 13(4), 100979 (corrigendum: Journal of Informetrics, 18(3), 101544, 2024). https://doi.org/10.1016/j.joi.2019.100979

29. Arts, S., Hou, J., Gomez, J. C. (2021). Natural language processing to identify the creation and impact of new technologies in patent text: Code, data, and new measures. Research Policy, 50(2), 104144. https://doi.org/10.1016/j.respol.2020.104144

30. Zhao, Y., Zhang, C. (2025). A review on the novelty measurements of academic papers. Scientometrics, 130(2), 727-753. https://doi.org/10.1007/s11192-025-05234-0

31. Wang, D., Song, C., Barabási, A.-L. (2013). Quantifying long-term scientific impact. Science, 342(6154), 127-132. https://doi.org/10.1126/science.1237825

32. Wang, J., Mei, Y., Hicks, D. (2014). Comment on "Quantifying long-term scientific impact". Science, 345(6193), 149. https://doi.org/10.1126/science.1248770

33. van Raan, A. F. J. (2004). Sleeping Beauties in science. Scientometrics, 59(3), 467-472. https://doi.org/10.1023/B:SCIE.0000018543.82441.f1

34. Ke, Q., Ferrara, E., Radicchi, F., Flammini, A. (2015). Defining and identifying Sleeping Beauties in science. Proceedings of the National Academy of Sciences, 112(24), 7426-7431. https://doi.org/10.1073/pnas.1424329112

35. Small, H. (1973). Co-citation in the scientific literature: A new measure of the relationship between two documents. Journal of the American Society for Information Science, 24(4), 265-269. https://doi.org/10.1002/asi.4630240406

36. van Eck, N. J., Waltman, L. (2010). Software survey: VOSviewer, a computer program for bibliometric mapping. Scientometrics, 84(2), 523-538. https://doi.org/10.1007/s11192-009-0146-3

37. Boyack, K. W., Klavans, R. (2010). Co-citation analysis, bibliographic coupling, and direct citation: Which citation approach represents the research front most accurately?. Journal of the American Society for Information Science and Technology, 61(12), 2389-2404. https://doi.org/10.1002/asi.21419

38. Cohan, A., Feldman, S., Beltagy, I., Downey, D., Weld, D. S. (2020). SPECTER: Document-level Representation Learning using Citation-informed Transformers. Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020), 2270-2282. https://doi.org/10.18653/v1/2020.acl-main.207

39. Ostendorff, M., Rethmeier, N., Augenstein, I., Gipp, B., Rehm, G. (2022). Neighborhood Contrastive Learning for Scientific Document Representations with Citation Embeddings. Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing (EMNLP 2022), 11670-11688. https://doi.org/10.18653/v1/2022.emnlp-main.802

40. Tshitoyan, V., Dagdelen, J., Weston, L., Dunn, A., Rong, Z., Kononova, O., Persson, K. A., Ceder, G., Jain, A. (2019). Unsupervised word embeddings capture latent knowledge from materials science literature. Nature, 571(7763), 95-98. https://doi.org/10.1038/s41586-019-1335-8

41. Xie, Q., Waltman, L. (2025). A comparison of citation-based clustering and topic modeling for science mapping. Scientometrics, 130(5), 2497-2522. https://doi.org/10.1007/s11192-025-05324-z

42. Constantino, I., Kojaku, S., Fortunato, S., Ahn, Y.-Y. (2025). Representing the disciplinary structure of physics: A comparative evaluation of graph and text embedding methods. Quantitative Science Studies, 6, 263-280. https://doi.org/10.1162/qss_a_00349

43. Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., Stoica, I. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. Advances in Neural Information Processing Systems 36 (NeurIPS 2023), Datasets and Benchmarks Track. https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html

44. Wang, P., Li, L., Chen, L., Cai, Z., Zhu, D., Lin, B., Cao, Y., Kong, L., Liu, Q., Liu, T., Sui, Z. (2024). Large Language Models are not Fair Evaluators. Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), ACL 2024. https://aclanthology.org/2024.acl-long.511/

45. Bavaresco, A., Bernardi, R., Bertolazzi, L., Elliott, D., Fernández, R., Gatt, A., Ghaleb, E., Giulianelli, M., Hanna, M., Koller, A., Martins, A., Mondorf, P., Neplenbroek, V., Pezzelle, S., Plank, B., Schlangen, D., Suglia, A., Surikuchi, A. K., Takmaz, E., Testoni, A. (2025). LLMs instead of Human Judges? A Large Scale Empirical Study across 20 NLP Evaluation Tasks. Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers), ACL 2025, pp. 238-255. https://doi.org/10.18653/v1/2025.acl-short.20

46. Thelwall, M. (2024). Can ChatGPT evaluate research quality?. Journal of Data and Information Science, 9(2), 1-21. https://doi.org/10.2478/jdis-2024-0013

47. Liang, W., Zhang, Y., Cao, H., Wang, B., Ding, D. Y., Yang, X., Vodrahalli, K., He, S., Smith, D. S., Yin, Y., McFarland, D. A., Zou, J. (2024). Can Large Language Models Provide Useful Feedback on Research Papers? A Large-Scale Empirical Analysis. NEJM AI, 1(8). https://doi.org/10.1056/AIoa2400196

48. Gilardi, F., Alizadeh, M., Kubli, M. (2023). ChatGPT outperforms crowd workers for text-annotation tasks. Proceedings of the National Academy of Sciences of the United States of America, 120(30), e2305016120. https://doi.org/10.1073/pnas.2305016120

49. Ziems, C., Held, W., Shaikh, O., Chen, J., Zhang, Z., Yang, D. (2024). Can Large Language Models Transform Computational Social Science?. Computational Linguistics, 50(1), 237-291. https://aclanthology.org/2024.cl-1.8/

50. Carlini, N., Ippolito, D., Jagielski, M., Lee, K., Tramèr, F., Zhang, C. (2023). Quantifying Memorization Across Neural Language Models. International Conference on Learning Representations (ICLR 2023). https://openreview.net/forum?id=TatRHT_1cK

51. Kandpal, N., Deng, H., Roberts, A., Wallace, E., Raffel, C. (2023). Large Language Models Struggle to Learn Long-Tail Knowledge. Proceedings of the 40th International Conference on Machine Learning (ICML 2023), PMLR 202, pp. 15696-15707. https://proceedings.mlr.press/v202/kandpal23a.html

52. Mallen, A., Asai, A., Zhong, V., Das, R., Khashabi, D., Hajishirzi, H. (2023). When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories. Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), ACL 2023, pp. 9802-9822. https://doi.org/10.18653/v1/2023.acl-long.546

53. Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., Ré, C. (2017). Snorkel: Rapid Training Data Creation with Weak Supervision. Proceedings of the VLDB Endowment, 11(3), 269-282. https://arxiv.org/abs/1711.10160

54. Reidsma, D., Carletta, J. (2008). Reliability Measurement without Limits. Computational Linguistics, 34(3), 319-326. https://aclanthology.org/J08-3001/

55. Teufel, S., Siddharthan, A., Tidhar, D. (2006). Automatic classification of citation function. Proceedings of the 2006 Conference on Empirical Methods in Natural Language Processing, EMNLP 2006, pp. 103-110. https://aclanthology.org/W06-1613/

56. Valenzuela, M., Ha, P., Etzioni, O. (2015). Identifying Meaningful Citations. Proceedings of the AAAI-15 Workshop on Scholarly Big Data, pp. 21-26. https://aaai.org/papers/ws1501-15-10185/

57. Cohan, A., Ammar, W., van Zuylen, M., Cady, F. (2019). Structural Scaffolds for Citation Intent Classification in Scientific Publications. Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, NAACL-HLT 2019, pp. 3586-3596. https://doi.org/10.18653/v1/N19-1361

58. Jurgens, D., Kumar, S., Hoover, R., McFarland, D., Jurafsky, D. (2018). Measuring the Evolution of a Scientific Field through Citation Frames. Transactions of the Association for Computational Linguistics, 6, 391-406. https://doi.org/10.1162/tacl_a_00028

59. Kinney, R., Anastasiades, C., Authur, R., Beltagy, I., Bragg, J., Buraczynski, A., et al. (2023). The Semantic Scholar Open Data Platform. arXiv:2301.10140. https://doi.org/10.48550/arXiv.2301.10140

60. Priem, J., Piwowar, H., Orr, R. (2022). OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts. arXiv:2205.01833. https://doi.org/10.48550/arXiv.2205.01833
