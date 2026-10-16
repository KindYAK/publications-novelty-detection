#!/usr/bin/env python3
r"""Content edits that make manuscript_scientometrics.md the version for Scientometrics (collection
"Bibliometric Measures of Epistemic Change"): framing in the collection's terms, a shorter
contributions list, the robustness detail moved to Online Resource 1, a shorter conclusion.
Runs on the output of convert.py and also assembles online_resource_1.md.

    python scientometrics/convert.py && python scientometrics/edit.py
"""
import pathlib, re

HERE = pathlib.Path(__file__).resolve().parent
P = HERE / "manuscript_scientometrics.md"
s = P.read_text()


def R(text, old, new, count=1):
    n = text.count(old)
    assert n == count, f"{n} occurrences (expected {count}) of: {old[:80]!r}"
    return text.replace(old, new)


def span(text, start, end):
    """(i, j) of the region beginning at `start` and ending just before `end`."""
    i = text.index(start)
    j = text.index(end, i + len(start))
    return i, j


moved = {}                                                     # paragraphs that go to Online Resource 1

# ----------------------------------------------------------------------- abstract: no undefined abbreviations
s = R(s, "We show that these roles leave a temporal semantic signature", "These roles leave a temporal semantic signature")
s = R(s, "Against a weakly supervised reference set of LLM-agent nominations followed by manual curation, and within the top citation decile, this single untrained statistic separates originators from influential derivative works with AUC 0.758, compared with 0.635 for citation count,",
      "Against a weakly supervised reference set of nominations by large language model agents, curated by hand, and within the top citation decile, this single untrained statistic separates originators from influential derivative works with an area under the ROC curve (AUC) of 0.758, against 0.635 for citation count,")

s = R(s, "It matches the strongest reimplemented text-based indicator and remains informative where citation-based disruption measures are limited by incomplete reference coverage.",
      "It matches the strongest reimplemented text indicator and remains informative where disruption measures are limited by incomplete reference coverage.")
s = R(s, "using how researchers themselves frame cited work as an origin or an instrument.", "using how citing researchers frame a work as an origin or an instrument.")
s = R(s, "after roughly two years of subsequent literature.", "after roughly two years of later literature.")
s = R(s, "The signal is temporal: the backward-looking counterpart is near chance", "The signal is temporal. The backward-looking counterpart is near chance")
s = R(s, "a cohort-normalised measure of a paper's semantic wake: its similarity to the nearest later papers, ranked within year and field.", "a cohort-normalised measure of a paper's semantic wake, its similarity to the nearest later papers ranked within year and field.")
s = R(s, "recoverable from text and publication time alone, without a citation graph.", "recoverable from text and dates alone, without a citation graph.")
s = R(s, "Against a weakly supervised reference set of nominations by large language model agents, curated by hand, and within the top citation decile,", "Against a hand-curated reference set of nominations by large language model agents, within the top citation decile,")
s = R(s, "and remains informative where disruption measures are limited by incomplete reference coverage.", "and stays informative where disruption measures suffer from incomplete reference coverage.")
s = R(s, "The two standards agree (AUC 0.838); on 4,607 papers labelled from citation framing alone the measure separates the roles (AUC 0.576) whereas citation count falls below chance (0.459).", "The two standards agree (AUC 0.838). On 4,607 papers labelled from citation framing alone the measure separates the roles (AUC 0.576) and citation count falls below chance (0.459).")

# ----------------------------------------------------------------------- connective words that read as filler
for old, new in [("Notably, features built on neighbours' citedness are weak,", "Features built on neighbours' citedness are weak,"),
                 ("Furthermore, the target is lossy in any case,", "The target is lossy in any case,"),
                 ("In addition, a second independent limit applies to this cell", "A second, independent limit applies to this cell"),
                 ("is a significant restriction on use,", "is a serious restriction on use,")]:
    assert s.count(old) <= 1, old          # the base manuscript may already carry the fix
    s = s.replace(old, new)

# ----------------------------------------------------------------------- 1. introduction: the collection's terms
INTRO_ADD = """Read in the terms of the bibliometrics of epistemic change, the question is what a paper did to the research that came after it, and two properties of the measurement are worth stating at the outset. It is not computed from the paper's own record. A paper's score is a statement about a set of later papers, the ones that came to sit closest to it, so the change it registers is a process spread over a body of subsequent work rather than an event recorded in one document's metadata. And it is read as a kind of role rather than as an amount. The same statistic, crossed with reception, places a paper as one that a wave formed around, one the wave used, or one it passed by. Neither property makes the measure valid, and most of the paper is about the question that does, namely what a ground truth for such a role could be and how far two very different ones agree.

"""
s = R(s, "We do not forecast, and forecasting citation impact", INTRO_ADD + "We do not forecast, and forecasting citation impact")

CONTRIB = """We make four contributions.

1. *A citation-free indicator of contribution role, and a typology built on it.* We define a family of temporal-neighbourhood features, identify the one that carries the signal, and cross it with a conventional impact axis to obtain four contribution types (Section 3). It needs no citation graph, no training and no labels, costs one embedding pass over a corpus, and is stable from a two-year forward horizon onwards, so it is computable a few years after publication rather than only at the end of the record (Section 4.7).

2. *A methodological result for small-sample contribution research.* One untrained within-year percentile outperforms trained models over four and nine features, with paired ΔAUC intervals that exclude zero, and it is selected first in every leave-one-field-out fold (Section 4.2). Reference sets in this literature run to dozens or low hundreds of papers, and in that regime a fitted model over correlated inputs spends its capacity on noise while attribution methods report it as importance. Section 5.1 gives the reporting convention that avoids it.

3. *A head-to-head benchmark, and a confound that applies to every forward-looking text indicator.* We reimplement the text measures of @r10 and @r11 and a disruption index from OpenAlex, and run all of them against ours on the same nominated papers (Section 4.6). Separately, the backward half of a semantic neighbourhood is at chance although it correlates with the forward half at *r* = 0.78, so what carries the signal is temporal asymmetry and not density. A single cosine to where the field's vocabulary later went reaches 0.723 against our 0.758, a difference we cannot distinguish from zero, and that confound applies to any indicator built on forward textual similarity, ours included. We quantify what survives it (Section 4.4).

4. *A reference standard for contribution role that contains no language model, released with the paper.* The labels are extracted by a rule-based pipeline from 2,989,195 citing links in 442,208 full texts, with hand-audited precision of 0.80 on origin frames and 0.96 on instrument frames. It scores 4,607 papers, is independent of any model's opinion, and can be used to validate other novelty and disruption indicators. On it the axis reaches 0.576 against 0.459 for the citation count, and it agrees with the machine-generated nominations at 0.838 while correlating with our axis at only 0.341 (Section 4.8).

"""
i, j = span(s, "We make four contributions.", "## 2. Related work")
s = s[:i] + CONTRIB + s[j:]

# ----------------------------------------------------------------------- 2.3 emergence literature
s = R(s, "This literature assigns a paper a *position*, or else predicts a *field-level* event.",
      "The emergence literature works one level up, at topics and technologies. @r61 detect emerging topics as clusters of publications that are new and growing fast, and @r62 define an emerging technology by radical novelty, fast growth, coherence, prominent impact and uncertainty. It asks when a topic emerged, not which paper it formed around. This literature assigns a paper a *position*, or else predicts a *field-level* event.")

# ----------------------------------------------------------------------- 4.4 tighten the closing readings
NEW44 = """Two further readings guard against over-reading any of it. *Centrality drift*, a paper's future centrality minus its contemporaneous centrality, is the most natural way to ask whether a paper moved towards where the field went, and it is at chance (0.553, interval containing 0.5): a plausible-sounding indicator that does not work. And repeating the whole block on the 102 contrast papers published in 2021 or earlier, where the $y{+}3$ to $y{+}5$ window is complete rather than truncated by the corpus boundary, gives the same picture or slightly stronger. The axis reaches AUC 0.765, both centralities reach 0.70, drift is at chance at 0.483, and the residual is 0.718 [0.613, 0.811], *p* < 0.001. Back on the full 140, a leave-one-field-out logistic model over the two centralities reaches 0.678 and adding the axis to it reaches 0.700, a gain we cannot distinguish from zero.

"""
i, j = span(s, "Two further readings guard against reading too much into any of it.", "Whether removing future centrality is too strict we cannot settle.")
s = s[:i] + NEW44 + s[j:]

# ----------------------------------------------------------------------- 4.7 encoder + neighbourhood, compact
i, j = span(s, "**The encoder.**", "**Prospective use.**")
old47 = s[i:j]
a, b = span(old47, "The encoders split into two groups", "**The neighbourhood.**")
moved["encoders"] = old47[a:b].strip()
moved["grid"] = old47[b:].strip()
NEW47 = r"""**The encoder.** The axis is a geometric statistic computed in one embedding space, and text- and citation-based views of a field are known to diverge [@r41; @r42]. We recomputed it end to end under five further configurations, holding every other step fixed: the model used throughout re-embedded from scratch with a fresh anchor draw, a larger commercial encoder from the same family, a small general-purpose sentence encoder with no scientific pretraining, and SPECTER and SciNCL, two scientific document encoders trained to place a paper near the papers that cite it. Table S1 (Online Resource 1) reports all six and Fig. 3a plots them. Within the family of general semantic encoders the number is robust, 0.746 under re-embedding, with a Spearman correlation of 0.972 to the reported axis, 0.740 under the larger encoder and 0.679 under the small sentence encoder. The two citation-supervised encoders fall away, SciNCL to 0.635 and SPECTER to 0.512, and SPECTER does not merely score lower but stops measuring the same thing, correlating with the reported axis at only *ρ* = 0.255. That the two at the bottom are the two trained on the very future the axis reads is suggestive, but our weakest general-purpose model is also our smallest, so capacity and objective are not separated here. The sufficient point is narrower. Citation-supervised encoders should not be used for this measurement.

**The neighbourhood.** Two numbers define what counts as nearby: how many anchors a field is represented by, and how many of the nearest later anchors are averaged, the $m$ of Section 3.3. We recomputed the axis over the full cross-product of three anchor sizes (5,000, 15,000, 50,000), five neighbourhood sizes ($m \in \{5, 10, 20, 40, 80\}$) and three random anchor draws, 45 independent recomputations of the whole pipeline. The AUC ranges from 0.656 to 0.778 with a median of 0.744. The grid's own recomputation of the published setting lands on 0.744, exactly that median, and the 0.758 reported throughout comes from the shipped anchor draw and sits above 32 of the 45 cells. A cell's score is predicted by the share of the field's later literature the neighbourhood covers (Spearman 0.91) better than by either parameter alone, and the measurement flattens once that share reaches roughly half a percent (Fig. 3b). Nor is the figure an artefact of the anchor approximation. An exact search over a whole field reproduces it once the neighbourhood covers a comparable share, 0.750 against 0.758 at the 200 nearest later papers, a paired difference of −0.009 [−0.060, +0.042]. The grid, the seed-to-seed variation and the exact-search check are given in full in Online Resource 1.

"""
s = s[:i] + NEW47 + s[j:]

# ----------------------------------------------------------------------- 4.8 thresholds and the four checks
s = re.sub(r"The level is modest and the comparison is not, and the bottom rows of Table S2 \(Online Resource 1\) are the informative\s+ones\. At the working threshold",
           "The level is modest and the comparison is not. At the working threshold of ten framed citers, with five other thresholds in Table S2 (Online Resource 1),", s, count=1)
assert "with five other thresholds in Table S2" in s
i, j = span(s, "Four checks bound the reading.", "## 5. Discussion")
moved["checks"] = s[i:j].strip()
NEW48 = """Four checks bound the reading, and Online Resource 1 gives each in full. It is not an age or field effect, since repeating the tercile split *within* each field-year cell, which removes both by construction, gives 0.569 [0.553, 0.586] against 0.455 for citations. It is not a disguised popularity count. Across quintiles of the framing rate the median axis percentile rises and then flattens while the median citation percentile barely moves, and the framing rate is close to independent of how many citers a paper has. The level is set by label noise. As the minimum evidence rises from five framed citers to eighty, the AUC rises monotonically from 0.566 to 0.628 while the sample falls from 6,462 to 465 (Table S2), which is the signature of a real association attenuated by measurement error in the label, so 0.576 should be read as a floor. And the field ordering does not match the nominated set. The axis reaches 0.625 in `cs.LG`, 0.597 in `cs.CL`, 0.540 in `cs.AI` and 0.529 in `cs.CV`, against a citation baseline between 0.38 and 0.47 everywhere, whereas in Table 4 `cs.CV` was the *strongest* field. The two evaluations disagree and we cannot resolve the disagreement with the data we have. The most likely reading is that the two label sets are not samples of the same population, since the vision nominations are a short list of famous architectures while the framing standard reaches thousands of vision papers of every kind, but that is an interpretation and not a result.

"""
s = s[:i] + NEW48 + s[j:]

# ----------------------------------------------------------------------- 5.2 new subsection
SEC52 = """### 5.2 What the measure says in the vocabulary of epistemic change

Indicators of novelty, originality and disruption describe a single paper from its own metadata and return a magnitude, and three objections to that design bear on this paper. The first is that epistemic change is a process in a body of later work, not an event in one document. Later-neighbourhood density is on the right side of that line by construction, since a paper's value is a property of twenty other papers and their dates, but it inherits the ambiguity of a process too. A tight later neighbourhood is what a founding paper and a fluent early follower have in common, which is why the vocabulary-centrality control of Section 4.4 removes so much. The second is that a magnitude says how much and not what kind. The typology is an attempt to say what kind, and it distinguishes two kinds among famous papers while it cannot certify the third. The third is that the strength of the signal that bibliographic metadata carries about a paper's content is unknown, so an indicator cannot be validated by its own construction. That is why this paper spends more of its length on the reference standards than on the measure. The agreement of 0.838 between what four models nominated and what tens of thousands of citing authors wrote, and the separation of 0.576 on labels that contain no model and no citation count, are the two facts that say the signal exists. The gap between 0.758 and 0.576 is our estimate of how much of it a measure built from titles, abstracts and dates recovers.

"""
s = R(s, "### 5.3 The forgotten pioneer cannot be validated by hindsight", SEC52 + "### 5.3 The forgotten pioneer cannot be validated by hindsight")

# ----------------------------------------------------------------------- 5.3 anticipations table now in Online Resource 1
i, j = span(s, "The first four rows are the cell as the thresholds define it", "That is all this cell holds:")
moved["anticipations"] = s[i:j].strip()
NEW53 = r"""Table S3 (Online Resource 1) lists seven hand-checked cases. Four sit in the cell as the thresholds define it, high on the axis and low on citations, and each is an idea that resurfaced later under someone else's name, namely tracking of unseen categories before open-vocabulary tracking, generative-trigger backdoors in language models before they were named, concept-based interpretability before TCAV, retrieval pre-training before RETRO. Two more, VQ-VAE and ConVIRT, are the same kind of anticipation in papers whose citations eventually arrived, so they sit in the earthquake cell today rather than the forgotten one, which is precisely why citations cannot be used to validate the forgotten cell, since a paper leaves it as soon as the evidence for it accumulates. The last, Deep Perm-Set Net, is the failure mode of Section 4.5, an idea re-derived in different vocabulary, which the axis misses entirely. The full shortlist holds thirteen such papers, and four of the thirteen fall below $\theta_O$, so the axis puts nine of thirteen on the right side of the cut and misses four in the same way.

"""
s = s[:i] + NEW53 + s[j:]

# ----------------------------------------------------------------------- 5.5 no public browser is offered
s = R(s, " A public browser over the full corpus is provided for this purpose.", "")

# ----------------------------------------------------------------------- 7. conclusion, shorter
CONCL = """## 7. Conclusion

A paper's role in the movement of its field leaves a geometric trace. The region of idea-space around it is empty before and crowded after. Measured as the mean similarity to the twenty nearest papers published afterwards within a fixed random anchor sample of its field, and expressed as a percentile within the paper's own year and field, that trace separates originator from derivative nominations at AUC 0.758 among the papers everyone cites. That is above the citation count (0.635), above trained models over four and nine features, level with the strongest reimplemented text indicator and above a disruption index computed from OpenAlex, which loses most of its discrimination once the papers with no indexed references are removed. The backward counterpart of the statistic is at chance under two independent implementations, so the discriminating quantity is the temporal asymmetry of the neighbourhood and not its density, and no citation information enters at any point.

Two limits are severe. The first is interpretive. A single cosine to the field's *future* centroid, a measure with no notion of priority in it at all, reaches 0.723 against our 0.758 on the same papers, and we cannot distinguish the two. Removing it leaves 0.692, so the axis is not merely field-typicality, but it is not origination either, and we name it for what it computes. The second is evaluative. Two of the four contribution types survive evaluation outside the nominated set, both above the impact threshold, and the forgotten-pioneer cell cannot be validated by any retrospective judge, because retrospective judges use reception as evidence, which we support by showing that models asked for under-recognised work return papers in the top 1.4% of citations.

Where the labels come from is the other standing objection, and the second reference standard answers it with evidence rather than with a promise. Assembled from how human authors frame these papers in the sentences where they cite them, recovered from three million citing links in full texts written before this study began, it contains no language model anywhere. It recovers the machine nominations at 0.838, and on it the axis reaches 0.576 where the citation count reaches 0.459, below chance. The level is weak and the comparison is not, and the comparison sharpens as the framing rate is estimated more precisely, which says the weakness is in the label rather than in the association.

Until a frame classifier is trained rather than written by hand, a citation graph with full reference coverage is available, and an experiment separates the two readings of the axis, the claim stays narrow and, we think, worth making. Within the crowd of papers everyone cites, the ones a wave formed around are visible from text and dates alone, without asking who was cited, and human citing authors and this geometry agree about which ones they are.

"""
i, j = span(s, "## 7. Conclusion", "## Statements and Declarations")
s = s[:i] + CONCL + s[j:]


# ----------------------------------------------------------------------- length: five trims, two of them to Online Resource 1
i, j = span(s, "The intended use follows.", "Section 5.5 states where we would and would not use it.")
s = s[:i] + "The intended use is a filter over a large corpus rather than a verdict on a single paper. A research-evaluation office or a literature-mapping tool asks *which of these well-cited papers started something* on a corpus where the citation graph is thin, recent or beside the point, and an indicator that needs neither a graph nor a trained model can be recomputed over a whole field for the price of an embedding pass. " + s[j:]

i, j = span(s, "**One quantity, and what it is called.**", "In its basic form the axis is simply")
s = s[:i] + """**One quantity, and what it is called.** Everything in this paper rests on a single number. *Later-neighbourhood density* is the raw statistic of Section 3.3, the mean cosine similarity from a paper to the twenty semantically nearest papers published after it. Its *percentile* is the same statistic ranked within the paper's own publication year and field; every number reported here is in that form, and the released code calls the column `after_density`. The *originator axis* is that percentile again, named for the role it is used to detect when it serves as one dimension of the typology. Where the distinction between the raw statistic and its percentile does not matter we write *later-neighbourhood density* for both.

""" + s[j:]

s = R(s, "Seventeen of the 44 are *resources*, that is benchmarks, datasets, libraries, metrics and position reports (PyTorch, TensorFlow, XGBoost, OpenAI Gym, GLUE, SQuAD, BERTScore and similar), and 27 are *method variants* (DistilBERT, ALBERT, EfficientNet, MobileNetV2, TD3, SAC and similar).",
      "Seventeen of the 44 are *resources*, that is benchmarks, datasets, libraries and metrics (PyTorch, GLUE, BERTScore and similar), and 27 are *method variants* (DistilBERT, EfficientNet, SAC and similar).")

s = re.sub(r" The forward half of a text neighbourhood\s+carries the signal and the backward half carries none, across two unrelated ways of measuring it\.", "", s, count=1)
assert "across two unrelated ways of measuring it" not in s

i, j = span(s, "Three further checks then make the comparison harder to dismiss.", "Why does a trained model with strictly more information do worse?")
moved["selection"] = s[i:j].strip()
s = s[:i] + "Three further checks, given in full in Online Resource 1, make the comparison harder to dismiss. Choosing the best single feature *inside each training fold* selects later-neighbourhood density in all four folds and yields the identical 0.758, and a max-statistic bootstrap that re-selects the winner inside every replicate gives [0.683, 0.839]. Greedy forward selection permitted to search on the evaluation set only draws level, at 0.762. Removing the nineteen *contested* nominations, papers nominated in both categories by different models and assigned by our construction to the originator class, leaves 0.746 [0.650, 0.831] on the remaining 121 papers.\n\n" + s[j:]

i = s.index("Two further readings guard against over-reading any of it.")
j = s.index("Whether removing future centrality is too strict we cannot settle.")
moved["further"] = s[i:j].strip()
s = s[:i] + "Two further readings, given in full in Online Resource 1, guard against over-reading any of it. *Centrality drift*, a paper's future centrality minus its contemporaneous centrality, is at chance (0.553), a plausible-sounding indicator that does not work. Repeating the whole block on the 102 contrast papers published in 2021 or earlier, where the $y{+}3$ to $y{+}5$ window is complete, gives the same picture or slightly stronger, with a residual of 0.718 [0.613, 0.811].\n\n" + s[j:]


P.write_text(s)

# ----------------------------------------------------------------------- Online Resource 1
blocks = (HERE / "esm_blocks.md").read_text()
tab = {}
for k in ("S1", "S2", "S3"):
    i = blocks.index(f"**Table {k}**")
    j = blocks.find("\n**Table", i + 5)
    tab[k] = blocks[i:(j if j > 0 else len(blocks))].strip()
repro = (HERE / "esm_repro_note.md").read_text().strip()
for a, b in [("OpenAI `text-embedding-3-small` (reported)", "3-small (reported)"),
             ("OpenAI `text-embedding-3-small`, re-embedded", "3-small, re-embedded"),
             ("OpenAI `text-embedding-3-large`", "3-large"),
             ("| all-MiniLM-L6-v2 |", "| MiniLM |")]:
    assert tab["S1"].count(a) == 1, a
    tab["S1"] = tab["S1"].replace(a, b)
ESM = f"""# Online Resource 1

```{{=typst}}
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

{tab['S1']}

{moved['encoders']}

## S2 The anchor-by-neighbourhood grid and the exact-search check

{moved['grid']}

## S3 The citation-frame standard at other evidence thresholds

Section 4.8 reports the contrast at the working threshold of ten framed citers. Table S2 gives the same contrast at five other thresholds, and the four checks that bound its reading follow.

{tab['S2']}

{moved['checks']}

## S4 Hand-checked anticipations

Section 5.3 proposes that the forgotten-pioneer cell be reported as a candidate generator. Table S3 lists the hand-checked anticipations the axis puts there.

{tab['S3']}

{moved['anticipations']}

## S5 Reproducibility of the anchor draw

{repro}

## S6 Selection, the maximum-statistic null and contested nominations

Section 4.2 reports that the untrained percentile comes first on both accountings of Table 3. The checks below ask whether that ordering is an artefact of selecting the best of eleven candidates on the evaluation set, or of the nineteen contested nominations.

{moved['selection']}

## S7 Two further readings of the centrality controls

Section 4.4 removes vocabulary centrality from the axis. The two readings below, centrality drift as a fourth candidate indicator and a replication on the papers whose future window is complete, guard against over-reading that removal.

{moved['further']}
"""
(HERE / "online_resource_1.md").write_text(ESM)
body = s[s.index("## 1. Introduction"):s.index("## Statements and Declarations")]
print(f"main: {len(s.split()):,} words total, {len(body.split()):,} in Sections 1-7; "
      f"abstract {len(s[s.index('## Abstract') + 12:s.index('**Keywords**')].split())} words; "
      f"Online Resource 1: {len(ESM.split()):,} words")
