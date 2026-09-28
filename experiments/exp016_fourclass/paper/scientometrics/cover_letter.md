# Cover letter

**To:** the Editors of *Scientometrics* and the Guest Editors of the collection *Bibliometric Measures of Epistemic Change*, Prof. Jochen Gläser and Dr Kevin Boyack

**Manuscript:** Who Started the Wave? Mapping Scientific Contribution Roles Beyond Citations to Find Candidate Wave-Forming Papers

**Authors:** Kirill Yakunin (corresponding), Rustam Mussabayev, Alexander Krassovitskiy — Institute of Information and Computational Technologies, Almaty, Kazakhstan

Dear Editors,

We submit the manuscript above for consideration in the collection *Bibliometric Measures of Epistemic Change*.

The paper asks how much of a paper's role in the development of its field — the paper a research wave formed around, as against the tools, benchmarks and variants the wave used — can be read from text and publication dates alone, with no citation graph. Its measure, later-neighbourhood density, is the mean similarity between a paper and the twenty semantically nearest papers published after it, ranked within the paper's own field and year. It is computed for 442,507 arXiv computer-science papers and evaluated against two reference standards of different origin.

The collection's five topics are where the paper's weight lies:

- *Conceptualisation and operationalisation.* The measure treats a paper's contribution as a property of the body of later work that came to sit closest to it, not as an event recorded in the paper's own metadata, and it returns a kind of role rather than a magnitude (Sections 3.5 and 5.2).
- *Ground truths.* No benchmark of contribution role exists. We build two: a curated set of nominations made by four language-model agents working independently over the arXiv record (n = 140 in the main contrast), and a standard with no model in it, in which 4,607 papers are labelled by how the researchers citing them frame the work, as an origin or as an instrument, in 2,989,195 citing links from 442,208 full texts. The two agree at AUC 0.838, and Sections 3.6 and 5.3 state what each can and cannot support, including why the "forgotten pioneer" cell cannot be validated by any retrospective judge.
- *Metadata.* The measure needs titles, abstracts and dates only. Section 4.4 quantifies the strongest objection we know: a single cosine to the field's later vocabulary reaches AUC 0.723 against the measure's 0.758, which we cannot distinguish, and we report what survives removing it (0.692) rather than assert origination.
- *Validation.* Reimplemented text indicators (Kelly et al.; Arts et al.) and a disruption index from OpenAlex are run against the measure on the same papers under one protocol (Section 4.6); the disruption index is shown to depend on reference coverage in this corpus.
- *Artificial intelligence.* Language models appear as a labelling instrument, and the paper's design tests whether its result depends on them; the citation-frame standard is extracted from full texts by a rule-based pipeline with hand-audited precision.

The manuscript is not under consideration elsewhere, has not been published in any form, and all authors have approved it. Code, derived data and both reference standards are public at https://github.com/KindYAK/contribution-typology, together with a script that re-reads every reported number from the released result files. Robustness tables are supplied as Online Resource 1.

Yours sincerely,

Kirill Yakunin, on behalf of the authors
