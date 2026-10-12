#!/usr/bin/env python3
"""Derive the Scientometrics version from manuscript_short_wave.md: author-year citations, the
journal's section structure, "Fig." captions, three tables moved to Online Resource 1, and a Springer
title page and declarations block. Content edits come afterwards (edit.py); this file is mechanical.

    python scientometrics/convert.py
"""
import json, pathlib, re

HERE = pathlib.Path(__file__).resolve().parent
PAPER = HERE.parent
src = (PAPER / "manuscript_short_wave.md").read_text()
body = src[src.index("## 1. Introduction"):]


def R(text, old, new, count=1):
    n = text.count(old)
    assert n == count, f"{n} occurrences (expected {count}) of: {old[:70]!r}"
    return text.replace(old, new)


# ---------------------------------------------------------------- 1. citations -> pandoc keys
NARRATIVE = {
    "Park and Yi [9]": "@r9", "Kelly, Papanikolaou, Seru and Taddy [10]": "@r10",
    "Funk and Owen-Smith [2]": "@r2", "Park, Leahey and Funk [12]": "@r12",
    "Leibel and Bornmann [15]": "@r15", "Ruan et al. [16]": "@r16",
    "Uzzi, Mukherjee, Stringer and Jones [20]": "@r20", "Shibayama and Wang [27]": "@r27",
    "Bornmann et al. [28]": "@r28", "Arts, Melluso and Veugelers [11]": "@r11",
    "Arts, Hou and Gomez [29]": "@r29", "Zhao and Zhang [30]": "@r30",
    "Tshitoyan et al. [40]": "@r40", "Holst et al. [6]": "@r6", "Wu et al. [3]": "@r3",
    "Park et al. [12]": "@r12",
}
for old, new in NARRATIVE.items():
    assert body.count(old) >= 1, old
    body = body.replace(old, new)


def expand(tok):
    tok = tok.strip()
    if "–" in tok or "-" in tok:
        a, b = re.split(r"[–-]", tok)
        return [f"@r{k}" for k in range(int(a), int(b) + 1)]
    return [f"@r{int(tok)}"]


def conv(m):
    keys = [k for t in m.group(1).split(",") for k in expand(t)]
    assert all(1 <= int(k[2:]) <= 60 for k in keys), m.group(0)
    return "[" + "; ".join(keys) + "]"


parts = re.split(r"(`[^`]*`)", body)                      # never touch code spans
for k in range(0, len(parts), 2):
    parts[k] = re.sub(r"\[(\d+(?:[–-]\d+)?(?:,\s*\d+(?:[–-]\d+)?)*)\]", conv, parts[k])
body = "".join(parts)
assert not re.search(r"\[\d+[–\-,\d ]*\]", "".join(parts[0::2])), "numeric citation left"

# ---------------------------------------------------------------- 2. section structure
body = R(body, "## 3. Data\n", "## 3. Data and methods\n\n### 3.1 Corpus, representation and citations\n")
body = R(body, "## 4. Method\n\n", "")
for a, b in [("4.1", "3.2"), ("4.2", "3.3"), ("4.3", "3.4"), ("4.4", "3.5")]:
    body = R(body, f"### {a} ", f"### {b} ")
body = R(body, "## 5. Evaluation design\n\n", "")
body = R(body, "### 5.1 What counts as ground truth, and why it is weak",
         "### 3.6 Reference standards, and why they are weak")
body = R(body, "### 5.2 ", "### 3.7 ")
body = R(body, "## 6. Results", "## 4. Results")
for k in range(1, 9):
    body = R(body, f"### 6.{k} ", f"### 4.{k} ")
body = R(body, "## 7. Discussion", "## 5. Discussion")
for a, b in [("7.1", "5.1"), ("7.2", "5.3"), ("7.3", "5.4"), ("7.4", "5.5")]:
    body = R(body, f"### {a} ", f"### {b} ")
body = R(body, "## 8. Limitations", "## 6. Limitations")
body = R(body, "## 9. Conclusion", "## 7. Conclusion")

SEC = {"1": "1", "2": "2", "2.1": "2.1", "2.2": "2.2", "2.3": "2.3", "2.4": "2.4", "2.5": "2.5",
       "3": "3.1", "4": "3", "4.1": "3.2", "4.2": "3.3", "4.3": "3.4", "4.4": "3.5",
       "5": "3.6", "5.1": "3.6", "5.2": "3.7",
       "6": "4", **{f"6.{k}": f"4.{k}" for k in range(1, 9)},
       "7": "5", "7.1": "5.1", "7.2": "5.3", "7.3": "5.4", "7.4": "5.5", "8": "6", "9": "7"}


def secref(m):
    nums = re.findall(r"\d+(?:\.\d+)?", m.group(2))
    out = m.group(2)
    for n in nums:
        assert n in SEC, f"unmapped section ref {n} in {m.group(0)!r}"
    return m.group(1) + " " + re.sub(r"\d+(?:\.\d+)?", lambda x: SEC[x.group(0)], m.group(2))


n_refs = len(re.findall(r"\b(Sections?) ((?:\d+(?:\.\d+)?)(?:(?:,| and| or| to) \d+(?:\.\d+)?)*)", body))
body = re.sub(r"\b(Sections?) ((?:\d+(?:\.\d+)?)(?:(?:,| and| or| to) \d+(?:\.\d+)?)*)", secref, body)

# ---------------------------------------------------------------- 3. figures: Springer says "Fig."
n_fig = len(re.findall(r"Figure (\d)", body))
body = re.sub(r"Figure (\d)", r"Fig. \1", body)

# ---------------------------------------------------------------- 4. three tables -> Online Resource 1
def cut_table(text, label):
    i = text.index(f"**{label}**")
    j = text.index("\n\n", i)                       # end of caption paragraph
    k = j + 2
    assert text[k] == "|", text[k:k + 40]
    while text[k] == "|":
        k = text.index("\n", k) + 1
    block = text[i:k]
    return text[:i] + text[k:].lstrip("\n"), block


esm = {}
body, esm["S1"] = cut_table(body, "Table 9")
body, esm["S2"] = cut_table(body, "Table 11")
body, esm["S3"] = cut_table(body, "Table 12")
for old, new in [("Table 9", "Table S1 (Online Resource 1)"), ("Table 11", "Table S2 (Online Resource 1)"),
                 ("Table 12", "Table S3 (Online Resource 1)"), ("Table 10", "Table 9")]:
    assert body.count(old) >= 1, old
    body = body.replace(old, new)
assert "Table 10" not in body and "Table 11" not in body and "Table 12" not in body
esm_text = "\n\n".join(esm[k].replace(f"**Table {n}**", f"**Table {k}**")
                      for k, n in [("S1", 9), ("S2", 11), ("S3", 12)])
(HERE / "esm_blocks.md").write_text(esm_text + "\n")

# ---------------------------------------------------------------- 5. declarations (Springer form)
i = body.index("## Data and code availability")
repro = body[body.index("One reproducibility note belongs here."):body.index("## Declarations")].strip()
(HERE / "esm_repro_note.md").write_text(repro + "\n")
body = body[:i]

DECL = """## Statements and Declarations

**Funding.** This research was funded by the Science Committee of the Ministry of Science and Higher Education of the Republic of Kazakhstan (grant no. AP23486904).

**Competing interests.** The authors have no relevant financial or non-financial interests to disclose.

**Ethics approval.** Not applicable. The study analyses published scientific documents and citation metadata and involves no human participants.

**Data and code availability.** All source metadata is public: arXiv listings and abstracts, Semantic Scholar citation records and OpenAlex reference records. The code, the derived feature tables for all 442,507 papers, both reference standards, the hand-coded audit sample behind the precision figures of Section 4.8, one result file per analysis and a script that re-reads every headline number of this paper from those result files are at https://github.com/KindYAK/contribution-typology. The embedding vectors are derived from a commercial API and are released as the aggregate statistics used in the paper rather than as raw vectors. A note on the reproducibility of the anchor draw is in Online Resource 1.

**Author contributions.** Conceptualization, K.Y., R.M. and A.K.; methodology, K.Y.; software, K.Y.; validation, K.Y. and A.K.; formal analysis, K.Y.; data curation, K.Y.; writing, original draft, K.Y.; writing, review and editing, K.Y., R.M. and A.K.; visualization, K.Y.; supervision, R.M.; project administration, K.Y. All authors discussed the results and read and approved the final manuscript.

**Use of large language models.** Language models are part of the object of study and not only a writing aid, so we separate the two roles. *As a measurement component*, one of the two reference standards evaluated here was produced by large language models run as agents over the arXiv record, as documented in Section 3.6; the authors then curated that set by hand, and Sections 3.6, 5.3 and 6 state what curation does and does not remove. The second standard contains no language model. Document embeddings were computed with commercial embedding models, named in Section 3.1 and ablated in Section 4.7. *As a writing aid*, the authors used a large language model for code review, for drafting and revising prose, and for checking the consistency of numbers between text, tables and result files. Every analysis was specified, executed and verified by the authors against the released scripts, and every number reported here was read back from a result file rather than taken from generated text. The authors take full responsibility for the content of the manuscript.

## References

::: {#refs}
:::
"""

# ---------------------------------------------------------------- 6. title page
TITLE = """# Who Started the Wave? Mapping Scientific Contribution Roles Beyond Citations to Find Candidate Wave-Forming Papers

**Kirill Yakunin**^1,\\*^ · **Rustam Mussabayev**^1,2^ · **Alexander Krassovitskiy**^1,2^

^1^ Laboratory for Analysis and Modeling of Information Processes, Institute of Information and Computational Technologies, Almaty 050010, Kazakhstan

^2^ AI Research Lab, Satbayev University, Almaty 050013, Kazakhstan

\\* Corresponding author: Kirill Yakunin, yakuninkirill671@gmail.com. Co-authors: rustam@iict.kz (R.M.), a.krassovitskiy@iict.kz (A.K.). ORCID: K.Y. 0000-0002-7378-9212 · R.M. 0000-0001-7283-5144 · A.K. 0000-0003-2948-374X

## Abstract

Citation counts measure scientific reception but do not distinguish the roles papers play in the development of a field. We show that these roles leave a temporal semantic signature recoverable from text and publication time alone, without a citation graph. Using 442,507 arXiv papers from four computer-science fields, we introduce later-neighbourhood density, a cohort-normalised measure of a paper's semantic wake: its similarity to the nearest later papers, ranked within year and field. Against a weakly supervised reference set of LLM-agent nominations followed by manual curation, and within the top citation decile, this single untrained statistic separates originators from influential derivative works with AUC 0.758, compared with 0.635 for citation count, and outperforms trained multi-feature models. The signal is temporal: the backward-looking counterpart is near chance, and the forward measure stabilises after roughly two years of subsequent literature. It matches the strongest reimplemented text-based indicator and remains informative where citation-based disruption measures are limited by incomplete reference coverage. To test whether the result depends on machine-generated labels, we build a second reference standard from nearly three million citing links, using how researchers themselves frame cited work as an origin or an instrument. The two standards agree (AUC 0.838); on 4,607 papers labelled from citation framing alone the measure separates the roles (AUC 0.576) whereas citation count falls below chance (0.459). Crossing the semantic-wake axis with citation impact yields a four-cell typology. A substantial share of the signal reflects proximity to the vocabulary a field later adopts, which motivates a non-causal reading.

**Keywords** scientometrics · science of science · scientific contribution roles · citation-free indicators · semantic neighbourhoods · research evaluation

**JEL Classification** O31 · O33 · C55

"""
out = TITLE + body.rstrip() + "\n\n" + DECL
(HERE / "manuscript_scientometrics.md").write_text(out)
abstract = out[out.index("## Abstract") + 12:out.index("**Keywords**")].split()
n_keys = len(re.findall(r"@r\d+", out))
print(f"written: {len(out.split()):,} words; abstract {len(abstract)} words; {n_refs} section refs remapped; "
      f"{n_fig} figure refs; {n_keys} citation keys")
