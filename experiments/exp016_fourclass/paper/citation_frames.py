#!/usr/bin/env python3
"""How do other authors FRAME a nominated paper when they cite it?

The weakest part of the evaluation is that the contrast labels came from language models. This
script builds an independent, human-authored, LLM-free signal for the same construct out of the full
texts already in the corpus, and asks whether it agrees with the labels.

The idea is standard in the citation-function literature (Teufel et al., 2006; Jurgens et al., 2018;
Cohan et al., 2019): the sentence around a citation says what the citing author thinks the cited work
IS. A paper that opened a direction gets framed as an origin -- "first proposed", "seminal",
"inspired by", "the X paradigm", "since X" -- while a paper that is a good tool gets framed as an
instrument -- "we use", "as a baseline", "we compare against", "outperforms". Every one of those
sentences was written by a human author before this study existed, so the resulting score cannot have
been contaminated by our labels, our axis, or any model of ours.

Pipeline per citing full text:
  1. locate the nominated paper's title in the text (this is the citation link, and it is exact);
  2. read the surrounding reference-list entry to recover the in-text marker, either a numeric key
     ("[72]") or an author-year key ("Vaswani et al. (2017)");
  3. find that marker in the body, outside the reference list;
  4. classify the sentence it sits in as origination-framed, usage-framed, or neither.

Writes citation_frames.json and citation_frames.parquet (one row per resolved mention).
"""
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
ROOT = EXP16.parent.parent
FT = ROOT / "data/processed/v3/fulltext"
sys.path.insert(0, str(EXP16))
from explore import load_gold, norm  # noqa: E402

RG = shutil.which("rg") or "/opt/conda/bin/rg"
WORKERS = 40
WIN = 320            # chars before a title match that should contain the reference-list entry head
NEAR = 120           # a framing cue counts only if it lies this close to the citation marker
MAX_GROUP = 3        # a citation bundling more than this many works carries no per-paper framing
AUDIT_EVERY = 400    # write out every Nth classified sentence for the manual audit sample

# ---------------------------------------------------------------- frame lexicon
# Aligned with the citation-function taxonomies above: ORIGIN covers Motivation/Basis/Extension
# framings, USE covers Uses/Comparison framings. Both lists are deliberately narrow -- a sentence
# matching neither is dropped rather than guessed at.
ORIGIN = re.compile(r"""(?ix)
    \b(?: first \s+ (?:introduc|propos|present|appl|demonstrat|show|explor|studi|us)\w*
        | originally \s+ (?:introduc|propos|present|develop|formulat)\w*
        | (?:introduced|introduces|introducing|propos|pioneer|initiat|launch|catalys|cataliz
            |populariz|popularis)\w* \s+ (?:by|in)\b
        | seminal | pioneer(?:ing|ed) | landmark | ground-?breaking | trail-?blazing
        | foundational | the \s+ (?:original|earliest|first) \s+
            (?:work|paper|study|formulation|model|method|approach|version|proposal|architecture)
        | inspir\w+ \s+ by | motivat\w+ \s+ by
        | build(?:s|ing|t)? \s+ (?:on|upon) (?! \s+ (?:each|top \s+ of \s+ each))
        | based \s+ on \s+ the \s+
            (?:idea|insight|observation|framework|formulation|architecture|paradigm)
        | in \s+ the \s+ spirit \s+ of | along \s+ the \s+ lines \s+ of
        | spark\w* | spawn\w* | (?:gave|given|gives) \s+ rise \s+ to
        | paved \s+ the \s+ way | ushered \s+ in | opened \s+ (?:up \s+)? (?:a|the|new)
        | led \s+ to \s+ (?:a|an|the) \s+ (?:line|series|wave|surge|flurry|body|number|explosion)
        | the \s+ (?:introduction|advent|emergence|arrival|success|popularity|rise) \s+ of
        | (?:since|following|after) \s+ the \s+ (?:seminal|original|introduction|work|success)
        | a \s+ (?:large|growing|vast|substantial|rich|long) \s+ (?:body|line|stream)
            \s+ of \s+ (?:work|research|literature|studies)
        | (?:de-?facto|de \s+ facto) \s+ standard | became \s+ the \s+ (?:standard|dominant|default)
        | paradigm \s+ shift | starting \s+ point
    )\b""")

USE = re.compile(r"""(?ix)
    \b(?: we \s+ (?:use|used|uses|adopt\w*|employ\w*|appl(?:y|ied)|utili[sz]\w*|leverag\w*
                    |follow\w*|implement\w*|fine-?tune\w*|finetun\w*|train\w*|initiali[sz]\w*
                    |take|took|choose|chose|select\w*|report\w*|evaluat\w*|test\w*|benchmark\w*
                    |compar\w*|run|ran|reproduc\w*)
        | (?:as|our|the|a|strong|standard|competitive) \s+ baselines?
        | baselines? \s+ (?:include|includes|are|is|consist|used|from)
        | compared? \s+ (?:with|to|against) | comparison \s+ (?:with|to|against)
        | outperform\w* | surpass\w* | on \s+ par \s+ with | better \s+ than
        | state-of-the-art \s+ (?:results?|performance|accuracy|model)
        | (?:pre-?trained|off-the-shelf|official|public|released) \s+
            (?:weights|checkpoints?|implementation|code|model|models)
        | following \s+ (?:the \s+)? (?:setup|settings?|protocol|procedure|implementation
            |hyper-?parameters?|configuration|split)
    )\b""")

# ------------------------------------------------------- reference-entry parsers
NAME = r"[A-Z][A-Za-z'’À-ſ\-]{1,24}"
PARTICLE = r"(?:van|von|de|del|della|di|da|dos|le|la|ten|ter|den|der|bin|al)"
SURNAME = rf"(?:{PARTICLE}\s+)?{NAME}"
YEAR = r"(?:19|20)\d\d"

# "[72] Ashish Vaswani, ..." / "[14] A. Vaswani, ..."
RE_NUM_BR = re.compile(rf"\[(\d{{1,3}})\]\s+(?=(?:{NAME}|[A-Z]\.))")
# "23. Devlin, J., Chang, M.W., ..." (Springer LNCS)
RE_NUM_DOT = re.compile(rf"(?:^|[\s.\]])(\d{{1,3}})\.\s+(?={NAME},\s*(?:[A-Z]\.|{NAME}))")
# printed author-year bib label: "Vaswani et al. (2017)", "Dinh et al. [2014]",
# "Loshchilov and Hutter [2019]", "[Selvaraju et al.(2019)Selvaraju, ...]"
RE_AY_LABEL = re.compile(
    rf"\[?({SURNAME})\s*(?:et\s*al\.?|and\s+{SURNAME}|&\s*{SURNAME})?\s*[\(\[]({YEAR})[a-z]?[\)\]]")
# unlabelled ACL style: "Ashish Vaswani, Noam Shazeer, ... . 2017. Attention is all you need."
RE_AY_ACL = re.compile(rf"(?:^|(?<=[.;\]]))\s*(?:{NAME}\s+)*?({SURNAME})\s*[,;]"
                       rf"[^.]{{0,400}}?\.\s*({YEAR})[a-z]?\.\s*$")
# "Devlin, J., Chang, M.W., Lee, K., Toutanova, K.: BERT: ..." -> surname first, year later
RE_AY_LNCS = re.compile(rf"(?:^|(?<=[.;\]]))\s*({SURNAME}),\s*(?:[A-Z]\.\s*)+")


def sentences(t):
    """Cheap sentence split that does not break on the abbreviations common in citations."""
    t = re.sub(r"\b(et al|e\.g|i\.e|cf|vs|Fig|Eq|Tab|Sec|approx|resp|etc|al)\.", r"\1․", t)
    parts = re.split(r"(?<=[.!?․])\s+(?=[\(\[\"“]?[A-Z0-9])", t)
    return [p.replace("․", ".") for p in parts]


def ref_start(t):
    """Byte offset where the reference list begins, or len(t) if we cannot find one."""
    best = None
    for m in re.finditer(r"(?:^|[\s.])(?:R\s?EFERENCES|References|REFERENCES|Bibliography"
                         r"|BIBLIOGRAPHY|Referen\s?ces)\b", t):
        if m.start() > 0.35 * len(t):
            best = m.end()
    return best if best is not None else len(t)


def parse_marker(window):
    """Recover the in-text citation key from the text immediately before a title match.

    Returns (kind, key, year) where kind is 'num' or 'ay', or None. Numeric keys win when both are
    present, because a numeric-style paper has no author-year marker in its body.
    """
    tail = window[-WIN:]
    nb = list(RE_NUM_BR.finditer(tail))
    nd = list(RE_NUM_DOT.finditer(tail))
    cands = [(m.end(), "num", m.group(1), None) for m in nb + nd]
    for m in RE_AY_LABEL.finditer(tail):
        cands.append((m.end(), "ay", m.group(1), m.group(2)))
    m = RE_AY_ACL.search(tail)
    if m:
        cands.append((m.end(), "ay", m.group(1), m.group(2)))
    if not cands:
        m = None
        for m2 in RE_AY_LNCS.finditer(tail):
            m = m2
        if m:
            cands.append((m.end(), "ay", m.group(1), None))
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])                 # the entry head nearest the title wins
    _, kind, key, yr = cands[0]
    return kind, key, yr


def num_mentions(t, key, hard_stop):
    """(position, group_size) for in-text references to a numeric key, ranges expanded."""
    k, out = int(key), []
    for m in re.finditer(r"\[([\d,\s–—\-]{1,60})\]", t[:hard_stop]):
        parts = [x for x in re.split(r"[,\s]+", m.group(1)) if x]
        hit, size = False, 0
        for part in parts:
            r = re.fullmatch(r"(\d{1,3})[–—\-](\d{1,3})", part)
            if r:
                lo, up = int(r.group(1)), int(r.group(2))
                if up - lo > 40:
                    continue
                size += up - lo + 1
                hit |= lo <= k <= up
            elif part.isdigit():
                size += 1
                hit |= int(part) == k
        if hit:
            out.append((m.start(), size))
    return out


def ay_mentions(t, sur, yr, hard_stop):
    """(position, group_size) for author-year mentions; group size counts years in the bracket."""
    s = re.escape(sur)
    yrs = rf"(?:{yr}|{int(yr) - 1}|{int(yr) + 1})" if yr else YEAR
    pat = re.compile(rf"\b{s}\s*(?:et\s*al\.?|and\s+{NAME}|&\s*{NAME})?\s*"
                     rf"[\(\[,;]?\s*{yrs}[a-z]?\b")
    out = []
    for m in pat.finditer(t[:hard_stop]):
        lo = max(0, m.start() - 200)
        seg = t[lo:m.end() + 200]
        i = m.start() - lo
        op = max(seg.rfind("(", 0, i), seg.rfind("[", 0, i))
        cl = min([x for x in (seg.find(")", i), seg.find("]", i)) if x >= 0] or [-1])
        size = len(re.findall(YEAR, seg[op:cl])) if 0 <= op < cl else 1
        out.append((m.start(), max(1, size)))
    return out


MATHY = re.compile(r"\\(?:displaystyle|mathbf|mathrm|frac|subscript|superscript)|"
                   r"subscript \w|superscript \w")


JUNK = re.compile(r"https?://|^\s*(?:Figure|Fig\.|Table|TABLE|Algorithm)\s*\d")


def is_math(s):
    """Extraction artefacts: LaTeX dumps, URLs and float captions carry no framing but do match."""
    if MATHY.search(s) or JUNK.search(s):
        return True
    a = sum(c.isalpha() or c.isspace() for c in s)
    return len(s) > 0 and a / len(s) < 0.78


def classify(sent, off):
    """Frame of ONE mention. A cue counts only within NEAR characters of the marker itself, which
    keeps the label attached to the right reference in sentences that cite several works."""
    lo, hi = max(0, off - NEAR), off + NEAR
    o = any(lo <= m.start() <= hi or lo <= m.end() <= hi for m in ORIGIN.finditer(sent))
    u = any(lo <= m.start() <= hi or lo <= m.end() <= hi for m in USE.finditer(sent))
    return "origin" if o and not u else "use" if u and not o else "both" if o else "none"


def scan(args):
    fn, pats = args
    try:
        raw = (FT / fn).read_text(errors="replace")
    except OSError:
        return []
    t = re.sub(r"\s+", " ", raw)
    if len(t) < 4000:
        return []
    rs = ref_start(t)
    sents = sentences(t[:rs])
    starts = np.cumsum([0] + [len(s) + 1 for s in sents[:-1]])
    out = []
    for aid, pat in pats.items():
        best = None
        for m in re.finditer(pat, t):
            mk = parse_marker(t[:m.start()])
            if mk:
                best = mk
                if m.start() >= rs:                 # a match inside the reference list is the entry
                    break
        if not best:
            continue
        kind, key, yr = best
        pos = (num_mentions(t, key, rs) if kind == "num"
               else ay_mentions(t, key, yr, rs))
        if not pos:
            out.append({"file": fn, "aidn": aid, "kind": kind, "n_mentions": 0,
                        "origin": 0, "use": 0, "both": 0, "none": 0})
            continue
        cnt, audit = Counter(), []
        for p, size in pos:
            if size > MAX_GROUP:
                cnt["lumped"] += 1
                continue
            i = int(np.searchsorted(starts, p, side="right") - 1)
            s = sents[i]
            if is_math(s):
                cnt["math"] += 1
                continue
            c = classify(s, p - int(starts[i]))
            cnt[c] += 1
            if c != "none" and (p + hash(aid)) % AUDIT_EVERY == 0:
                audit.append(f"{c}\t{aid}\t{kind}:{key}\t{fn}\t{s[:400]}")
        out.append({"file": fn, "aidn": aid, "kind": kind,
                    "n_mentions": int(sum(1 for _, s in pos if s <= MAX_GROUP)) - cnt["math"],
                    "n_lumped": cnt["lumped"], "n_math": cnt["math"], "origin": cnt["origin"], "use": cnt["use"],
                    "both": cnt["both"], "none": cnt["none"],
                    "audit": "\n".join(audit) or None})
    return out


def title_pattern(title):
    """A distinctive contiguous fragment of a title, whitespace-flexible, min 4 content words."""
    t = re.sub(r"^[A-Za-z0-9][\w\-\+\.]{0,18}\s*[:,]\s*", "", str(title))
    w = [re.escape(x) for x in re.findall(r"[A-Za-z0-9][\w'\-]*", t) if len(x) > 1]
    return r"\s+".join(w[:7]) if len(w) >= 4 else None


def main():
    mp = HERE / "frames_meta.json"          # optional: titles for nominations outside the corpus
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    d = pd.read_parquet(ROOT / "data/processed/v3/dataset_v3.parquet",
                        columns=["arxiv_id", "title"])
    d["aidn"] = d["arxiv_id"].astype(str).map(norm)
    ttl = d.drop_duplicates("aidn").set_index("aidn")["title"].to_dict()

    earth, popd, under = load_gold()
    ids = sorted(set(list(earth) + list(popd) + list(under)))
    pats = {}
    for a in ids:
        title = (meta.get(a) or {}).get("title") or ttl.get(a) or ""
        p = title_pattern(title)
        if p:
            pats[a] = p
    print(f"{len(pats)}/{len(ids)} nominated papers have a usable title pattern", flush=True)

    pf = HERE / "_frames_pat.txt"
    pf.write_text("\n".join(pats.values()) + "\n")
    print("prefiltering the corpus with ripgrep ...", flush=True)
    r = subprocess.run([RG, "-U", "-i", "-l", "-f", str(pf), "--no-messages", "-j", "32", "."],
                       cwd=FT, capture_output=True, text=True)
    files = [x[2:] if x.startswith("./") else x for x in r.stdout.split("\n") if x.strip()]
    print(f"{len(files):,} candidate citing files", flush=True)

    comp = {a: re.compile(p, re.I) for a, p in pats.items()}
    rows = []
    with Pool(WORKERS) as pool:
        for i, res in enumerate(pool.imap_unordered(scan, ((f, comp) for f in files),
                                                    chunksize=64)):
            rows.extend(res)
            if i % 20000 == 0:
                print(f"  {i:,}/{len(files):,} files, {len(rows):,} links", flush=True)
    M = pd.DataFrame(rows)
    M.to_parquet(HERE / "citation_frames.parquet", index=False)
    print(f"\n{len(M):,} resolved citation links, "
          f"{int(M['n_mentions'].sum()):,} in-text mentions")
    print(M.groupby("kind")[["n_mentions", "origin", "use"]].sum().to_string())

    aud = [x for x in M["audit"].dropna().tolist() if x]
    (HERE / "citation_frames_audit.tsv").write_text(
        "frame\taidn\tmarker\tfile\tsentence\n" + "\n".join(aud) + "\n")
    print(f"audit sample: {sum(x.count(chr(10)) + 1 for x in aud):,} sentences "
          f"-> citation_frames_audit.tsv")
    M = M.drop(columns=["audit"])

    agg = M.groupby("aidn").agg(n_citers=("file", "nunique"),
                                mentions=("n_mentions", "sum"), origin=("origin", "sum"),
                                use=("use", "sum"), both=("both", "sum"), none=("none", "sum"))
    per = M[(M["origin"] + M["use"] + M["both"]) > 0]
    cit = per.groupby("aidn").agg(citers_framed=("file", "nunique"))
    co = per[(per["origin"] + per["both"]) > 0].groupby("aidn").agg(
        citers_origin=("file", "nunique"))
    agg = agg.join(cit).join(co)
    agg[["citers_framed", "citers_origin"]] = agg[["citers_framed", "citers_origin"]].fillna(0)
    agg["citer_orig_rate"] = agg["citers_origin"] / agg["citers_framed"].replace(0, np.nan)
    agg["framed"] = agg["origin"] + agg["use"] + agg["both"]
    agg["orig_share"] = (agg["origin"] + agg["both"]) / agg["framed"].replace(0, np.nan)
    agg["orig_per_citer"] = (agg["origin"] + agg["both"]) / agg["n_citers"]
    agg.to_csv(HERE / "citation_frames_papers.csv")
    (HERE / "citation_frames.json").write_text(json.dumps({
        "n_patterns": len(pats), "n_candidate_files": len(files),
        "n_citing_files": int(M["file"].nunique()),
        "n_links": int(len(M)), "n_mentions": int(M["n_mentions"].sum()),
        "by_kind": {k: int(v) for k, v in M["kind"].value_counts().items()},
        "papers_with_frames": int((agg["framed"] > 0).sum())}, indent=1))
    print(f"\npapers with at least one framed mention: {(agg['framed'] > 0).sum()}/{len(pats)}")
    print(agg.sort_values("framed", ascending=False).head(12).to_string())


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
