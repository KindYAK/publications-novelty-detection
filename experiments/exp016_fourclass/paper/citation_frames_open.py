#!/usr/bin/env python3
"""An LLM-free reference standard, built from how human authors frame papers when they cite them.

Section 6.14 shows that citation framing agrees with our language-model labels on the nominated set.
This script removes the language models from the reference standard altogether. It runs the same
citation-frame extraction over every highly-cited paper in the corpus, not just the nominated ones,
and builds a contrast from the framing alone: papers that other authors overwhelmingly frame as an
ORIGIN ("first proposed", "seminal", "inspired by", "since X") against papers that other authors
overwhelmingly frame as an INSTRUMENT ("we use", "as a baseline", "we compare against"). Every
sentence behind those labels was written by a human author, in a paper of their own, before this study
existed.

The axis is then evaluated against that contrast with the same protocol as the main result. If it
holds up, the central objection to this paper -- that its labels came from a language model -- no
longer applies to this particular evaluation.

Scale forces a different matcher from citation_frames.py. With ~14,000 titles to look for, a regex
alternation is too slow, so titles are indexed as word shingles: each title contributes its rarest
few 5-word shingles, shared shingles are dropped, and every full text is tokenised once and looked up
by shingle. The reference-entry parsing, marker resolution and frame classification are imported
unchanged from citation_frames.py so that the two sections use one implementation.

Writes citation_frames_open.parquet (one row per citing-paper/cited-paper link),
citation_frames_open_papers.csv (per cited paper) and citation_frames_open.json (the evaluation).
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
ROOT = EXP16.parent.parent
FT = ROOT / "data/processed/v3/fulltext"
sys.path.insert(0, str(EXP16))
sys.path.insert(0, str(HERE))
from citation_frames import (classify, is_math, parse_marker, ay_mentions,  # noqa: E402
                            num_mentions, ref_start, sentences, MAX_GROUP)
from explore import load_corpus, load_gold, norm  # noqa: E402

WORKERS = 36
GRAM = 5                # words per title shingle
PER_TITLE = 3           # shingles kept per title
YR_LO, YR_HI = 2016, 2021
MIN_CITES = 50          # a paper needs an audience before its framing is estimable
CIT_PCT = 0.90          # the same top-decile restriction as the main contrast
B = 4000
STOP = set("a an the of for and or with to in on by from at as is are be we our this that "
           "using via towards toward new novel deep neural learning networks network model models "
           "approach method methods system systems framework study analysis paper".split())

IDX = {}                # shingle tuple -> aidn


def shingles(title):
    w = [x for x in re.findall(r"[a-z0-9']+", str(title).lower()) if len(x) > 1]
    if len(w) < GRAM:
        return []
    grams = [tuple(w[i:i + GRAM]) for i in range(len(w) - GRAM + 1)]
    # prefer shingles carrying content words; they collide far less across a 14k-title index
    grams.sort(key=lambda g: -sum(x not in STOP for x in g))
    return grams[:PER_TITLE + 3]


def build_index(titles):
    """titles: dict aidn -> title. Shingles claimed by more than one paper are discarded."""
    owner = defaultdict(set)
    for a, t in titles.items():
        for g in shingles(t):
            owner[g].add(a)
    per = defaultdict(list)
    for g, owners in owner.items():
        if len(owners) == 1:
            per[next(iter(owners))].append(g)
    idx, kept = {}, 0
    for a, gs in per.items():
        for g in gs[:PER_TITLE]:
            idx[g] = a
        kept += 1
    return idx, kept


def scan(fn):
    try:
        raw = (FT / fn).read_text(errors="replace")
    except OSError:
        return []
    t = re.sub(r"\s+", " ", raw)
    if len(t) < 4000:
        return []
    toks = [(m.group(0), m.start()) for m in re.finditer(r"[a-z0-9']+", t.lower())
            if len(m.group(0)) > 1]
    if len(toks) < GRAM + 20:
        return []
    words = [w for w, _ in toks]
    hits = {}                                        # aidn -> char offset of the title match
    for i in range(len(words) - GRAM + 1):
        a = IDX.get(tuple(words[i:i + GRAM]))
        if a is not None:
            hits.setdefault(a, []).append(toks[i][1])
    if not hits:
        return []

    rs = ref_start(t)
    sents = sentences(t[:rs])
    starts = np.cumsum([0] + [len(s) + 1 for s in sents[:-1]])
    out = []
    for aid, offs in hits.items():
        best = None
        for off in offs:
            mk = parse_marker(t[:off])
            if mk:
                best = mk
                if off >= rs:
                    break
        if not best:
            continue
        kind, key, yr = best
        pos = num_mentions(t, key, rs) if kind == "num" else ay_mentions(t, key, yr, rs)
        cnt = Counter()
        for p, size in pos:
            if size > MAX_GROUP:
                cnt["lumped"] += 1
                continue
            i = int(np.searchsorted(starts, p, side="right") - 1)
            s = sents[i]
            if is_math(s):
                cnt["math"] += 1
                continue
            cnt[classify(s, p - int(starts[i]))] += 1
        out.append({"file": fn, "aidn": aid, "kind": kind,
                    "origin": cnt["origin"], "use": cnt["use"], "both": cnt["both"],
                    "none": cnt["none"], "lumped": cnt["lumped"], "math": cnt["math"]})
    return out


def init(idx):
    global IDX
    IDX = idx


def boot_auc(y, s, seed=0, b=B):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s, float)
    d = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], s[i]))
    return (round(float(roc_auc_score(y, s)), 3),
            round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3))


def paired(y, a, b_, seed=1, b=B):
    rng = np.random.default_rng(seed)
    y, a, b_ = np.asarray(y), np.asarray(a, float), np.asarray(b_, float)
    d = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b_[i]))
    d = np.array(d)
    return (round(float(roc_auc_score(y, a) - roc_auc_score(y, b_)), 3),
            round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3),
            round(float((d <= 0).mean()), 3))


def main():
    corp = load_corpus().drop_duplicates("aidn").set_index("aidn")
    d = pd.read_parquet(ROOT / "data/processed/v3/dataset_v3.parquet",
                        columns=["arxiv_id", "title"])
    d["aidn"] = d["arxiv_id"].astype(str).map(norm)
    ttl = d.drop_duplicates("aidn").set_index("aidn")["title"].to_dict()

    pool_ids = corp[(corp["yr"] >= YR_LO) & (corp["yr"] <= YR_HI) & (corp["cit"] >= CIT_PCT)
                    & (corp["citation_count"] >= MIN_CITES)].index
    titles = {a: ttl[a] for a in pool_ids if a in ttl and isinstance(ttl[a], str)}
    idx, kept = build_index(titles)
    print(f"pool {len(pool_ids):,} papers, {kept:,} indexable, {len(idx):,} unique shingles",
          flush=True)

    files = sorted(p.name for p in FT.glob("*.txt"))
    print(f"scanning {len(files):,} full texts with {WORKERS} workers ...", flush=True)
    rows = []
    with Pool(WORKERS, initializer=init, initargs=(idx,)) as pl:
        for i, res in enumerate(pl.imap_unordered(scan, files, chunksize=128)):
            rows.extend(res)
            if i and i % 50000 == 0:
                print(f"  {i:,}/{len(files):,} -> {len(rows):,} links", flush=True)
    M = pd.DataFrame(rows)
    M.to_parquet(HERE / "citation_frames_open.parquet", index=False)
    print(f"{len(M):,} links over {M['aidn'].nunique():,} cited papers", flush=True)

    framed = M[(M["origin"] + M["use"] + M["both"]) > 0]
    agg = M.groupby("aidn").agg(citers=("file", "nunique"), origin=("origin", "sum"),
                                use=("use", "sum"), both=("both", "sum"), none=("none", "sum"))
    agg["citers_framed"] = framed.groupby("aidn")["file"].nunique()
    agg["citers_origin"] = (framed[(framed["origin"] + framed["both"]) > 0]
                            .groupby("aidn")["file"].nunique())
    agg[["citers_framed", "citers_origin"]] = agg[["citers_framed", "citers_origin"]].fillna(0)
    agg["framed"] = agg["origin"] + agg["use"] + agg["both"]
    agg["orig_share"] = (agg["origin"] + agg["both"]) / agg["framed"].replace(0, np.nan)
    agg["citer_orig_rate"] = agg["citers_origin"] / agg["citers_framed"].replace(0, np.nan)
    agg = agg.join(corp[["yr", "topic", "cit", "citation_count", "r_after_density",
                         "r_prior_nov", "r_frac_after"]], how="inner")
    agg.to_csv(HERE / "citation_frames_open_papers.csv")

    out = {"pool": int(len(pool_ids)), "indexable": int(kept), "shingles": int(len(idx)),
           "n_fulltexts": int(len(files)), "n_citing_files": int(M["file"].nunique()),
           "n_links": int(len(M)), "n_cited_papers": int(M["aidn"].nunique()),
           "config": {"gram": GRAM, "per_title": PER_TITLE, "years": [YR_LO, YR_HI],
                      "min_cites": MIN_CITES, "cit_pct": CIT_PCT},
           "contrasts": {}}
    earth, popd, under = load_gold()
    gold = set(earth) | set(popd) | set(under)

    for min_citers, min_framed in [(10, 12), (20, 25), (30, 40)]:
        E = agg[(agg["citers_framed"] >= min_citers) & (agg["framed"] >= min_framed)].copy()
        E = E[~E.index.isin(gold)]                    # keep the standard free of nominated papers
        if len(E) < 100:
            continue
        lo, hi = E["citer_orig_rate"].quantile([1 / 3, 2 / 3])
        pos = E[E["citer_orig_rate"] >= hi]
        neg = E[E["citer_orig_rate"] <= lo]
        C = pd.concat([pos.assign(y=1), neg.assign(y=0)])
        rec = {"min_citers": min_citers, "min_framed": min_framed,
               "n_eligible": int(len(E)), "n": int(len(C)), "n_pos": int(len(pos)),
               "cut_low": round(float(lo), 3), "cut_high": round(float(hi), 3),
               "median_citation_pct": {"origin_framed": round(float(pos["cit"].median()), 3),
                                       "use_framed": round(float(neg["cit"].median()), 3)},
               "median_citation_count": {"origin_framed": int(pos["citation_count"].median()),
                                         "use_framed": int(neg["citation_count"].median())},
               "auc": {}}
        for name, col in [("after_density", "r_after_density"), ("citation_count", "cit"),
                          ("prior_nov", "r_prior_nov"), ("frac_after", "r_frac_after")]:
            v = C[col]
            ok = v.notna().values
            if ok.sum() > 60:
                a, l, u = boot_auc(C["y"].values[ok], v.values[ok])
                rec["auc"][name] = {"auc": a, "ci": [l, u], "n": int(ok.sum())}
        m = C["r_after_density"].notna() & C["cit"].notna()
        dl, dlo, dup, p = paired(C["y"].values[m], C["r_after_density"].values[m],
                                 C["cit"].values[m])
        rec["delta_after_density_minus_citations"] = {"delta": dl, "ci": [dlo, dup],
                                                     "p_one_sided": p, "n": int(m.sum())}
        out["contrasts"][f"citers>={min_citers}"] = rec
        print(json.dumps(rec, indent=1), flush=True)

    (HERE / "citation_frames_open.json").write_text(json.dumps(out, indent=1))
    print("wrote citation_frames_open.json")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
