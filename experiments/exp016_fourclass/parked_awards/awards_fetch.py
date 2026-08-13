#!/usr/bin/env python3
"""Collect an EXTERNAL, HUMAN reference standard: conference best-paper awards, 2016-2024.

Motivation. Every label used elsewhere in this paper originates with a language model, and Section
6.7 shows those labels track reception. A best-paper award is the opposite kind of evidence on three
counts that matter here:

  it is human            a programme committee, not a model recalling a canon;
  it is contemporaneous  decided at acceptance, before any citations accumulate, so it cannot be a
                         restatement of fame the way a retrospective nomination can;
  it is independent      the decisions were made years before this study and without reference to it.

Source is Jeff Huang's best-paper-awards aggregation, which covers AAAI, ACL, CVPR, ICCV, ICML,
IJCAI, KDD, NeurIPS, SIGIR and WWW. Awards are matched to the arXiv corpus by normalised title.

Writes paper/awards.parquet (conference, year, title, matched arXiv id) and awards_fetch.json.
"""
import html
import json
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
DATA = EXP16.parent.parent / "data/processed/v3/dataset_v3.parquet"
sys.path.insert(0, str(EXP16))
from explore import norm  # noqa: E402

URL = "https://jeffhuang.com/best_paper_awards/"
VENUES = {"aaai": "AAAI", "acl": "ACL", "cvpr": "CVPR", "iccv": "ICCV", "icml": "ICML",
          "ijcai": "IJCAI", "kdd": "KDD", "nips": "NeurIPS", "neurips": "NeurIPS",
          "sigir": "SIGIR", "www": "WWW"}
YEARS = range(2016, 2025)


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research)"})
    return urllib.request.urlopen(req, timeout=90).read().decode("utf-8", "ignore")


def clean_title(s):
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip()


def key(s):
    """Match key: lowercase alphanumerics only, so punctuation and spacing cannot break a match."""
    return re.sub(r"[^a-z0-9]", "", clean_title(s).lower())


def parse(h):
    rows = []
    for m in re.finditer(r'<table[^>]*id="(\d{4})"[^>]*>(.*?)</table>', h, re.S):
        year = int(m.group(1))
        if year not in YEARS:
            continue
        current = None
        for tr in re.findall(r"<tr>(.*?)</tr>", m.group(2), re.S):
            v = re.search(r'category-name[^>]*>.*?conferences\.html#(\w+)', tr, re.S)
            if v:
                current = VENUES.get(v.group(1).lower())
            if current is None:
                continue
            td = re.search(r"<td>(.*?)</td>", tr, re.S)
            if not td:
                continue
            a = re.search(r"<a[^>]*>(.*?)</a>", td.group(1), re.S)
            title = clean_title(a.group(1) if a else td.group(1))
            if len(title) > 12:
                rows.append({"conference": current, "year": year, "title": title})
    return pd.DataFrame(rows).drop_duplicates(["conference", "year", "title"])


def main():
    print(f"fetching {URL} ...", flush=True)
    aw = parse(fetch(URL))
    print(f"parsed {len(aw)} awards, {aw['year'].min()}-{aw['year'].max()}", flush=True)
    print(aw.groupby("conference").size().sort_values(ascending=False).to_string(), flush=True)

    d = pd.read_parquet(DATA, columns=["arxiv_id", "title", "published", "source_category"])
    d["aidn"] = d["arxiv_id"].astype(str).map(norm)
    d = d.drop_duplicates("aidn")
    d["k"] = d["title"].astype(str).map(key)
    lut = {}
    for k_, a in zip(d["k"].values, d["aidn"].values):
        lut.setdefault(k_, a)

    aw["k"] = aw["title"].map(key)
    aw["aidn"] = aw["k"].map(lut)
    # arXiv titles sometimes carry a trailing subtitle or a leading venue tag; retry on a prefix key
    pref = {}
    for k_, a in zip(d["k"].values, d["aidn"].values):
        pref.setdefault(k_[:60], a)
    miss = aw["aidn"].isna()
    aw.loc[miss, "aidn"] = aw.loc[miss, "k"].str[:60].map(pref)

    hit = aw["aidn"].notna()
    print(f"\nmatched to arXiv corpus: {int(hit.sum())}/{len(aw)} ({hit.mean():.0%})", flush=True)
    print(aw[hit].groupby("conference").size().sort_values(ascending=False).to_string())
    aw.drop(columns=["k"]).to_parquet(HERE / "awards.parquet")
    out = {"n_awards_parsed": int(len(aw)), "n_matched": int(hit.sum()),
           "years": [int(aw["year"].min()), int(aw["year"].max())],
           "by_conference": aw[hit].groupby("conference").size().to_dict(),
           "by_year": aw[hit].groupby("year").size().to_dict()}
    (HERE / "awards_fetch.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["by_year"], indent=0))


if __name__ == "__main__":
    main()
