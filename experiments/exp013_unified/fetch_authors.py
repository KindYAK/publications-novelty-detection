#!/usr/bin/env python3
"""exp013 — fetch AUTHOR TRACK RECORD from OpenAlex (free API) for the forward ACL subset.

The dominant publication-day predictor of impact in the scientometrics literature is the authors'
prior prominence (preferential attachment / "rich get richer"). TF-IDF and our stack have zero
author signal. Here we add it, LEAKAGE-FREE:
  paper -> OpenAlex work -> authorships -> each author's counts_by_year (citations received/yr)
  author_prior_cit(author, Y) = sum of cited_by_count over years STRICTLY BEFORE the paper year Y
  per paper: max / sum / mean of its authors' prior citations  (max = the "star author" signal)
counts_by_year only covers ~last 10y, which is fine for our 2019-2022 evaluation window.
Saves author_prestige.parquet keyed by paper_id (acl_id).
"""
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

EXP13 = Path(__file__).resolve().parent
E = EXP13.parent
# optional contact address for OpenAlex's polite pool: set OPENALEX_MAILTO in the environment
MAILTO = os.environ.get("OPENALEX_MAILTO", "").strip()
MAIL_Q = ("&mailto=" + urllib.parse.quote(MAILTO)) if MAILTO else ""
OUT = EXP13 / "author_prestige.parquet"


def fetch(url, tries=4):
    for a in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=50) as r:
                return json.loads(r.read().decode())
        except Exception:
            time.sleep(2 * (a + 1))
    return None


def main():
    import sys
    sys.path.insert(0, str(E / "exp005_summary_anomaly"))
    import build_ladder  # noqa: E402
    subset = set(map(str, build_ladder.load_idealists(build_ladder.IDEA_SOURCES["novelty"]).keys()))
    acl = pd.read_parquet(E.parent / "data/processed/v3/acl_all.parquet")[["acl_id", "doi", "year"]]
    acl = acl[acl["acl_id"].astype(str).isin(subset)]   # only the forward feature-complete subset
    acl = acl.dropna(subset=["doi"]).drop_duplicates("doi")
    acl["doi"] = acl["doi"].str.lower()
    doi2pid = dict(zip(acl["doi"], acl["acl_id"].astype(str)))
    pid2year = dict(zip(acl["acl_id"].astype(str), acl["year"].astype(int)))
    dois = acl["doi"].tolist()
    print(f"papers with DOI: {len(dois)}", flush=True)

    # 1) works -> author ids per paper
    paper_authors = {}
    for i in range(0, len(dois), 50):
        flt = "|".join(dois[i:i + 50])
        url = ("https://api.openalex.org/works?filter=doi:" + urllib.parse.quote(flt)
               + "&per-page=50&select=doi,authorships" + MAIL_Q)
        data = fetch(url)
        if not data:
            continue
        for w in data.get("results", []):
            doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
            pid = doi2pid.get(doi)
            if pid is None:
                continue
            aids = [a["author"]["id"].rsplit("/", 1)[-1]
                    for a in w.get("authorships", []) if a.get("author", {}).get("id")]
            paper_authors[pid] = aids
        if i % 500 == 0:
            print(f"  works [{i}/{len(dois)}] mapped {len(paper_authors)}", flush=True)
        time.sleep(0.12)

    uniq = sorted({a for aids in paper_authors.values() for a in aids})
    print(f"unique authors: {len(uniq)}", flush=True)

    # 2) author counts_by_year (citations received per year)
    auth_cby = {}
    for i in range(0, len(uniq), 50):
        flt = "|".join(uniq[i:i + 50])
        url = ("https://api.openalex.org/authors?filter=openalex_id:" + urllib.parse.quote(flt)
               + "&per-page=50&select=id,counts_by_year" + MAIL_Q)
        data = fetch(url)
        if not data:
            continue
        for a in data.get("results", []):
            aid = a["id"].rsplit("/", 1)[-1]
            auth_cby[aid] = {c["year"]: c.get("cited_by_count", 0) for c in a.get("counts_by_year", [])}
        if i % 1000 == 0:
            print(f"  authors [{i}/{len(uniq)}] got {len(auth_cby)}", flush=True)
        time.sleep(0.12)

    # 3) leakage-free per-paper features
    rows = []
    for pid, aids in paper_authors.items():
        Y = pid2year.get(pid)
        if Y is None:
            continue
        pri = []
        for a in aids:
            cby = auth_cby.get(a)
            if cby is None:
                continue
            pri.append(sum(v for y, v in cby.items() if y < Y))
        if not pri:
            pri = [0]
        rows.append({"paper_id": pid, "n_auth_oa": len(aids),
                     "auth_max_prior_cit": float(np.max(pri)),
                     "auth_sum_prior_cit": float(np.sum(pri)),
                     "auth_mean_prior_cit": float(np.mean(pri))})
    out = pd.DataFrame(rows)
    out.to_parquet(OUT)
    print(f"\nsaved {len(out)} papers -> {OUT}")
    print(out[["auth_max_prior_cit", "auth_sum_prior_cit", "auth_mean_prior_cit"]].describe().round(0).to_string())


if __name__ == "__main__":
    main()
