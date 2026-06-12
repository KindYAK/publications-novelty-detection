#!/usr/bin/env python3
"""exp010 — fetch citation time series (counts_by_year) from OpenAlex. Free API.

Batch lookup by DOI (50 per request, OR-filter), polite pool via mailto.
NOTE: OpenAlex counts_by_year covers only the LAST 10 calendar years — for old papers
the early part of the curve is missing. Analyses must respect that window.
"""
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

EXP10 = Path(__file__).resolve().parent
EXP10.mkdir(exist_ok=True)
E = EXP10.parent
# optional contact address for OpenAlex's polite pool: set OPENALEX_MAILTO in the environment
MAILTO = os.environ.get("OPENALEX_MAILTO", "").strip()
MAIL_Q = ("&mailto=" + urllib.parse.quote(MAILTO)) if MAILTO else ""
OUT = EXP10 / "openalex_counts.parquet"


def fetch(url, tries=4):
    for a in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=40) as r:
                return json.loads(r.read().decode())
        except Exception:
            time.sleep(2 * (a + 1))
    return None


def main():
    acl = pd.read_parquet(E.parent / "data/processed/v3/acl_all.parquet")
    sc = pd.read_parquet(E / "exp006_methodology/scores.parquet")[["paper_id", "year"]]
    m = sc.merge(acl[["acl_id", "doi"]], left_on="paper_id", right_on="acl_id", how="left")
    m = m.dropna(subset=["doi"]).drop_duplicates("doi")
    print(f"papers with DOI: {len(m)}")
    doi2pid = dict(zip(m["doi"].str.lower(), m["paper_id"]))

    rows = []
    dois = m["doi"].str.lower().tolist()
    for i in range(0, len(dois), 50):
        batch = dois[i:i + 50]
        flt = "|".join(batch)
        url = ("https://api.openalex.org/works?filter=doi:" + urllib.parse.quote(flt)
               + f"&per-page=50&select=doi,cited_by_count,counts_by_year,publication_year"
               + MAIL_Q)
        data = fetch(url)
        if not data:
            print(f"  batch {i//50}: FAILED")
            continue
        for w in data.get("results", []):
            doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
            pid = doi2pid.get(doi)
            if pid is None:
                continue
            rows.append({"paper_id": pid, "oa_cited": w.get("cited_by_count"),
                         "pub_year": w.get("publication_year"),
                         "counts": json.dumps({c["year"]: c["cited_by_count"]
                                               for c in w.get("counts_by_year", [])})})
        if i % 500 == 0:
            print(f"  [{i}/{len(dois)}] got {len(rows)}", flush=True)
        time.sleep(0.15)

    df = pd.DataFrame(rows)
    df.to_parquet(OUT)
    print(f"fetched {len(df)} -> {OUT}")


if __name__ == "__main__":
    main()
