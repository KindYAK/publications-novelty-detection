#!/usr/bin/env python3
"""exp010 — second OpenAlex pass: field-normalized outcomes + publication-day metadata.

Outcomes (cleaner than raw citations):
  fwci                              field-weighted citation impact
  citation_normalized_percentile    percentile within field+year
Features (known on publication day):
  referenced_works_count            bibliography size
  n_authors, n_institutions         team size
  is_oa                             open access
"""
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

EXP10 = Path(__file__).resolve().parent
E = EXP10.parent
# optional contact address for OpenAlex's polite pool: set OPENALEX_MAILTO in the environment
MAILTO = os.environ.get("OPENALEX_MAILTO", "").strip()
MAIL_Q = ("&mailto=" + urllib.parse.quote(MAILTO)) if MAILTO else ""
SELECT ="doi,fwci,citation_normalized_percentile,referenced_works_count,authorships,open_access"


def fetch(url, tries=4):
    for a in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception:
            time.sleep(2 * (a + 1))
    return None


def main():
    acl = pd.read_parquet(E.parent / "data/processed/v3/acl_all.parquet")
    sc = pd.read_parquet(E / "exp006_methodology/scores.parquet")[["paper_id"]]
    m = sc.merge(acl[["acl_id", "doi"]], left_on="paper_id", right_on="acl_id", how="left")
    m = m.dropna(subset=["doi"]).drop_duplicates("doi")
    doi2pid = dict(zip(m["doi"].str.lower(), m["paper_id"]))
    dois = m["doi"].str.lower().tolist()
    print(f"DOIs: {len(dois)}")

    rows = []
    for i in range(0, len(dois), 50):
        flt = "|".join(dois[i:i + 50])
        url = ("https://api.openalex.org/works?filter=doi:" + urllib.parse.quote(flt)
               + f"&per-page=50&select={SELECT}" + MAIL_Q)
        data = fetch(url)
        if not data:
            print(f"  batch {i//50}: FAILED")
            continue
        for w in data.get("results", []):
            doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
            pid = doi2pid.get(doi)
            if pid is None:
                continue
            auth = w.get("authorships") or []
            insts = {i2.get("id") for a in auth for i2 in (a.get("institutions") or [])}
            cnp = w.get("citation_normalized_percentile") or {}
            rows.append({"paper_id": pid,
                         "fwci": w.get("fwci"),
                         "cit_pct_field": cnp.get("value"),
                         "n_refs": w.get("referenced_works_count"),
                         "n_authors": len(auth),
                         "n_institutions": len(insts),
                         "is_oa": bool((w.get("open_access") or {}).get("is_oa"))})
        if i % 500 == 0:
            print(f"  [{i}/{len(dois)}] got {len(rows)}", flush=True)
        time.sleep(0.15)

    pd.DataFrame(rows).to_parquet(EXP10 / "openalex_meta.parquet")
    print(f"fetched {len(rows)} -> openalex_meta.parquet")


if __name__ == "__main__":
    main()
