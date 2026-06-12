#!/usr/bin/env python3
"""exp010 — fetch reference publication YEARS for the Mukherjee-2017 hotspot signal.

Two-hop OpenAlex:
  1. focal works (by DOI, 50/batch) -> referenced_works ids + focal publication_year
  2. dedupe all referenced ids -> batch fetch publication_year
Then per focal paper compute:
  ref_age_mean  (D_mu)            mean(focal_year - ref_year)
  ref_age_cov   (D_theta)         std/mean of ref ages
  ref_recent_share               fraction of refs <= 2 years old (frontier-chasing)
  ref_count_resolved
"""
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

EXP10 = Path(__file__).resolve().parent
E = EXP10.parent
# optional contact address for OpenAlex's polite pool: set OPENALEX_MAILTO in the environment
MAILTO = os.environ.get("OPENALEX_MAILTO", "").strip()
MAIL_Q = ("&mailto=" + urllib.parse.quote(MAILTO)) if MAILTO else ""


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
    sc = pd.read_parquet(E / "exp006_methodology/scores.parquet")[["paper_id", "year"]]
    m = sc.merge(acl[["acl_id", "doi"]], left_on="paper_id", right_on="acl_id", how="left")
    m = m.dropna(subset=["doi"]).drop_duplicates("doi")
    doi2pid = dict(zip(m["doi"].str.lower(), m["paper_id"]))
    dois = m["doi"].str.lower().tolist()
    print(f"DOIs: {len(dois)}", flush=True)

    # hop 1: focal -> referenced_works
    focal = {}
    for i in range(0, len(dois), 50):
        flt = "|".join(dois[i:i + 50])
        url = ("https://api.openalex.org/works?filter=doi:" + urllib.parse.quote(flt)
               + "&per-page=50&select=doi,publication_year,referenced_works" + MAIL_Q)
        data = fetch(url)
        if not data:
            continue
        for w in data.get("results", []):
            doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
            pid = doi2pid.get(doi)
            if pid:
                focal[pid] = {"fy": w.get("publication_year"),
                              "refs": w.get("referenced_works") or []}
        if i % 1000 == 0:
            print(f"  hop1 [{i}/{len(dois)}]", flush=True)
        time.sleep(0.12)
    print(f"focal resolved: {len(focal)}", flush=True)

    # hop 2: unique referenced ids -> year
    allref = sorted({r for v in focal.values() for r in v["refs"]})
    print(f"unique references: {len(allref)}", flush=True)
    refyear = {}
    for i in range(0, len(allref), 50):
        ids = [r.split("/")[-1] for r in allref[i:i + 50]]
        url = ("https://api.openalex.org/works?filter=openalex:" + urllib.parse.quote("|".join(ids))
               + "&per-page=50&select=id,publication_year" + MAIL_Q)
        data = fetch(url)
        if not data:
            continue
        for w in data.get("results", []):
            refyear[w["id"]] = w.get("publication_year")
        if i % 5000 == 0:
            print(f"  hop2 [{i}/{len(allref)}] resolved {len(refyear)}", flush=True)
        time.sleep(0.12)

    rows = []
    for pid, v in focal.items():
        fy = v["fy"]
        ages = [fy - refyear[r] for r in v["refs"]
                if r in refyear and refyear[r] and fy and fy - refyear[r] >= 0]
        if len(ages) < 5:
            rows.append({"paper_id": pid, "ref_age_mean": np.nan, "ref_age_cov": np.nan,
                         "ref_recent_share": np.nan, "ref_count_resolved": len(ages)})
            continue
        ages = np.array(ages, float)
        rows.append({"paper_id": pid,
                     "ref_age_mean": float(ages.mean()),
                     "ref_age_cov": float(ages.std() / (ages.mean() + 1e-9)),
                     "ref_recent_share": float((ages <= 2).mean()),
                     "ref_count_resolved": len(ages)})
    out = pd.DataFrame(rows)
    out.to_parquet(EXP10 / "ref_age.parquet")
    print(f"saved {len(out)} -> ref_age.parquet  (with stats: {out['ref_age_mean'].notna().sum()})")


if __name__ == "__main__":
    main()
