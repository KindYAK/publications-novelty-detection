#!/usr/bin/env python3
"""Fetch what is needed to compute a disruption (CD) index for the nominated papers.

For each focal paper: resolve arXiv id -> Semantic Scholar -> DOI -> OpenAlex work, take its
reference list R(p), then page through its citers (OpenAlex returns each citer's own reference list
in the same call, which is what makes this affordable) and count

    n_i = citers of p that cite NONE of R(p)          (p eclipses its antecedents)
    n_j = citers of p that also cite at least L of R(p)  (p is cited alongside its antecedents)

We report DI_nok = (n_i - n_j) / (n_i + n_j) for L = 1 and L = 5, i.e. the CD index computed on the
focal paper's own citers with the n_k term omitted. n_k requires the citers of every reference of p,
which is not affordable at this scale; omitting it rescales the index but leaves it rank-comparable,
which is all an AUC comparison needs. Citers are capped (CAP) and sampled by OpenAlex's default
ordering; the cap is recorded per paper so the truncation is visible.

Writes paper/cd_index.parquet.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
sys.path.insert(0, str(EXP16))
from explore import load_corpus, load_gold, norm  # noqa: E402

# Optional contact address for OpenAlex's "polite pool" (faster, more reliable responses).
# Set OPENALEX_MAILTO in the environment to your own address; nothing is sent when it is unset.
MAILTO = os.environ.get("OPENALEX_MAILTO", "").strip()
MAIL_Q = f"mailto={urllib.parse.quote(MAILTO)}" if MAILTO else ""
CAP_PAGES = 5          # 5 x 200 = up to 1000 citers per paper
OUT = HERE / "cd_index.parquet"


def get(url, headers=None, tries=5, pause=1.0):
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            if "429" in str(e):
                time.sleep(3 * (a + 1))
            else:
                time.sleep(pause * (a + 1))
    return None


def s2_doi(aid):
    d = get(f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{aid}"
            f"?fields=title,year,externalIds,citationCount")
    if not d:
        return None, None, None
    ext = d.get("externalIds") or {}
    return ext.get("DOI"), d.get("title"), d.get("year")


def oa_work(doi, aid):
    for cand in ([f"doi:{doi}"] if doi else []) + [f"doi:10.48550/arXiv.{aid}"]:
        d = get(f"https://api.openalex.org/works/{cand}?{MAIL_Q}")
        if d and d.get("id"):
            return d
    return None


def cd_for(work):
    """Return n_i, n_j(L=1), n_j(L=5), n_citers_seen, truncated."""
    wid = work["id"].split("/")[-1]
    refs = set(work.get("referenced_works") or [])
    ni = nj1 = nj5 = seen = 0
    cursor = "*"
    truncated = False
    for page in range(CAP_PAGES):
        u = (f"https://api.openalex.org/works?filter=cites:{wid}&per-page=200"
             f"&select=id,referenced_works&cursor={urllib.parse.quote(cursor)}&{MAIL_Q}")
        d = get(u)
        if not d or not d.get("results"):
            break
        for c in d["results"]:
            shared = len(refs & set(c.get("referenced_works") or []))
            seen += 1
            if shared == 0:
                ni += 1
            else:
                nj1 += 1
                if shared >= 5:
                    nj5 += 1
        cursor = (d.get("meta") or {}).get("next_cursor")
        if not cursor:
            break
        if page == CAP_PAGES - 1 and (d.get("meta") or {}).get("count", 0) > seen:
            truncated = True
    return ni, nj1, nj5, seen, truncated


def main():
    df = load_corpus().drop_duplicates("aidn").set_index("aidn")
    earth, popd, under = load_gold()
    inc = set(df.index)
    targets = [a for a in list(earth) + list(popd) + list(under) if a in inc]
    print(f"resolving {len(targets)} nominated papers", flush=True)

    done = {}
    if OUT.exists():
        done = {r.aidn: r for r in pd.read_parquet(OUT).itertuples(index=False)}
        print(f"  resuming: {len(done)} already fetched", flush=True)

    rows = []
    for i, aid in enumerate(targets):
        if aid in done:
            rows.append(done[aid]._asdict() if hasattr(done[aid], "_asdict") else dict(done[aid]))
            continue
        doi, title, year = s2_doi(aid)
        time.sleep(1.1)                       # Semantic Scholar is rate-limited
        w = oa_work(doi, aid)
        if not w:
            rows.append({"aidn": aid, "ok": False})
            print(f"  [{i+1}/{len(targets)}] {aid}: unresolved", flush=True)
            continue
        ni, nj1, nj5, seen, trunc = cd_for(w)
        di1 = (ni - nj1) / (ni + nj1) if ni + nj1 else np.nan
        di5 = (ni - nj5) / (ni + nj5) if ni + nj5 else np.nan
        rows.append({"aidn": aid, "ok": True, "oa_id": w["id"].split("/")[-1],
                     "title": (title or w.get("display_name") or "")[:120],
                     "year": w.get("publication_year"), "n_refs": len(w.get("referenced_works") or []),
                     "cited_by": w.get("cited_by_count"), "n_citers_seen": seen, "truncated": trunc,
                     "n_i": ni, "n_j1": nj1, "n_j5": nj5, "DI1_nok": di1, "DI5_nok": di5})
        if (i + 1) % 10 == 0 or i < 3:
            print(f"  [{i+1}/{len(targets)}] {aid} refs={len(w.get('referenced_works') or [])} "
                  f"citers={seen} DI1={di1:.3f}", flush=True)
            pd.DataFrame(rows).to_parquet(OUT)
    D = pd.DataFrame(rows)
    D.to_parquet(OUT)
    ok = D["ok"].fillna(False)
    print(f"\nresolved {ok.sum()}/{len(D)}; with references {int((D.get('n_refs', 0) > 0).sum())}; "
          f"truncated citer lists {int(D.get('truncated', pd.Series(dtype=bool)).fillna(False).sum())}")
    print(D.loc[ok, ["DI1_nok", "DI5_nok", "n_refs", "cited_by"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
