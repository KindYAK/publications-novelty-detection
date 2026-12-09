#!/usr/bin/env python3
"""Fetch author lists for the nominated papers from the arXiv API.

The corpus parquet carries titles but not authors, and the citation-frame analysis needs the first
author's surname to find author-year in-text mentions. Writes frames_meta.json:
  aidn -> {title, surnames: [...], year, n_authors}
"""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
sys.path.insert(0, str(EXP16))
from explore import load_gold, norm  # noqa: E402

API = "https://export.arxiv.org/api/query"
BATCH = 60


def surname(name):
    """Last token of a Western name, minus suffixes; keeps particles like 'van den Oord'."""
    p = [x for x in re.split(r"\s+", name.strip()) if x and x not in {"Jr.", "Jr", "II", "III"}]
    if not p:
        return None
    s = p[-1]
    for i in range(len(p) - 1, 0, -1):          # glue lowercase particles: van, de, der, di, del
        if re.fullmatch(r"[a-z]{2,4}", p[i - 1]):
            s = p[i - 1] + " " + s
        else:
            break
    return s if re.search(r"[A-Za-z]{2}", s) else None


def main():
    earth, popd, under = load_gold()
    ids = sorted(set(list(earth) + list(popd) + list(under)))
    print(f"{len(ids)} nominated papers", flush=True)

    out = {}
    for s0 in range(0, len(ids), BATCH):
        blk = ids[s0:s0 + BATCH]
        q = urllib.parse.urlencode({"id_list": ",".join(blk), "max_results": len(blk)})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(f"{API}?{q}", timeout=90) as r:
                    xml = r.read().decode("utf-8", "replace")
                break
            except Exception as e:                                   # transient arXiv API failures
                print(f"  retry {attempt}: {e}", flush=True)
                time.sleep(5 * (attempt + 1))
        else:
            continue
        for ent in re.findall(r"<entry>(.*?)</entry>", xml, re.S):
            m = re.search(r"<id>https?://arxiv\.org/abs/([^<]+)</id>", ent)
            if not m:
                continue
            aid = norm(m.group(1))
            names = re.findall(r"<author>\s*<name>([^<]+)</name>", ent)
            ttl = re.sub(r"\s+", " ", (re.search(r"<title>(.*?)</title>", ent, re.S) or
                                       re.match("", "")).group(1)).strip()
            pub = re.search(r"<published>(\d{4})", ent)
            sn = [x for x in (surname(n) for n in names) if x]
            out[aid] = {"title": ttl, "surnames": sn, "n_authors": len(names),
                        "year": int(pub.group(1)) if pub else None}
        print(f"  {s0 + len(blk)}/{len(ids)} -> {len(out)} resolved", flush=True)
        time.sleep(3.5)                                              # arXiv API courtesy delay

    miss = [a for a in ids if a not in out]
    print(f"resolved {len(out)}/{len(ids)}, missing: {miss}")
    if not out:
        raise SystemExit("nothing was fetched from the arXiv API; frames_meta.json is left as it is")
    (HERE / "frames_meta.json").write_text(json.dumps(out, indent=1))
    ex = pd.DataFrame([{"aidn": k, "first": v["surnames"][0] if v["surnames"] else None,
                        "n": v["n_authors"], "yr": v["year"], "title": v["title"][:60]}
                       for k, v in list(out.items())[:12]])
    print(ex.to_string(index=False))


if __name__ == "__main__":
    main()
