#!/usr/bin/env python3
"""Build a CLEAN blind re-labeling pool: high-impact papers NOT in any gold bucket that the method
scores most/least as originators — restricted to mature (2015-2022), CS-primary, non-survey papers
(removes the survey / too-recent / cross-listed-physics pollution)."""
import json
import re
from pathlib import Path

import pandas as pd

from explore import load_corpus, load_gold

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data/processed/v3/dataset_v3.parquet"
SURVEY = re.compile(r"survey|overview|review|proceedings|workshop|tutorial|benchmark|competition|challenge|: a ", re.I)
THR = 0.77


def main():
    df = load_corpus()
    earth, popd, under = load_gold()
    meta = pd.read_parquet(DATA, columns=["arxiv_id", "title", "year", "categories"])
    meta["arxiv_id"] = meta["arxiv_id"].astype(str)
    meta["prim"] = meta["categories"].map(lambda c: c[0] if len(c) else "")
    tmap = dict(zip(meta["arxiv_id"], meta["title"]))
    pmap = dict(zip(meta["arxiv_id"], meta["prim"]))
    gold = {a for a in (set(earth) | set(popd) | set(under)) if a}
    df["cls_gold_any"] = df["aidn"].isin(gold)
    df["title"] = df["aidn"].map(tmap)
    df["prim"] = df["aidn"].map(pmap)
    df["orig"] = df["r_after_density"]

    pool = df[(df["cit"] >= 0.90) & (~df["cls_gold_any"]) & df["yr"].between(2015, 2022)
              & df["title"].notna() & (df["prim"] == df["topic"])]
    pool = pool[(pool["title"].str.len() > 10) & (~pool["title"].str.contains(SURVEY, na=False))]

    guess, payload = {}, {}
    for t in ["cs.CL", "cs.CV", "cs.LG", "cs.AI"]:
        s = pool[pool["topic"] == t]
        hi_o = s.sort_values("orig", ascending=False).head(12)
        lo_o = s.sort_values("orig", ascending=True).head(12)
        for a in hi_o["aidn"]:
            guess[a] = "earth"
        for a in lo_o["aidn"]:
            guess.setdefault(a, "popular")
        items = {}
        for a, y, ti in list(zip(hi_o["aidn"], hi_o["yr"], hi_o["title"])) + \
                        list(zip(lo_o["aidn"], lo_o["yr"], lo_o["title"])):
            items[a] = (int(y), ti)
        order = sorted(items.items(), key=lambda kv: hash(kv[0]) % 100000)
        payload[t] = [{"n": i + 1, "id": a, "year": items[a][0], "title": items[a][1][:90]}
                      for i, (a, _) in enumerate(order)]
    json.dump({"payload": payload, "guess": guess}, open(HERE / "relabel_blind.json", "w"), indent=2)
    for t, items in payload.items():
        print(f"\n##### {t} ({len(items)}) #####")
        for it in items:
            print(f"{it['n']:2d}. ({it['year']}) {it['title']}")


if __name__ == "__main__":
    main()
