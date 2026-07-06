#!/usr/bin/env python3
"""Precompute the static data for the GitHub Pages explorer.

The method ran on ALL ~442K arXiv papers, but a static page can't ship 442K rows (~100 MB) — so we ship a
CURATED SAMPLE: the top papers per topic per class (by originatorness) PLUS every one of our hand-curated
"gold" picks. One row per paper, with the list of topics it's in, the method's 4-class label, and our gold
label (if any) so you can filter to "what WE consider hits". The page does client-side filter + sort."""
import json
from pathlib import Path
import numpy as np
from allcorpus_index import AllCorpusIndex, TOPICS, CLASSES
from explore import load_gold, norm

HERE = Path(__file__).resolve().parent
SITE = HERE / "site"
ORD_PER_TOPIC = 300            # ordinary is the boring mass — keep a per-topic sample, by originatorness
GOLDS = ["EARTH-QUAKER", "POPULAR-DERIV", "UNDERRATED", "FORGOTTEN"]   # our hand labels (★)
FORGOTTEN_GOLD = ["2009.06857", "2005.09167", "2008.00312", "1607.00279"]


def num(v, nd=2):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), nd)


def main():
    ix = AllCorpusIndex()
    earth, popd, under = load_gold()
    gold_map = {}
    for a in under:
        gold_map[a] = "UNDERRATED"
    for a in popd:
        gold_map[a] = "POPULAR-DERIV"
    for a in FORGOTTEN_GOLD:
        gold_map[norm(a)] = "FORGOTTEN"
    for a in earth:
        gold_map[a] = "EARTH-QUAKER"          # expert earth-quakers win ties
    norm_ids = np.array([norm(a) for a in ix.ids])

    intopic = np.zeros(len(ix.ids), bool)
    for t in TOPICS:
        intopic |= ix.topics[t]
    # ship ALL notable papers in the 10 topics (earth/forgotten/popular), a per-topic SAMPLE of the ordinary
    # mass (by originatorness), and EVERY gold pick — never dropped.
    selected = set(np.where(intopic & (ix.cls != "ordinary"))[0].tolist())
    for t in TOPICS:
        idx = np.where(ix.topics[t] & (ix.cls == "ordinary"))[0]
        idx = idx[np.argsort(-np.nan_to_num(ix.orig[idx], nan=-1))][:ORD_PER_TOPIC]
        selected.update(idx.tolist())
    selected.update(j for j in range(len(ix.ids)) if norm_ids[j] in gold_map)

    rows = []
    for j in sorted(selected):
        yr = num(ix.year[j], 0)
        rows.append({
            "id": str(ix.ids[j]), "title": str(ix.title[j]),
            "year": int(yr) if yr is not None else None, "field": str(ix.field[j]),
            "cls": str(ix.cls[j]), "gold": gold_map.get(norm_ids[j]),
            "topics": [t for t in TOPICS if ix.topics[t][j]],
            "orig": num(ix.orig[j]), "o2": num(ix.orig2[j]), "fm": num(ix.fm[j]),
            "lead": num(ix.lead_y[j], 1), "wake": num(ix.wake[j]),
            "impact": num(ix.impact[j]), "pnov": num(ix.prior_nov[j]),
            "fafter": num(ix.frac_after[j]), "early": num(ix.earliness[j]),
        })
    SITE.mkdir(exist_ok=True)
    payload = {"topics": TOPICS, "classes": CLASSES, "golds": GOLDS, "total": int(len(ix.ids)), "rows": rows}
    (SITE / "pages_data.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    mb = (SITE / "pages_data.json").stat().st_size / 1e6
    gc = {g: sum(r["gold"] == g for r in rows) for g in GOLDS}
    cc = {c: sum(r["cls"] == c for r in rows) for c in CLASSES}
    print(f"wrote site/pages_data.json: {len(rows)} rows ({mb:.2f} MB) — sample of {len(ix.ids):,}")
    print("  by method class:", cc)
    print("  by gold label:  ", gc, "| total gold rows:", sum(gc.values()))


if __name__ == "__main__":
    main()
