#!/usr/bin/env python3
"""exp016 step 5 — dig for GENUINE forgotten pioneers: low-citation papers with high originator
that PREFIGURE a later famous (high-cited) paper. For each candidate, find its most similar paper
published >=2y LATER in the top-5% cited (its 'famous look-alike'), with a real time gap. Emits a
shortlist for blind agent verification (false-friend / same-wave filtering)."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from explore import load_corpus

HERE = Path(__file__).resolve().parent
EMB = HERE.parent / "exp005_summary_anomaly/embeddings"
META = HERE.parent / "exp011_arxiv_seismo"
DATA = HERE.parent.parent / "data/processed/v3/dataset_v3.parquet"
FILES = {"cs.CL": "cs_CL", "cs.CV": "cs_CV", "cs.LG": "cs_LG", "cs.AI": "cs_AI"}


def main():
    df = load_corpus().set_index("aidn")
    tt = pd.read_parquet(DATA, columns=["arxiv_id", "title"])
    tmap = dict(zip(tt["arxiv_id"].astype(str), tt["title"]))
    SURVEY = re.compile(r"survey|overview|review|proceedings|workshop|tutorial|benchmark", re.I)
    out = {}
    for topic, cat in FILES.items():
        E = np.load(sorted(EMB.glob(f"exp011_{cat}_n*.npy"))[0]).astype(np.float32)
        E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
        meta = pd.read_parquet(META / f"meta_{cat}.parquet")
        yr = pd.to_datetime(meta["published"], errors="coerce", utc=True).dt.year.values.astype(float)
        cit = pd.to_numeric(meta["citation_count"], errors="coerce").fillna(0).values
        aid = meta["arxiv_id"].astype(str).map(lambda a: re.sub(r"v\d+$", "", a)).values
        idx_of = {a: i for i, a in enumerate(aid)}
        citpct = pd.Series(cit).groupby(pd.Series(yr)).rank(pct=True).values

        # candidate filter from structural df: low impact, high originator, sparse-before, early
        cand = df[(df["topic"] == topic)].copy()
        cand = cand[(cand["cit"] <= 0.35) & (cand["r_after_density"] >= 0.92)
                    & (cand["r_frac_after"] >= 0.80) & (cand["yr"].between(2014, 2020))]
        cand["title"] = [tmap.get(a, "") for a in cand.index]
        cand = cand[(cand["title"].str.len() > 8) & (~cand["title"].str.contains(SURVEY, na=False))]
        cand = cand.sort_values(["r_after_density", "r_frac_after"], ascending=False).head(50)

        rows = []
        for a, r in cand.iterrows():
            if a not in idx_of:
                continue
            qi = idx_of[a]; y0 = yr[qi]
            sims = E[qi] @ E.T
            sims[qi] = -1
            # famous look-alikes: >=2y later, top-5% cited in their year
            mask = (yr >= y0 + 2) & (citpct >= 0.95)
            if mask.sum() == 0:
                continue
            cand_sims = np.where(mask, sims, -1)
            top = np.argpartition(cand_sims, -3)[-3:]
            top = top[np.argsort(-cand_sims[top])]
            looks = [{"id": aid[j], "year": int(yr[j]), "cit": int(cit[j]),
                      "sim": round(float(sims[j]), 3), "title": tmap.get(aid[j], "")[:75]}
                     for j in top if cand_sims[j] > 0.55 and not SURVEY.search(tmap.get(aid[j], ""))]
            if not looks:
                continue
            rows.append({"id": a, "year": int(r["yr"]), "cit": int(r["citation_count"]),
                         "citpct": round(float(r["cit"]), 2), "orig_pct": round(float(r["r_after_density"]), 2),
                         "title": r["title"][:90], "best_sim": looks[0]["sim"],
                         "gap": looks[0]["year"] - int(r["yr"]), "lookalikes": looks})
        rows = sorted(rows, key=lambda x: -x["best_sim"])[:12]
        out[topic] = rows
        print(f"  {topic}: {len(rows)} candidates with a later famous look-alike (sim>0.55, gap>=2y)")
        del E

    (HERE / "candidates_forgotten.json").write_text(json.dumps(out, indent=2))
    print("\nsaved candidates_forgotten.json. Top by similarity per topic:")
    for topic, rows in out.items():
        print(f"\n[{topic}]")
        for r in rows[:4]:
            la = r["lookalikes"][0]
            print(f"  {r['year']} ({r['cit']}cit, p{int(r['citpct']*100)}) {r['title'][:60]}")
            print(f"     ~{la['sim']} -> {la['year']} ({la['cit']}cit) {la['title'][:55]}  [{r['gap']}y gap]")


if __name__ == "__main__":
    main()
