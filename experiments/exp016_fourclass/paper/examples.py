#!/usr/bin/env python3
"""The worked example in Section 6.1: axis and impact percentiles for recognisable papers.

The paper is otherwise all aggregates, and a reader has no way to feel what a percentile of 0.99
against one of 0.20 actually means. This regenerates the handful of named papers quoted in the text,
including the two that the axis gets wrong, so the example cannot drift from the data.

Writes examples.json.
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
sys.path.insert(0, str(EXP16))
from explore import load_corpus, load_gold, norm  # noqa: E402

# chosen for recognisability across the two classes, plus the two misses
PAPERS = {"1706.03762": "Attention Is All You Need", "1810.04805": "BERT",
          "2005.14165": "GPT-3", "1912.01703": "PyTorch", "1606.01540": "OpenAI Gym",
          "1801.04381": "MobileNetV2", "1603.02754": "XGBoost", "1905.11946": "EfficientNet",
          "1910.01108": "DistilBERT", "1909.11942": "ALBERT"}


def main():
    corp = load_corpus().drop_duplicates("aidn").set_index("aidn")
    earth, popd, _ = load_gold()
    E, D = set(earth), set(popd)
    out = {}
    for aid, name in PAPERS.items():
        if aid not in corp.index:
            print(f"  missing from the corpus: {name}")
            continue
        r = corp.loc[aid]
        out[name] = {"arxiv_id": aid, "year": int(r["yr"]),
                     "axis": round(float(r["r_after_density"]), 2),
                     "impact": round(float(r["cit"]), 3),
                     "citations": int(r["citation_count"]),
                     "nomination": "originator" if aid in E else
                                   "derivative" if aid in D else "not nominated"}
    (HERE / "examples.json").write_text(json.dumps(out, indent=1))
    print(pd.DataFrame(out).T.to_string())


if __name__ == "__main__":
    main()
