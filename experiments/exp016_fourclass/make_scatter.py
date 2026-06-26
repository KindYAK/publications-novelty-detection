#!/usr/bin/env python3
"""Build scatter_2x2.parquet: a background sample + the gold buckets on the two axes of the method
(x = originator percentile, y = impact percentile), for the report's 'field map' figure."""
from pathlib import Path
import numpy as np
import pandas as pd
from explore import load_corpus, load_gold

HERE = Path(__file__).resolve().parent
FORGOTTEN = ["2009.06857", "2005.09167", "2008.00312", "1607.00279"]


def main():
    df = load_corpus().drop_duplicates("aidn")
    earth, popd, under = load_gold()
    inc = set(df["aidn"])
    me = {a for a in earth if a in inc}; mp = {a for a in popd if a in inc}
    df["x"] = df["r_after_density"]      # originator percentile
    df["y"] = df["cit"]                  # impact percentile
    df = df.dropna(subset=["x", "y"])
    rng = np.random.RandomState(0)
    bg = df.sample(min(3500, len(df)), random_state=0)[["x", "y"]].assign(cls="background")
    out = [bg]
    for ids, name in [(me, "earth_quaker"), (mp, "popular_derivative"),
                      (set(FORGOTTEN) & inc, "forgotten")]:
        s = df[df["aidn"].isin(ids)][["x", "y"]].assign(cls=name)
        out.append(s)
    res = pd.concat(out, ignore_index=True)
    res.to_parquet(HERE / "scatter_2x2.parquet")
    print("saved scatter_2x2.parquet", res["cls"].value_counts().to_dict())


if __name__ == "__main__":
    main()
