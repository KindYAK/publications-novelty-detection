#!/usr/bin/env python3
"""Filter the forgotten-pioneer candidates to GENUINE anticipations: published well before the
earth-quaker (>=3y gap, removing same-wave / versioned-successor artifacts like SAM->SAM2) and
still very similar + uncited. Post-processes forgotten.parquet (no re-embedding)."""
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
E = HERE.parent


def norm(a):
    return re.sub(r"v\d+$", "", str(a).strip())


fr = pd.read_parquet(HERE / "forgotten.parquet")
dv = pd.read_parquet(E.parent / "data/processed/v3/dataset_v3.parquet")[["arxiv_id", "year"]]
y = dict(zip(dv["arxiv_id"].map(norm), pd.to_numeric(dv["year"], errors="coerce")))
fr["eq_year"] = fr["eq"].map(y)
fr["gap"] = fr["eq_year"] - fr["ant_year"]

for gap_min, sim_min in [(2, 0.68), (3, 0.68), (4, 0.70)]:
    g = fr[(fr["sim"] >= sim_min) & (fr["gap"] >= gap_min)].drop_duplicates(["eq", "ant"])
    print(f"gap>={gap_min}y, sim>={sim_min}: {len(g)} pairs, "
          f"{g['eq'].nunique()} earth-quakers, {g['ant'].nunique()} unique forgotten pioneers")

g = fr[(fr["sim"] >= 0.68) & (fr["gap"] >= 3)].drop_duplicates(["eq", "ant"]).sort_values("sim", ascending=False)
print(f"\nGENUINE forgotten pioneers (>=3y before a famous earth-quaker, sim>=0.68, low cit):\n")
for _, r in g.head(22).iterrows():
    print(f"  sim {r['sim']:.2f}  {int(r['gap'])}y early | {int(r['ant_year'])} {int(r['ant_cit']):>4}cit "
          f"(p{r['ant_citpct']*100:.0f}) {r['ant_title']}")
    print(f"        ↳ {r['eq_title']} ({int(r['eq_cit'])}cit)")
