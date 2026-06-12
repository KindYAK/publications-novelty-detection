#!/usr/bin/env python3
"""exp010 — citation TRAJECTORY SHAPES as an alternative outcome to citation counts.

From OpenAlex counts_by_year (last-10-years window — analyses respect it):

Shape features per paper (papers 2014-2021, so the window covers years 2-3+ of life):
  peak_lag      years from publication to peak citation year
  late_share    fraction of (windowed) citations earned in the second half of the window
  still_rising  citations in last 2 observed years vs peak
Archetypes:
  SLEEPER    peak_lag >= 6 and weak early years      (delayed recognition)
  EVERGREEN  sustained: late_share ~ 0.4-0.6, high total
  FLASH      peak_lag <= 2 then decline (>60% drop from peak by window end)
  RISER      still at/near peak in the last observed year

Cross-checks (the payoff):
  1. Do TRAILBLAZERs (geometry taxonomy) age better than ME-TOOs? (late_share)
  2. Do our FORGOTTEN PIONEERS show late rises? (real sleeping-beauty validation)
  3. Do claims behave differently long-run: do overclaimers FLASH and humble
     pioneers SLEEP? ("rhetoric buys early citations, substance buys late ones")
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXP10 = Path(__file__).resolve().parent
E = EXP10.parent


def main():
    oa = pd.read_parquet(EXP10 / "openalex_counts.parquet")
    pio = pd.read_parquet(E / "exp007_interpretable/pioneer_scores.parquet")
    df = pio.merge(oa, on="paper_id", how="inner")
    print(f"papers with OpenAlex curves: {len(df)}")

    feats = []
    for _, r in df.iterrows():
        counts = {int(k): v for k, v in json.loads(r["counts"]).items()}
        y0 = int(r["year"])
        yrs = sorted(y for y in counts if y >= y0)
        if len(yrs) < 5 or sum(counts[y] for y in yrs) < 10:
            feats.append((np.nan,) * 4)
            continue
        tot = sum(counts[y] for y in yrs)
        peak = max(yrs, key=lambda y: counts[y])
        half = yrs[len(yrs) // 2]
        late = sum(counts[y] for y in yrs if y >= half) / tot
        last2 = np.mean([counts.get(y, 0) for y in yrs[-2:]])
        sustain = last2 / (counts[peak] + 1e-9)
        feats.append((peak - y0, late, sustain, tot))
    df[["peak_lag", "late_share", "sustain", "win_total"]] = pd.DataFrame(feats, index=df.index)

    sub = df[(df["year"] >= 2014) & (df["year"] <= 2021)].dropna(subset=["peak_lag"]).copy()
    print(f"analyzable (2014-2021, >=10 windowed cits): {len(sub)}")

    def arch(r):
        if r["peak_lag"] >= 6 and r["late_share"] >= 0.6:
            return "SLEEPER"
        if r["peak_lag"] <= 2 and r["sustain"] <= 0.4:
            return "FLASH"
        if r["sustain"] >= 0.75:
            return "RISER"
        return "EVERGREEN"
    sub["arch"] = sub.apply(arch, axis=1)
    print("\narchetypes:", dict(sub["arch"].value_counts()))

    print("\n=== 1. Taxonomy vs aging (papers 2014-2018, window covers maturity) ===")
    t = sub[(sub["year"] <= 2018)].dropna(subset=["pioneer_pct", "pre_pct"])
    quads = {"TRAILBLAZER": (t.pioneer_pct >= 70) & (t.pre_pct >= 70),
             "EARLY ADOPTER": (t.pioneer_pct >= 70) & (t.pre_pct <= 30),
             "ISOLATE": (t.pioneer_pct <= 30) & (t.pre_pct >= 70),
             "ME-TOO": (t.pioneer_pct <= 30) & (t.pre_pct <= 30)}
    for name, m in quads.items():
        g = t[m]
        if len(g) < 15:
            continue
        print(f"  {name:14s} n={len(g):3d}  late_share={g.late_share.median():.2f}  "
              f"sustain={g.sustain.median():.2f}  sleepers={100*(g.arch=='SLEEPER').mean():.0f}%  "
              f"flash={100*(g.arch=='FLASH').mean():.0f}%")

    print("\n=== 2. Forgotten pioneers: do they rise late? ===")
    try:
        fp = pd.read_parquet(E / "exp008_field_dynamics/forgotten_pioneers.parquet")
        fpm = sub["paper_id"].isin(fp["paper_id"])
        rest = sub[~fpm & (sub["year"] <= 2018)]
        mine = sub[fpm]
        if len(mine) >= 8:
            print(f"  forgotten pioneers (n={len(mine)}): late_share={mine.late_share.median():.2f}, "
                  f"peak_lag={mine.peak_lag.median():.1f}y, sleepers={100*(mine.arch=='SLEEPER').mean():.0f}%")
            print(f"  rest (n={len(rest)}):               late_share={rest.late_share.median():.2f}, "
                  f"peak_lag={rest.peak_lag.median():.1f}y, sleepers={100*(rest.arch=='SLEEPER').mean():.0f}%")
        else:
            print(f"  only {len(mine)} forgotten pioneers have curves (>=10 windowed cits is a high bar for them)")
            relax = df[df["paper_id"].isin(fp["paper_id"])].dropna(subset=["late_share"])
            print(f"  relaxed view n={len(relax)}: late_share={relax.late_share.median():.2f}")
    except FileNotFoundError:
        pass

    print("\n=== 3. Rhetoric and aging: claims buy early, substance buys late? ===")
    cl = pd.read_parquet(E / "exp009_stack/claims.parquet")[["paper_id", "claim_strength"]]
    s2 = sub.merge(cl, on="paper_id", how="inner").dropna(subset=["claim_strength"])
    s2["claim_pct"] = s2.groupby("year")["claim_strength"].rank(pct=True)
    s2["meas_pct"] = s2.groupby("year")["pre_pct"].rank(pct=True)
    for nm, m in [("loud  (claim>=70pct)", s2.claim_pct >= 0.7),
                  ("quiet (claim<=30pct)", s2.claim_pct <= 0.3)]:
        g = s2[m]
        print(f"  {nm} n={len(g):3d}: late_share={g.late_share.median():.2f}  "
              f"sustain={g.sustain.median():.2f}  flash={100*(g.arch=='FLASH').mean():.0f}%  "
              f"sleepers={100*(g.arch=='SLEEPER').mean():.0f}%")
    r1, _ = spearmanr(s2["claim_strength"], s2["late_share"])
    r2, _ = spearmanr(s2["pre_pct"], s2["late_share"])
    print(f"  r(claim_strength, late_share) = {r1:+.3f}   r(measured novelty, late_share) = {r2:+.3f}")

    print("\n=== Top SLEEPERS (2014-2018, late risers) ===")
    sl = sub[(sub.arch == "SLEEPER") & (sub.year <= 2018)].nlargest(8, "win_total")
    for _, r in sl.iterrows():
        print(f"  [{int(r['year'])}] peak+{int(r['peak_lag'])}y late={r['late_share']:.2f}  "
              f"{r['title'][:58]} ({int(r['win_total'])} windowed cits)")

    sub.to_parquet(EXP10 / "trajectories.parquet")
    print(f"\nsaved {EXP10/'trajectories.parquet'}")


if __name__ == "__main__":
    main()
