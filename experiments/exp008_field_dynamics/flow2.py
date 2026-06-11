#!/usr/bin/env python3
"""exp008 v2 — cluster-level semantic flow: LEAD TIME IN YEARS.

The per-paper flow field (flow.py) was too noisy. v2 estimates velocity per
TOPIC CLUSTER (KMeans k=40), which is stable, and produces an interpretable
quantity: how many YEARS ahead of (or behind) its own cluster's trajectory a
paper sits.

  For cluster c, from papers published BEFORE year y:
      OLS trajectory  e(t) = a_c + v_c * t      (v_c = cluster velocity, D-dim)
  For paper i in cluster c, year y:
      lead_years(i) = ((e_i - (a_c + v_c y)) . v_c) / ||v_c||^2
  i.e. signed projection onto the flow axis, in YEARS.

Validation:
  - within-year r vs citations (prospective predictive power)
  - golden set lead times ("GloVe sat X years ahead of its cluster")
  - CALIBRATION: for high-lead papers, when does the cluster trajectory
    actually pass closest to them (retrospective arrival)? Does prospective
    lead ~ realized arrival delay?
  - agreement with the retrospective pioneer score (frac_after)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans

EXP7 = Path(__file__).resolve().parent.parent / "exp007_interpretable"
EXP8 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP7))
sys.path.insert(0, str(EXP8))

from temporal_profiles import GOLDEN  # noqa: E402
from flow import load_embeddings, within_year, cohort_pct  # noqa: E402

KC = 40
MIN_PRIOR = 30


def main():
    pe, pids, years, meta = load_embeddings()
    N = len(pids)
    cl = KMeans(n_clusters=KC, random_state=0, n_init=4).fit_predict(pe)
    out = meta.copy()
    out["cluster"] = cl

    lead = np.full(N, np.nan)
    resid_dist = np.full(N, np.nan)
    for c in range(KC):
        cm = cl == c
        for y in sorted(set(years[cm].tolist())):
            hist = cm & (years < y)
            if hist.sum() < MIN_PRIOR:
                continue
            t = years[hist].astype(np.float64)
            if t.std() < 1.0:
                continue
            E = pe[hist].astype(np.float64)
            tc = t - t.mean()
            v = (E * tc[:, None]).sum(axis=0) / (tc ** 2).sum()       # velocity (per year)
            a = E.mean(axis=0)                                        # centroid at t.mean()
            v2 = float(v @ v)
            if v2 < 1e-12:
                continue
            cur = cm & (years == y)
            d = pe[cur].astype(np.float64) - (a + v * (y - t.mean())) # offset from predicted position
            proj = (d @ v) / v2                                       # in YEARS along flow axis
            lead[cur] = proj
            resid_dist[cur] = np.linalg.norm(d - np.outer(proj, v), axis=1)

    out["lead_years"] = lead
    out["cross_flow_dist"] = resid_dist
    out["lead_pct"] = cohort_pct(lead, years)

    print("=== Cluster-flow lead time ===")
    print(f"  papers scored: {np.isfinite(lead).sum()} / {N}")
    print(f"  lead_years distribution: p10={np.nanpercentile(lead,10):+.2f}  median={np.nanmedian(lead):+.2f}  "
          f"p90={np.nanpercentile(lead,90):+.2f}")
    for c_ in ["lead_years", "cross_flow_dist"]:
        r, n = within_year(out, c_)
        print(f"  within-year r({c_}, log-cit) = {r:+.3f} (n={n})")

    # nonlinearity: maybe extreme leads are niche; check decile curve
    val = out[(out["year"] >= 2010) & (out["year"] <= 2021)].dropna(subset=["lead_years", "citation_count"])
    val = val.copy()
    val["dec"] = val.groupby("year")["lead_years"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    dec = val.groupby("dec")["citation_count"].median()
    print("  median citations by within-year lead decile (0=laggard, 9=most ahead):")
    print("   " + "  ".join(f"{int(d)}:{v:.0f}" for d, v in dec.items()))

    print("\n=== Golden set: lead times ===")
    for tier, frags in GOLDEN.items():
        for frag in frags:
            m = out["title"].str.contains(frag, case=False, na=False, regex=False)
            if m.any():
                r = out[m].iloc[0]
                lv = r["lead_years"]
                lv_s = f"{lv:+.2f}y" if np.isfinite(lv) else "  n/a"
                print(f"  [{tier.upper():4s}] lead={lv_s} ({r['lead_pct']:5.1f}pct)  "
                      f"{r['title'][:52]} ({int(r['year'])})")

    # agreement with retrospective pioneer score
    try:
        pio = pd.read_parquet(EXP7 / "pioneer_scores.parquet")[["paper_id", "frac_after", "pioneer_pct"]]
        mg = out.merge(pio, on="paper_id").dropna(subset=["lead_years", "frac_after"])
        rho, _ = spearmanr(mg["lead_years"], mg["frac_after"])
        print(f"\n  prospective lead vs retrospective pioneer (frac_after): rho={rho:+.2f} (n={len(mg)})")
    except FileNotFoundError:
        pass

    # ---------------- calibration: does predicted lead match realized arrival? ----------------
    # for papers with lead in bins, compute retrospective arrival: the year t* at which the
    # cluster's FULL trajectory (fit on all years) passes closest to the paper; delay = t* - y
    print("\n=== Calibration: prospective lead vs realized arrival delay ===")
    arrival = np.full(N, np.nan)
    for c in range(KC):
        cm = cl == c
        if cm.sum() < 150:
            continue
        t = years[cm].astype(np.float64)
        E = pe[cm].astype(np.float64)
        tc = t - t.mean()
        v = (E * tc[:, None]).sum(axis=0) / (tc ** 2).sum()
        a = E.mean(axis=0)
        v2 = float(v @ v)
        if v2 < 1e-12:
            continue
        idx = np.where(cm)[0]
        # closest-approach time of trajectory a + v(t - tmean) to each paper
        tstar = t.mean() + ((pe[idx].astype(np.float64) - a) @ v) / v2
        arrival[idx] = tstar - years[idx]          # realized delay in years
    ok = np.isfinite(lead) & np.isfinite(arrival)
    df = pd.DataFrame({"lead": lead[ok], "arr": arrival[ok]})
    df["bin"] = pd.cut(df["lead"], [-10, -2, -0.5, 0.5, 2, 10])
    print(df.groupby("bin", observed=True)["arr"].agg(["mean", "median", "count"]).round(2).to_string())
    rho, _ = spearmanr(df["lead"], df["arr"])
    print(f"  rank corr(prospective lead, realized delay) = {rho:+.2f}")

    # most-ahead papers, mature years
    print("\n=== Most ahead-of-their-cluster (2010-2019, lead >= p95) ===")
    span = out[(out["year"] >= 2010) & (out["year"] <= 2019)].dropna(subset=["lead_years"])
    for _, r in span.nlargest(10, "lead_years").iterrows():
        print(f"  +{r['lead_years']:.1f}y  {r['title'][:64]} ({int(r['year'])}, {int(r['citation_count'])}cit)")

    out.to_parquet(EXP8 / "flow2_lead.parquet")
    print(f"\nsaved {EXP8/'flow2_lead.parquet'}")


if __name__ == "__main__":
    main()
