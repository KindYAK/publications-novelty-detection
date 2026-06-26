#!/usr/bin/env python3
"""Is lead_years more than the trivial 'most papers behind trend'? Test two real questions:
(1) WHERE DO ORIGINATORS LIVE? — do high-frac_after (citation-free originator) papers sit further ahead?
(2) DOES BEING AHEAD PAY? — lead_years vs within-year citation percentile / top-decile rate."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
S = pd.read_parquet(HERE.parent / "exp009_stack/stack_table.parquet",
                    columns=["paper_id", "year", "citation_count", "frac_after", "lead_years"])


def main():
    d = S.dropna(subset=["lead_years", "frac_after", "citation_count", "year"]).copy()
    # within-year citation percentile (method's impact axis)
    d["cit_pct"] = d.groupby("year")["citation_count"].rank(pct=True)
    d["orig_pct"] = d.groupby("year")["frac_after"].rank(pct=True)
    print(f"n={len(d)}  lead_years: median={d.lead_years.median():.2f}  "
          f"%ahead(>1y)={(d.lead_years > 1).mean()*100:.1f}  %behind={(d.lead_years < -1).mean()*100:.1f}")
    print(f"corr(lead_years, orig_pct)  = {d.lead_years.corr(d.orig_pct):+.3f}")
    print(f"corr(lead_years, cit_pct)   = {d.lead_years.corr(d.cit_pct):+.3f}")

    print("\n(1) WHERE ORIGINATORS LIVE — mean lead_years by originator(frac_after) decile:")
    d["od"] = (d.orig_pct * 10).clip(0, 9).astype(int)
    g = d.groupby("od").agg(lead=("lead_years", "mean"), ahead=("lead_years", lambda x: (x > 1).mean()*100), n=("lead_years", "size"))
    for od, r in g.iterrows():
        print(f"  orig-decile {od}: mean lead={r.lead:+.2f}y  %ahead={r.ahead:4.1f}  n={int(r.n)}")

    print("\n(2) DOES BEING AHEAD PAY — by lead_years bin: cit percentile + top-decile rate:")
    d["lb"] = pd.cut(d.lead_years, [-99, -4, -2, -1, 0, 1, 2, 99],
                     labels=["<-4", "-4..-2", "-2..-1", "-1..0", "0..1", "1..2", ">2"])
    g2 = d.groupby("lb", observed=True).agg(cit=("cit_pct", "mean"), top=("cit_pct", lambda x: (x >= 0.9).mean()*100), n=("cit_pct", "size"))
    for lb, r in g2.iterrows():
        print(f"  lead {lb:>7s}: mean cit_pct={r.cit:.2f}  top-10%rate={r.top:4.1f}  n={int(r.n)}")

    d[["year", "citation_count", "frac_after", "lead_years", "cit_pct", "orig_pct"]].to_parquet(HERE / "lead_view.parquet")
    print("\nsaved lead_view.parquet")


if __name__ == "__main__":
    main()
