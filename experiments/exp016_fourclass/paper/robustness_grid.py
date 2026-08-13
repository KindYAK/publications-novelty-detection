#!/usr/bin/env python3
"""Reviewer robustness: is after-density an artefact of its three fixed hyperparameters, and can it
be computed prospectively rather than only in hindsight?

The paper's originator axis fixes m=20 neighbours, a 15,000-paper random anchor set, and a single
random seed, by fiat.  Two objections follow.

TASK A - hyperparameter grid.  Recompute the headline contrast (expert earthquake vs popular
derivative among top-decile-cited papers) over the full cross-product of
    m      in {5, 10, 20, 40, 80}
    anchor in {5000, 15000, 50000}
    seed   in {0, 1, 2}
Everything else is the main pipeline of pioneer_v3.py: L2-normalised text-embedding-3-small
abstracts, mean cosine to the m nearest anchors published strictly after the focal paper, ranked to
a within-field-year percentile over the whole field, evaluated on cit >= 0.90.

TASK B - the prospective (truncated) variant.  The published measure looks at the entire future of
the corpus, so it can only ever be computed in hindsight.  Define

    after_density_W(p) = mean cosine to the m=20 nearest anchors q with 0 < (t_q - t_p) <= W years

for W in {1, 2, 3, 5}.  The raw quantity is computable at t_p + W; the percentile needs the rest of
the focal paper's field-year cohort to have reached t + W too, so in practice the measurement is
available at (end of publication year) + W.  Nothing published after t_p + W enters the score: the
anchor set is a uniform sample of the field, and conditioning it on the window is the same as
sampling uniformly from the papers that existed inside the window.  Focal papers are restricted to
those whose whole window falls inside the corpus (corpus ends 2026-03-12); the within-field-year
percentile is then taken over the eligible population.  Each W is compared to the untruncated
measure on the *same* surviving papers by paired bootstrap, because the surviving sample is not the
full 140 and the classes are not balanced across years.

Similarity is computed on GPU; the implementation is checked against the stored after_density column
of pioneer_cs_*_v3.parquet before anything else runs.

Writes robustness_grid.json (+ robustness_grid.parquet with the per-paper values).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
EXP11 = EXP16.parent / "exp011_arxiv_seismo"
EXP5 = EXP16.parent / "exp005_summary_anomaly"
sys.path.insert(0, str(EXP16))
from explore import load_corpus, load_gold, norm  # noqa: E402

CATS = {"cs.CL": "cs_CL", "cs.CV": "cs_CV", "cs.LG": "cs_LG", "cs.AI": "cs_AI"}
ANCHORS = [5000, 15000, 50000]
SEEDS = [0, 1, 2]
M_GRID = [5, 10, 20, 40, 80]
WINDOWS = [1, 2, 3, 5]
KMAX = max(M_GRID)
M_MAIN, A_MAIN, S_MAIN = 20, 15000, 0        # the paper's published setting
HI = 0.90
B = 4000
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NEG = -1e4


# ---------------------------------------------------------------- inference helpers (as in the
# ablation script: 4000 percentile-bootstrap replicates, one-sided paired p)
def boot(y, s, seed=0, b=B):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s, float)
    d = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], s[i]))
    lo, up = np.percentile(d, [2.5, 97.5])
    return round(float(roc_auc_score(y, s)), 3), round(float(lo), 3), round(float(up), 3)


def paired(y, a, b_, seed=1, b=B):
    rng = np.random.default_rng(seed)
    y, a, b_ = np.asarray(y), np.asarray(a, float), np.asarray(b_, float)
    d = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b_[i]))
    d = np.array(d)
    lo, up = np.percentile(d, [2.5, 97.5])
    return (round(float(roc_auc_score(y, a) - roc_auc_score(y, b_)), 3),
            round(float(lo), 3), round(float(up), 3), round(float((d <= 0).mean()), 4))


# ---------------------------------------------------------------- the estimator
def field_values(E, day, corpus_end_day):
    """All grid variants for one field.  Returns {colname: float32 array of raw densities}
    and {colname: int32 array of in-window anchor counts} for the truncated variants."""
    N = len(E)
    Eg = torch.from_numpy(E).to(DEV)
    dayg = torch.from_numpy(day.astype(np.int32)).to(DEV)
    out, cnts = {}, {}
    for A in ANCHORS:
        for seed in SEEDS:
            a_n = min(A, N)
            anc = np.random.default_rng(seed).choice(N, a_n, replace=False)
            ai = torch.from_numpy(anc).to(DEV)
            Ea, ancday = Eg[ai], dayg[ai]
            names = {"full": None} | {f"w{W}": int(round(W * 365.25)) for W in WINDOWS}
            buf = {f"AD_a{A}_s{seed}_m{m}": np.full(N, np.nan, np.float32) for m in M_GRID}
            for w in WINDOWS:
                buf[f"ADw{w}_a{A}_s{seed}_m{M_MAIN}"] = np.full(N, np.nan, np.float32)
                cnts[f"nw{w}_a{A}_s{seed}"] = np.zeros(N, np.int32)
            bs = int(min(8192, max(512, 1.2e8 // a_n)))
            for i in range(0, N, bs):
                j = min(i + bs, N)
                S = Eg[i:j] @ Ea.T                                   # (b, a_n)
                dd = ancday[None, :] - dayg[i:j, None]               # int32 lag in days
                for nm, wd in names.items():
                    mask = (dd > 0) if wd is None else ((dd > 0) & (dd <= wd))
                    cnt = mask.sum(1)
                    tv = torch.where(mask, S, torch.tensor(NEG, device=DEV)).topk(
                        min(KMAX, a_n), dim=1).values
                    cs = tv.cumsum(1)
                    ms = M_GRID if nm == "full" else [M_MAIN]
                    for m in ms:
                        if m > a_n:
                            continue
                        v = cs[:, m - 1] / m
                        v = torch.where(cnt >= m, v, torch.tensor(float("nan"), device=DEV))
                        key = (f"AD_a{A}_s{seed}_m{m}" if nm == "full"
                               else f"AD{nm}_a{A}_s{seed}_m{m}")
                        buf[key][i:j] = v.float().cpu().numpy()
                    if nm != "full":
                        cnts[f"n{nm}_a{A}_s{seed}"][i:j] = cnt.cpu().numpy()
                    del mask, cnt, tv, cs
                del S, dd
            out.update(buf)
            del Ea, ancday, ai
            torch.cuda.empty_cache()
            print(f"    anchors={A} seed={seed} done", flush=True)
    # a truncated window is only observable if the whole window fits inside the corpus
    for w in WINDOWS:
        bad = day + int(round(w * 365.25)) > corpus_end_day
        for A in ANCHORS:
            for seed in SEEDS:
                out[f"ADw{w}_a{A}_s{seed}_m{M_MAIN}"][bad] = np.nan
    del Eg, dayg
    torch.cuda.empty_cache()
    return out, cnts


def neighbourhood_summary(cells):
    """m and anchor size are not independent knobs: what the estimator really fixes is the
    neighbourhood FRACTION m/anchor, i.e. which quantile of the field the top-m cosine reaches."""
    df = pd.DataFrame(cells)
    df["frac_pct"] = 100 * df["m"] / df["anchor"]
    t = (df.groupby(["anchor", "m"])
           .agg(auc_mean=("auc", "mean"), auc_sd_over_seeds=("auc", "std")).reset_index())
    t["neighbourhood_fraction_pct"] = 100 * t["m"] / t["anchor"]
    t = t.sort_values("neighbourhood_fraction_pct").round(4)
    return {
        "spearman_auc_vs_neighbourhood_fraction": round(float(
            df[["auc", "frac_pct"]].corr(method="spearman").iloc[0, 1]), 3),
        "spearman_auc_vs_m": round(float(df[["auc", "m"]].corr(method="spearman").iloc[0, 1]), 3),
        "spearman_auc_vs_anchor": round(float(
            df[["auc", "anchor"]].corr(method="spearman").iloc[0, 1]), 3),
        "mean_auc_by_anchor": df.groupby("anchor")["auc"].mean().round(3).to_dict(),
        "mean_auc_by_m": df.groupby("m")["auc"].mean().round(3).to_dict(),
        "max_sd_over_seeds": round(float(
            df.groupby(["anchor", "m"])["auc"].std().max()), 4),
        "median_sd_over_seeds": round(float(
            df.groupby(["anchor", "m"])["auc"].std().median()), 4),
        "by_neighbourhood_fraction": t.to_dict("records"),
    }


def main():
    t00 = time.time()
    res = {"config": {"anchors": ANCHORS, "seeds": SEEDS, "m_grid": M_GRID, "windows_years": WINDOWS,
                      "cit_threshold": HI, "bootstrap_reps": B, "device": DEV,
                      "published_setting": {"m": M_MAIN, "anchor": A_MAIN, "seed": S_MAIN}}}

    # ---------------- corpus end date (the truncation horizon) and per-field data
    ends = {}
    for cat in CATS.values():
        t = pd.to_datetime(pd.read_parquet(EXP11 / f"meta_{cat}.parquet")["published"],
                           errors="coerce", utc=True).dt.tz_localize(None)
        ends[cat] = t.max()
    corpus_end = max(ends.values())
    corpus_end_day = np.datetime64(corpus_end, "D").astype(np.int64)
    res["corpus_end"] = str(corpus_end)[:10]
    print(f"corpus ends {res['corpus_end']}", flush=True)

    # ---------------- labels
    corp = load_corpus().drop_duplicates("aidn").set_index("aidn")
    earth, popd, _ = load_gold()
    inc = set(corp.index)
    me = [a for a in earth if a in inc]
    mp = [a for a in popd if a in inc]
    need = set(me) | set(mp)

    rows, verify = [], {}
    for field, cat in CATS.items():
        t0 = time.time()
        meta = pd.read_parquet(EXP11 / f"meta_{cat}.parquet").reset_index(drop=True)
        E = np.load(sorted((EXP5 / "embeddings").glob(f"exp011_{cat}_n*.npy"))[0]).astype(np.float32)
        assert len(E) == len(meta), f"{cat}: {len(E)} embeddings vs {len(meta)} meta rows"
        nrm = np.linalg.norm(E, axis=1)
        E /= nrm[:, None] + 1e-9
        t = pd.to_datetime(meta["published"], errors="coerce", utc=True).dt.tz_localize(None)
        ok = t.notna().values
        E, meta, t = E[ok], meta[ok].reset_index(drop=True), t[ok].reset_index(drop=True)
        day = t.values.astype("datetime64[D]").astype(np.int64)
        yr = t.dt.year.values
        aidn = np.array([norm(a) for a in meta["arxiv_id"].astype(str)])
        print(f"\n{field}: N={len(E)}  norms[min={nrm.min():.4f} max={nrm.max():.4f}]", flush=True)

        vals, cnts = field_values(E, day, corpus_end_day)

        # implementation check against the paper's stored column (identical only where the stored
        # anchor draw was itself the first default_rng(seed) draw for that field)
        st = pd.read_parquet(EXP11 / f"pioneer_{cat}_v3.parquet")["after_density"].values[ok]
        mine = vals[f"AD_a{A_MAIN}_s{S_MAIN}_m{M_MAIN}"]
        g = ~np.isnan(st) & ~np.isnan(mine)
        verify[field] = {"n": int(len(E)), "n_emb_rows": int(len(E)),
                         "max_abs_diff_vs_stored": float(np.abs(st[g] - mine[g]).max()),
                         "pearson_vs_stored": round(float(np.corrcoef(st[g], mine[g])[0, 1]), 6),
                         "n_nan_stored": int(np.isnan(st).sum()),
                         "n_nan_recomputed": int(np.isnan(mine).sum())}
        print("   " + json.dumps(verify[field]), flush=True)

        # within-field-year percentile over the whole field, exactly as load_corpus does
        cols = list(vals)
        D = pd.DataFrame({k: vals[k] for k in cols})
        D["yr"] = yr
        R = D.groupby("yr")[cols].rank(pct=True)
        R.columns = ["r_" + c for c in cols]
        keep = np.isin(aidn, list(need))
        sub = pd.concat([pd.DataFrame({"aidn": aidn, "field": field, "yr": yr, "day": day}),
                         D[cols], R], axis=1)[keep]
        for w in WINDOWS:                                    # anchor counts inside the window
            sub[f"nw{w}"] = cnts[f"nw{w}_a{A_MAIN}_s{S_MAIN}"][keep]
        # window-eligibility bookkeeping over the whole field
        res.setdefault("eligible_fraction_of_field", {})[field] = {
            f"W{w}": round(float((day + int(round(w * 365.25)) <= corpus_end_day).mean()), 3)
            for w in WINDOWS}
        rows.append(sub)
        del vals, cnts, D, R, E
        print(f"   field done in {time.time() - t0:.0f}s", flush=True)

    res["verification"] = verify
    G = pd.concat(rows, ignore_index=True).drop_duplicates("aidn").set_index("aidn")
    G["y"] = np.where(G.index.isin(me), 1, 0)
    G["cit"] = corp.loc[G.index, "cit"].values
    G["r_stored"] = corp.loc[G.index, "r_after_density"].values
    G.to_parquet(HERE / "robustness_grid.parquet")
    hi = G[G["cit"] >= HI].copy()
    y = hi["y"].values
    res["main_contrast"] = {"n": int(len(hi)), "n_earth": int(y.sum()), "n_popular": int((1 - y).sum())}
    a, lo, up = boot(y, hi["r_stored"].fillna(hi["r_stored"].median()).values)
    res["published_stored_axis"] = {"auc": a, "ci": [lo, up],
                                    "note": "r_after_density as shipped in pioneer_cs_*_v3.parquet"}
    print(f"\nmain contrast n={len(hi)} ({y.sum()} earth / {(1 - y).sum()} popular); "
          f"stored axis AUC={a} [{lo}, {up}]", flush=True)

    # ---------------------------------------------------------------- TASK A
    grid = []
    for A in ANCHORS:
        for s in SEEDS:
            for m in M_GRID:
                c = f"r_AD_a{A}_s{s}_m{m}"
                v = hi[c]
                n_nan = int(v.isna().sum())
                a, lo, up = boot(y, v.fillna(v.median()).values)
                grid.append({"anchor": A, "seed": s, "m": m, "auc": a, "ci": [lo, up],
                             "n_nan_imputed": n_nan})
                print(f"  A={A:5d} s={s} m={m:2d}  AUC={a:.3f} [{lo:.3f}, {up:.3f}]", flush=True)
    req = [g for g in grid
           if (g["anchor"] == A_MAIN and g["seed"] == S_MAIN)                 # m sweep
           or (g["m"] == M_MAIN and g["seed"] == S_MAIN)                      # anchor sweep
           or (g["m"] == M_MAIN and g["anchor"] == A_MAIN)]                   # seed sweep
    aucs_all = [g["auc"] for g in grid]
    aucs_req = [g["auc"] for g in req]
    res["task_a"] = {
        "cells": grid, "requested_cells": req,
        "summary": {
            "requested_grid": {"n_cells": len(req), "min": min(aucs_req), "max": max(aucs_req),
                               "median": round(float(np.median(aucs_req)), 3),
                               "argmin": min(req, key=lambda g: g["auc"]),
                               "argmax": max(req, key=lambda g: g["auc"])},
            "full_cross_product": {"n_cells": len(grid), "min": min(aucs_all), "max": max(aucs_all),
                                   "median": round(float(np.median(aucs_all)), 3),
                                   "argmin": min(grid, key=lambda g: g["auc"]),
                                   "argmax": max(grid, key=lambda g: g["auc"])},
            "by_m_at_anchor15000_seed0": {g["m"]: g["auc"] for g in grid
                                          if g["anchor"] == A_MAIN and g["seed"] == S_MAIN},
            "seed_sd_at_m20": {A: round(float(np.std([g["auc"] for g in grid if g["anchor"] == A
                                                      and g["m"] == M_MAIN])), 4) for A in ANCHORS},
            "neighbourhood": neighbourhood_summary(grid),
        }}

    # ---------------------------------------------------------------- TASK B
    full_col = f"r_AD_a{A_MAIN}_s{S_MAIN}_m{M_MAIN}"
    wins = []
    for w in WINDOWS:
        c = f"r_ADw{w}_a{A_MAIN}_s{S_MAIN}_m{M_MAIN}"
        raw = f"ADw{w}_a{A_MAIN}_s{S_MAIN}_m{M_MAIN}"
        horizon = corpus_end_day - int(round(w * 365.25))
        hz_date = np.datetime64(int(horizon), "D")
        observable = hi["day"].values <= horizon
        # papers in the boundary calendar year are percentiled against a partial year of the field
        partial = int((observable & (hi["yr"].values == int(str(hz_date)[:4]))).sum())
        ok_w = (hi[c].notna() & hi[full_col].notna()).values
        sub = hi[ok_w]
        yw = sub["y"].values
        aw, lw, uw = boot(yw, sub[c].values)
        af, lf, uf = boot(yw, sub[full_col].values)
        dl, dlo, dup, p = paired(yw, sub[full_col].values, sub[c].values)
        # why papers were lost: window runs past the end of the corpus, vs too few anchors in it
        lost = ~ok_w
        n_unobs = int((lost & ~observable).sum())
        n_sparse = int((lost & observable).sum())
        wins.append({
            "W_years": w, "horizon_date": str(hz_date), "n": int(len(sub)),
            "n_earth": int(yw.sum()), "n_popular": int((1 - yw).sum()),
            "n_gold_in_partial_boundary_year": partial,
            "n_dropped": int(len(hi) - len(sub)),
            "n_dropped_window_not_observable": n_unobs,
            "n_dropped_fewer_than_m_anchors_in_window": n_sparse,
            "n_observable_of_140": int(observable.sum()),
            "auc_truncated": aw, "ci_truncated": [lw, uw],
            "auc_full_same_papers": af, "ci_full_same_papers": [lf, uf],
            "delta_full_minus_truncated": dl, "delta_ci": [dlo, dup], "p_one_sided": p,
            "spearman_with_full": round(float(sub[[c, full_col]].corr(method="spearman").iloc[0, 1]), 3),
            "anchors_in_window_median": float(np.median(sub[f"nw{w}"])),
            "anchors_in_window_p10": float(np.percentile(sub[f"nw{w}"], 10)),
            "median_year": int(sub["yr"].median()),
            "raw_median_earth": round(float(sub.loc[sub.y == 1, raw].median()), 4),
            "raw_median_popular": round(float(sub.loc[sub.y == 0, raw].median()), 4),
        })
        print(f"  W={w}: n={len(sub)} ({yw.sum()}/{(1 - yw).sum()})  trunc={aw} [{lw},{uw}]  "
              f"full={af} [{lf},{uf}]  delta={dl} p={p}", flush=True)
    # anchor-size sensitivity for the shortest windows: is any decay just anchor sparsity?
    sens = []
    for w in WINDOWS:
        for A in ANCHORS:
            c = f"r_ADw{w}_a{A}_s{S_MAIN}_m{M_MAIN}"
            sub = hi[hi[c].notna()]
            if len(sub) < 20 or sub["y"].nunique() < 2:
                continue
            a, lo, up = boot(sub["y"].values, sub[c].values)
            sens.append({"W_years": w, "anchor": A, "n": int(len(sub)), "auc": a, "ci": [lo, up]})
    res["task_b"] = {"windows": wins, "anchor_sensitivity": sens,
                     "full_axis_on_all_140": res["published_stored_axis"]["auc"],
                     "caveats": [
                         "the raw truncated density is computable at t+W, but its within-field-year "
                         "percentile needs the whole publication-year cohort to reach t+W, so the "
                         "normalised score is available at (end of publication year) + W",
                         "surviving samples shrink and re-balance with W, hence every comparison is "
                         "paired against the untruncated axis on exactly the same papers",
                         "anchors inside a window are a thinned uniform sample of that window "
                         "(15000/N of the field), so short windows are estimated from fewer anchors"]}

    (HERE / "robustness_grid.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"\nwrote robustness_grid.json  [{time.time() - t00:.0f}s total]")


if __name__ == "__main__":
    main()
