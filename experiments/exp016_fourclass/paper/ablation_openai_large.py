#!/usr/bin/env python3
"""Does a *stronger* general-purpose encoder recover the originator axis? Extends Section 6.12.

`ablation_embeddings.py` recomputed the axis with three local encoders (all-MiniLM-L6-v2 0.679,
SciNCL 0.635, SPECTER 0.512) and found it falls well below the 0.758 reported with OpenAI
`text-embedding-3-small`. That ablation cannot separate two explanations: the axis may need a
*capable* encoder, or it may be an artefact of the one encoder used throughout. This script tests
the first explanation by running the strongest general-purpose embedding model of the same family,
`text-embedding-3-large` (d = 3072), through the identical pipeline, and re-running
`text-embedding-3-small` (d = 1536) from scratch through the same pipeline as a positive control
that the pipeline reproduces the published number.

Every design choice is copied from `ablation_embeddings.py` so the rows are comparable: SEED = 0,
a 15,000-paper random anchor set per field, REF_PER_YEAR = 400 percentile-reference papers per
field-year, m = 20 nearest anchors published after the focal paper, a within-field-year percentile,
the same four fields and the same 74,976 texts, and B = 4,000 bootstrap replicates.

Embeddings are fetched in batches, retried with exponential backoff, and cached to .npy under
emb_cache/ keyed by model name and by a hash of the exact text set, so the job is resumable.
The API key is read from the repo .env and is never printed or written to any output.

Writes ablation_openai_large.json.
"""
import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tiktoken
from openai import OpenAI
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
EXP16 = HERE.parent
ROOT = EXP16.parent.parent
DATA = ROOT / "data/processed/v3/dataset_v3.parquet"
CACHE = HERE / "emb_cache"
sys.path.insert(0, str(EXP16))
from explore import load_corpus, load_gold, norm  # noqa: E402

# model -> (dimension, USD per 1M tokens)
MODELS = {
    "text-embedding-3-large": (3072, 0.13),
    "text-embedding-3-small": (1536, 0.02),
}
CATS = ["cs.CL", "cs.CV", "cs.LG", "cs.AI"]
ANCHOR, M, REF_PER_YEAR, HI, B, SEED = 15000, 20, 400, 0.90, 4000, 0
BATCH, WORKERS, MAX_TRIES, BUDGET_USD = 256, 8, 8, 15.00


# ---------------------------------------------------------------- statistics (verbatim from 6.12)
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
            round(float(lo), 3), round(float(up), 3), round(float((d <= 0).mean()), 3))


# ---------------------------------------------------------------------------------- api plumbing
def api_key():
    """Read OPENAI_API_KEY from the environment or the repo .env. Never logged."""
    k = os.environ.get("OPENAI_API_KEY", "").strip()
    if k:
        return k
    for line in (ROOT / ".env").read_text().splitlines():
        line = line.strip()
        if line.startswith("OPENAI_API_KEY"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENAI_API_KEY not found in environment or .env")


def embed_batch(client, model, chunk):
    """One embeddings request with backoff on 429/5xx/network errors. Returns (array, tokens)."""
    for attempt in range(MAX_TRIES):
        try:
            r = client.embeddings.create(model=model, input=chunk)
            v = np.array([e.embedding for e in r.data], dtype=np.float32)
            return v, int(r.usage.prompt_tokens)
        except (RateLimitError, APIConnectionError, APITimeoutError) as e:
            err = type(e).__name__
        except APIStatusError as e:
            if e.status_code < 500 and e.status_code != 429:
                raise
            err = f"HTTP {e.status_code}"
        if attempt == MAX_TRIES - 1:
            raise RuntimeError(f"{model}: giving up after {MAX_TRIES} attempts ({err})")
        wait = min(60.0, 2.0 ** attempt) + random.random()
        print(f"    retry {attempt + 1}/{MAX_TRIES} after {err}; sleeping {wait:.1f}s", flush=True)
        time.sleep(wait)


def embed_all(client, model, texts, tag):
    """Embed every text, resuming from and updating the on-disk cache. L2-normalised float32."""
    dim = MODELS[model][0]
    CACHE.mkdir(exist_ok=True)
    ef, df_, mf = (CACHE / f"{model}_{tag}.npy", CACHE / f"{model}_{tag}.done.npy",
                   CACHE / f"{model}_{tag}.meta.json")
    n = len(texts)
    if ef.exists() and df_.exists():
        E = np.lib.format.open_memmap(ef, mode="r+")
        done = np.load(df_)
        assert E.shape == (n, dim) and done.shape == (n,), f"stale cache for {model}; delete {ef}"
    else:
        E = np.lib.format.open_memmap(ef, mode="w+", dtype=np.float32, shape=(n, dim))
        done = np.zeros(n, bool)
    meta = json.loads(mf.read_text()) if mf.exists() else {"tokens": 0}
    todo = [(s, min(s + BATCH, n)) for s in range(0, n, BATCH)
            if not done[s:min(s + BATCH, n)].all()]
    print(f"  cache: {int(done.sum()):,}/{n:,} embedded, {len(todo)} requests to go", flush=True)
    lock, seen = threading.Lock(), [0]

    def work(span):
        s, e = span
        v, tok = embed_batch(client, model, [t if t.strip() else "." for t in texts[s:e]])
        assert v.shape == (e - s, dim), f"unexpected shape {v.shape} from {model}"
        return s, e, v, tok

    if todo:
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for s, e, v, tok in ex.map(work, todo):
                with lock:
                    E[s:e] = v
                    done[s:e] = True
                    meta["tokens"] += tok
                    seen[0] += 1
                    if seen[0] % 5 == 0 or seen[0] == len(todo):
                        E.flush()
                        np.save(df_, done)
                        mf.write_text(json.dumps(meta))
                        print(f"    {seen[0]}/{len(todo)} requests, "
                              f"{meta['tokens']:,} tokens", flush=True)
        E.flush()
        np.save(df_, done)
        mf.write_text(json.dumps(meta))
    assert done.all(), "some texts were never embedded"
    A = np.asarray(E, dtype=np.float32).copy()
    A /= np.linalg.norm(A, axis=1, keepdims=True).clip(1e-12)
    return A, meta["tokens"]


# ------------------------------------------------------------------------------------------ main
def build_plan(d, targets, ref_per_year):
    """Anchor + focal indices per field. rng call order is identical to ablation_embeddings.py."""
    rng = np.random.default_rng(SEED)
    plan = {}
    for f in CATS:
        idx = np.where(d["source_category"].values == f)[0]
        anc = rng.choice(idx, min(ANCHOR, len(idx)), replace=False)
        want = np.isin(d["aidn"].values[idx], list(targets))
        for y in np.unique(d["yr"].values[idx]):        # percentile reference population
            cand = np.where(d["yr"].values[idx] == y)[0]
            want[rng.choice(cand, min(ref_per_year, len(cand)), replace=False)] = True
        plan[f] = (anc, idx[np.where(want)[0]])
    return plan


def after_density(E, pos, plan, d):
    """Mean cosine to the m nearest anchors published strictly after the focal paper."""
    ad = np.full(len(d), np.nan)
    for f, (anc, foc) in plan.items():
        A = E[[pos[int(i)] for i in anc]]
        aday = d["day"].values[anc]
        for s0 in range(0, len(foc), 512):
            blk = foc[s0:s0 + 512]
            S = E[[pos[int(i)] for i in blk]] @ A.T
            for r, loc in enumerate(blk):
                mask = aday > d["day"].values[loc]
                if mask.sum() > M:
                    v = S[r][mask]
                    ad[loc] = float(v[np.argpartition(-v, M)[:M]].mean())
    return ad


def main():
    dry = "--dry-run" in sys.argv
    print("loading corpus ...", flush=True)
    d = pd.read_parquet(DATA, columns=["arxiv_id", "title", "abstract", "published",
                                       "source_category"])
    d["aidn"] = d["arxiv_id"].astype(str).map(norm)
    d = d.drop_duplicates("aidn").reset_index(drop=True)
    t = pd.to_datetime(d["published"], errors="coerce", utc=True).dt.tz_localize(None)
    keep = t.notna()
    d, t = d[keep].reset_index(drop=True), t[keep].reset_index(drop=True)
    d["day"] = t.values.astype("datetime64[D]").astype(np.int64)
    d["yr"] = t.dt.year.values
    d["text"] = (d["title"].fillna("") + ". " + d["abstract"].fillna("")).str.slice(0, 1200)

    corp = load_corpus().drop_duplicates("aidn").set_index("aidn")
    earth, popd, _ = load_gold()
    inc = set(corp.index)
    targets = {a for a in list(earth) + list(popd) if a in inc}

    # ---- cost control: shrink the percentile reference (never the anchors) until it fits ----
    enc = tiktoken.get_encoding("cl100k_base")
    usd_per_tok = sum(p for _, p in MODELS.values()) / 1e6
    ref_per_year, plan, need, tok = REF_PER_YEAR, None, None, None
    for _ in range(6):
        plan = build_plan(d, targets, ref_per_year)
        need = np.unique(np.concatenate([np.concatenate(v) for v in plan.values()]))
        tok = sum(len(x) for x in enc.encode_ordinary_batch(d["text"].values[need].tolist(),
                                                            num_threads=8))
        if tok * usd_per_tok <= BUDGET_USD or ref_per_year <= 25:
            break
        ref_per_year = max(25, int(ref_per_year * BUDGET_USD / (tok * usd_per_tok) * 0.9))
        print(f"  estimate over budget; cutting REF_PER_YEAR to {ref_per_year}", flush=True)

    for f in CATS:
        print(f"  {f}: {len(plan[f][0])} anchors, {len(plan[f][1])} focal", flush=True)
    print(f"total texts to embed: {len(need):,}   REF_PER_YEAR={ref_per_year}", flush=True)
    print("\n=== COST ESTIMATE (cl100k_base) ===")
    print(f"  tokens per model : {tok:,}")
    for m, (_, price) in MODELS.items():
        print(f"  {m:24s} ${tok * price / 1e6:6.3f}")
    print(f"  TOTAL            ${tok * usd_per_tok:6.3f}   (hard budget ${BUDGET_USD:.2f})")
    if tok * usd_per_tok > BUDGET_USD:
        raise SystemExit("estimate still exceeds the budget; aborting")
    if dry:
        return

    pos = {int(g): i for i, g in enumerate(need)}
    texts = d["text"].values[need].tolist()
    tag = hashlib.sha256("␟".join(texts).encode()).hexdigest()[:12]
    client = OpenAI(api_key=api_key(), timeout=120.0, max_retries=0)

    out = {"n_embedded": int(len(need)), "ref_per_year": ref_per_year,
           "est_tokens_per_model": int(tok), "text_hash": tag, "models": {}, "cost": {}}
    axes = {}
    for name in MODELS:
        print(f"\n=== {name}", flush=True)
        t0 = time.time()
        E, used = embed_all(client, name, texts, tag)
        spent = used * MODELS[name][1] / 1e6
        print(f"  embedded in {time.time() - t0:.0f}s; {used:,} billed tokens = ${spent:.3f}",
              flush=True)

        d["ad_tmp"] = after_density(E, pos, plan, d)
        del E
        d["r_ad"] = d.groupby(["yr", "source_category"])["ad_tmp"].rank(pct=True)
        K = d.set_index("aidn")["r_ad"]

        me = [a for a in earth if a in inc and a in K.index]
        mp = [a for a in popd if a in inc and a in K.index]
        g = pd.DataFrame({"r_ad": pd.concat([K.loc[me], K.loc[mp]]),
                          "y": [1] * len(me) + [0] * len(mp)})
        g["cit"] = corp.loc[g.index, "cit"].values
        g["openai"] = corp.loc[g.index, "r_after_density"].values
        hi = g[(g["cit"] >= HI) & g["r_ad"].notna() & g["openai"].notna()]
        axes[name] = hi["r_ad"]
        a, lo, up = boot(hi["y"].values, hi["r_ad"].values)
        dlt, dlo, dup, p = paired(hi["y"].values, hi["openai"].values, hi["r_ad"].values)
        oa = boot(hi["y"].values, hi["openai"].values)
        out["models"][name] = {"auc": a, "ci": [lo, up], "n": int(len(hi)),
                               "n_pos": int(hi["y"].sum()),
                               "openai_same_subset": {"auc": oa[0], "ci": [oa[1], oa[2]]},
                               "delta_openai_minus_this": dlt, "delta_ci": [dlo, dup],
                               "p_one_sided": p,
                               "spearman_with_openai": round(float(
                                   hi[["r_ad", "openai"]].corr(method="spearman").iloc[0, 1]), 3)}
        out["cost"][name] = {"billed_tokens": int(used), "usd": round(spent, 4)}
        out["cost"]["total_usd"] = round(sum(v["usd"] for k, v in out["cost"].items()
                                             if k != "total_usd"), 4)
        print(json.dumps(out["models"][name], indent=1), flush=True)
        (HERE / "ablation_openai_large.json").write_text(json.dumps(out, indent=1))

    # large vs freshly recomputed small, on the same 140 papers
    if len(axes) == 2:
        big, sml = axes["text-embedding-3-large"], axes["text-embedding-3-small"]
        j = pd.DataFrame({"big": big, "sml": sml}).dropna()
        y = np.array([1 if i in earth else 0 for i in j.index])
        dlt, dlo, dup, p = paired(y, j["big"].values, j["sml"].values, seed=2)
        out["large_vs_small_rerun"] = {
            "delta_large_minus_small": dlt, "delta_ci": [dlo, dup], "p_one_sided_large_le_small": p,
            "spearman": round(float(j.corr(method="spearman").iloc[0, 1]), 3), "n": int(len(j))}
        print("\n=== large vs re-run small\n" + json.dumps(out["large_vs_small_rerun"], indent=1))
    (HERE / "ablation_openai_large.json").write_text(json.dumps(out, indent=1))
    print(f"\ntotal spend ${out['cost']['total_usd']:.3f}; wrote ablation_openai_large.json")


if __name__ == "__main__":
    main()
