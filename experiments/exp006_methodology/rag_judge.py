#!/usr/bin/env python3
"""exp006 — retrieval-augmented LLM novelty judge.

For each test paper (year >= 2019):
  1. retrieve its 5 nearest PRIOR papers in ideas6_mean embedding space (local, cached)
  2. show the LLM the target's idea list + each neighbor's idea list (NO titles/authors,
     to reduce memorization leakage)
  3. ask for a 0-100 novelty judgment relative to those closest prior works

This tests whether semantic JUDGMENT beats geometric distance — geometry caps at
within-year r ~ 0.10; the judge sees the same ideas but can weigh WHAT differs.

Cost: ~2,900 calls x ~1.2K tokens ~ $0.4-0.8 (gpt-5.4-nano).
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EXP6 = Path(__file__).resolve().parent
CACHE = EXP6 / "rag_judgments"
CACHE.mkdir(exist_ok=True)
sys.path.insert(0, str(EXP5))

import run_exp        # noqa: E402
import build_ladder   # noqa: E402

PROJECT = EXP6.parent.parent
_env = PROJECT / ".env"
if _env.exists():
    for line in _env.read_text(encoding="utf-8").strip().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

MODEL = "gpt-5.4-nano"
SYSTEM = ("You are an expert scientific reviewer assessing the conceptual novelty of a paper "
          "relative to its closest prior work. Output JSON only.")
PROMPT = """Below are the core ideas of a TARGET paper, followed by the core ideas of its {n} most similar PRIOR papers (published earlier).

Judge how conceptually novel the TARGET is relative to these prior works:
- 0-20: essentially the same ideas as prior work (rehash / direct application)
- 21-40: minor variation; incremental tweak of existing approaches
- 41-60: meaningful new combination or extension of known ideas
- 61-80: substantively new method, mechanism, or framing
- 81-100: fundamentally new paradigm rarely seen in the priors

Return JSON: {{"novelty": <0-100>, "reason": "<one short sentence>"}}

TARGET ideas:
{target}

{neighbors}"""


def build_retrieval():
    """Return (test_papers list of dicts with target ideas + neighbor ideas)."""
    base = run_exp.build_base_df()
    idea_map = build_ladder.load_idealists(build_ladder.IDEA_SOURCES["novelty"])
    order = [p for p in base["paper_id"] if p in idea_map]
    idea_embs, idea_pid = build_ladder.embed_all_ideas(idea_map, order, "novelty")
    pe, pids = build_ladder.pool_paper_embeddings(idea_embs, idea_pid, order, how="mean")
    pe = pe / (np.linalg.norm(pe, axis=1, keepdims=True) + 1e-10)
    pid_to_year = dict(zip(base["paper_id"], base["year"]))
    years = np.array([pid_to_year[p] for p in pids])
    pid_arr = np.array(pids)

    tasks = []
    for y in sorted(set(years[years >= 2019].tolist())):
        prior_mask = years < y
        cur_idx = np.where(years == y)[0]
        if prior_mask.sum() < 50 or len(cur_idx) == 0:
            continue
        prior_idx = np.where(prior_mask)[0]
        P = pe[prior_idx]
        sims = pe[cur_idx] @ P.T          # (n_cur, n_prior)
        top5 = np.argsort(-sims, axis=1)[:, :5]
        for row_i, ci in enumerate(cur_idx):
            nbr_pids = [pid_arr[prior_idx[j]] for j in top5[row_i]]
            tasks.append({
                "paper_id": pid_arr[ci],
                "year": int(y),
                "target_ideas": idea_map[pid_arr[ci]],
                "neighbor_ideas": [idea_map[p] for p in nbr_pids],
                "neighbor_pids": [str(p) for p in nbr_pids],
            })
    return tasks


def parse_score(content):
    """Parse {'novelty': X} from model output; tolerate non-JSON local-model replies."""
    import re
    try:
        data = json.loads(content)
        return float(data.get("novelty")), str(data.get("reason", ""))[:300]
    except Exception:
        m = re.search(r'"?novelty"?\s*[:=]\s*(\d{1,3})', content)
        if m:
            return float(m.group(1)), content[:200]
        raise ValueError("unparseable")


async def judge_all(tasks, cache, model, base_url=None, concurrency=40,
                    temperature=None, json_mode=True):
    from openai import AsyncOpenAI
    kwargs = {}
    if base_url:
        kwargs = {"base_url": base_url, "api_key": "local"}
    client = AsyncOpenAI(**kwargs)
    sem = asyncio.Semaphore(concurrency)

    todo = [t for t in tasks if not (cache / f"{t['paper_id'].replace('/', '_')}.json").exists()]
    print(f"  cached={len(tasks)-len(todo)}, to-judge={len(todo)}", flush=True)

    async def one(t):
        tgt = "\n".join(f"- {i}" for i in t["target_ideas"])
        nbrs = "\n\n".join(
            f"PRIOR PAPER {j+1} ideas:\n" + "\n".join(f"- {i}" for i in ideas)
            for j, ideas in enumerate(t["neighbor_ideas"]))
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": PROMPT.format(
                    n=len(t["neighbor_ideas"]), target=tgt, neighbors=nbrs)}]
        req = dict(model=model, messages=msgs, max_completion_tokens=600, timeout=90)
        if json_mode:
            req["response_format"] = {"type": "json_object"}
        if temperature is not None:
            req["temperature"] = temperature
        for attempt in range(4):
            try:
                async with sem:
                    resp = await asyncio.wait_for(
                        client.chat.completions.create(**req), timeout=120)
                score, reason = parse_score(resp.choices[0].message.content or "")
                if not (0 <= score <= 100):
                    raise ValueError("range")
                (cache / f"{t['paper_id'].replace('/', '_')}.json").write_text(json.dumps({
                    "paper_id": t["paper_id"], "year": t["year"], "novelty": score,
                    "reason": reason, "neighbor_pids": t["neighbor_pids"]}), encoding="utf-8")
                return True
            except Exception:
                if attempt < 3:
                    await asyncio.sleep(1.5 * (attempt + 1))
                else:
                    return False

    t0 = time.time()
    done = ok = 0
    for i in range(0, len(todo), 200):
        res = await asyncio.gather(*[one(t) for t in todo[i:i+200]], return_exceptions=True)
        for r in res:
            done += 1
            ok += 1 if r is True else 0
        print(f"    [{done}/{len(todo)}] ok={ok} {done/(time.time()-t0):.1f}/s", flush=True)
    return ok


def evaluate(cache, save_as=None):
    from scipy.stats import spearmanr
    rows = []
    for f in cache.glob("*.json"):
        d = json.loads(f.read_text())
        rows.append({"paper_id": d["paper_id"], "rag_novelty": d["novelty"]})
    if not rows:
        print("no judgments yet")
        return
    jdf = pd.DataFrame(rows)
    scores = pd.read_parquet(EXP6 / "scores.parquet").merge(jdf, on="paper_id", how="inner")
    print(f"\n=== RAG-judge evaluation [{cache.name}] (n={len(scores)}) ===")
    print("score distribution:", scores["rag_novelty"].describe()[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(1).to_dict())
    wy_rows = []
    for y in range(2019, 2026):
        sub = scores[scores["year"] == y].dropna(subset=["rag_novelty", "citation_count"])
        if len(sub) < 60:
            continue
        r, _ = spearmanr(sub["rag_novelty"], np.log1p(sub["citation_count"]))
        wy_rows.append((y, r, len(sub)))
        print(f"  {y}: r={r:+.3f} (n={len(sub)})")
    if wy_rows:
        rs = [r for _, r, _ in wy_rows]
        ns = [n for _, _, n in wy_rows]
        print(f"  WITHIN-YEAR weighted mean: r={np.average(rs, weights=ns):+.3f}")
    if save_as:
        scores[["paper_id", "rag_novelty"]].rename(
            columns={"rag_novelty": save_as}).to_parquet(EXP6 / f"{save_as}.parquet")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0, help="only judge N papers")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--tag", default="", help="cache dir suffix; default = original run")
    ap.add_argument("--base_url", default=None, help="OpenAI-compatible endpoint (local vLLM)")
    ap.add_argument("--years", default=None, help="e.g. 2019-2022 (mature only)")
    ap.add_argument("--concurrency", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--no_json_mode", action="store_true")
    args = ap.parse_args()

    cache = CACHE if not args.tag else EXP6 / f"rag_judgments_{args.tag}"
    cache.mkdir(exist_ok=True)
    if not args.eval_only:
        tasks = build_retrieval()
        if args.years:
            y0, y1 = [int(x) for x in args.years.split("-")]
            tasks = [t for t in tasks if y0 <= t["year"] <= y1]
        print(f"test papers with retrieval: {len(tasks)}")
        if args.pilot:
            tasks = tasks[::max(1, len(tasks)//args.pilot)][:args.pilot]
            print(f"pilot subset: {len(tasks)}")
        asyncio.run(judge_all(tasks, cache, args.model, base_url=args.base_url,
                              concurrency=args.concurrency, temperature=args.temperature,
                              json_mode=not args.no_json_mode))
    evaluate(cache, save_as=(f"rag_{args.tag}" if args.tag else None))
