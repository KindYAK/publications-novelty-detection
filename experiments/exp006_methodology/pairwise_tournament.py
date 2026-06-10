#!/usr/bin/env python3
"""exp006 — pairwise novelty tournament + Bradley-Terry ranking.

LLMs are poorly calibrated at ABSOLUTE scoring (the 0-100 judge collapsed to 34-52 for
most papers) but much better at A-vs-B comparison. Design:

  - within each mature year (2019-2022), every paper plays G games vs random same-year
    opponents (same-year => citation-age confound impossible by construction)
  - each game: both papers shown with their own retrieval context (3 nearest PRIOR papers'
    ideas, truncated) -> "which target is more conceptually novel relative to its own
    prior work?"  A/B order randomized per game.
  - Bradley-Terry fit per year -> latent novelty score -> within-year eval vs citations.

Works against any OpenAI-compatible endpoint (API or local vLLM server).
"""
import asyncio
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EXP6 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP5))

import run_exp        # noqa: E402
import rag_judge      # noqa: E402  (reuse build_retrieval)

PROJECT = EXP6.parent.parent
_env = PROJECT / ".env"
if _env.exists():
    for line in _env.read_text(encoding="utf-8").strip().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

SYSTEM = ("You are an expert scientific reviewer comparing the conceptual novelty of two "
          "papers, each relative to its own most-similar prior work. Output JSON only.")
PROMPT = """Two TARGET papers are shown below. For each, you also see the core ideas of its most similar PRIOR papers (published earlier).

Decide which TARGET is MORE conceptually novel relative to its own prior context — i.e., whose ideas depart more substantively from its priors (new mechanism, method, or framing beats incremental variation or recombination).

Return JSON: {{"winner": "A" or "B", "reason": "<one short sentence>"}}

=== TARGET A ideas ===
{a_ideas}

=== TARGET A's most similar prior papers ===
{a_ctx}

=== TARGET B ideas ===
{b_ideas}

=== TARGET B's most similar prior papers ===
{b_ctx}"""


def fmt_ideas(ideas, max_n=6):
    return "\n".join(f"- {i}" for i in ideas[:max_n])


def fmt_ctx(neighbor_ideas, max_papers=3, max_each=4):
    return "\n\n".join(
        f"[prior {j+1}]\n" + "\n".join(f"- {i}" for i in ideas[:max_each])
        for j, ideas in enumerate(neighbor_ideas[:max_papers]))


def build_pairs(tasks, games_per_paper=8, seed=0):
    """tasks: list from rag_judge.build_retrieval(). Returns list of (tA, tB, game_id)."""
    rng = random.Random(seed)
    by_year = {}
    for t in tasks:
        by_year.setdefault(t["year"], []).append(t)
    pairs = []
    for y, papers in sorted(by_year.items()):
        if len(papers) < 10:
            continue
        for t in papers:
            for _ in range(games_per_paper):
                opp = rng.choice(papers)
                while opp["paper_id"] == t["paper_id"]:
                    opp = rng.choice(papers)
                a, b = (t, opp) if rng.random() < 0.5 else (opp, t)
                gid = hashlib.md5(
                    f"{a['paper_id']}|{b['paper_id']}|{len(pairs)}".encode()).hexdigest()[:16]
                pairs.append((a, b, gid))
    # dedup symmetric duplicates is unnecessary (each is a fresh randomized game)
    # but halve: each paper initiated G games -> every paper appears ~2G times. Sample down.
    rng.shuffle(pairs)
    target_n = sum(len(v) for v in by_year.values()) * games_per_paper // 2
    return pairs[:target_n]


async def play_all(pairs, cache, model, base_url=None, concurrency=32,
                   temperature=0.2, json_mode=True):
    from openai import AsyncOpenAI
    kwargs = {"base_url": base_url, "api_key": "local"} if base_url else {}
    client = AsyncOpenAI(**kwargs)
    sem = asyncio.Semaphore(concurrency)

    todo = [(a, b, g) for a, b, g in pairs if not (cache / f"{g}.json").exists()]
    print(f"  cached={len(pairs)-len(todo)}, to-play={len(todo)}", flush=True)

    async def one(a, b, gid):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": PROMPT.format(
                    a_ideas=fmt_ideas(a["target_ideas"]), a_ctx=fmt_ctx(a["neighbor_ideas"]),
                    b_ideas=fmt_ideas(b["target_ideas"]), b_ctx=fmt_ctx(b["neighbor_ideas"]))}]
        req = dict(model=model, messages=msgs, max_completion_tokens=120, timeout=90)
        if json_mode:
            req["response_format"] = {"type": "json_object"}
        if temperature is not None:
            req["temperature"] = temperature
        for attempt in range(4):
            try:
                async with sem:
                    resp = await asyncio.wait_for(
                        client.chat.completions.create(**req), timeout=120)
                content = resp.choices[0].message.content or ""
                try:
                    w = json.loads(content).get("winner", "").strip().upper()
                except Exception:
                    w = "A" if '"A"' in content or "'A'" in content else (
                        "B" if '"B"' in content or "'B'" in content else "")
                if w not in ("A", "B"):
                    raise ValueError("no winner")
                (cache / f"{gid}.json").write_text(json.dumps({
                    "a": a["paper_id"], "b": b["paper_id"], "year": a["year"],
                    "winner": w}), encoding="utf-8")
                return True
            except Exception:
                if attempt < 3:
                    await asyncio.sleep(1.5 * (attempt + 1))
                else:
                    return False

    t0 = time.time()
    done = ok = 0
    for i in range(0, len(todo), 200):
        res = await asyncio.gather(*[one(*p) for p in todo[i:i+200]], return_exceptions=True)
        for r in res:
            done += 1
            ok += 1 if r is True else 0
        el = time.time() - t0
        eta = (len(todo) - done) / max(done / el, 1e-9) / 60
        print(f"    [{done}/{len(todo)}] ok={ok} {done/el:.1f}/s eta={eta:.0f}min", flush=True)
    return ok


def bradley_terry(games, papers, iters=200):
    """games: list of (winner_pid, loser_pid). Simple MM algorithm. Returns pid->strength."""
    idx = {p: i for i, p in enumerate(papers)}
    n = len(papers)
    wins = np.zeros(n)
    # opponent lists
    games_idx = [(idx[w], idx[l]) for w, l in games if w in idx and l in idx]
    for w, l in games_idx:
        wins[w] += 1
    p = np.ones(n)
    for _ in range(iters):
        denom = np.zeros(n) + 1e-9
        for w, l in games_idx:
            d = 1.0 / (p[w] + p[l])
            denom[w] += d
            denom[l] += d
        p_new = (wins + 0.5) / denom          # +0.5 regularization (avoid inf for all-win)
        p_new /= p_new.sum() / n
        if np.max(np.abs(np.log(p_new + 1e-12) - np.log(p + 1e-12))) < 1e-6:
            p = p_new
            break
        p = p_new
    return {pid: float(np.log(p[idx[pid]])) for pid in papers}


def evaluate(cache, save_as=None):
    from scipy.stats import spearmanr
    games = []
    for f in cache.glob("*.json"):
        d = json.loads(f.read_text())
        win, lose = (d["a"], d["b"]) if d["winner"] == "A" else (d["b"], d["a"])
        games.append({"winner": win, "loser": lose, "year": d["year"]})
    if not games:
        print("no games yet")
        return
    g = pd.DataFrame(games)
    print(f"\n=== Tournament evaluation [{cache.name}]: {len(g)} games ===")
    scores_meta = pd.read_parquet(EXP6 / "scores.parquet")
    all_rows = []
    wy = []
    for y in sorted(g["year"].unique()):
        gy = g[g["year"] == y]
        papers = sorted(set(gy["winner"]) | set(gy["loser"]))
        bt = bradley_terry(list(zip(gy["winner"], gy["loser"])), papers)
        sub = scores_meta[scores_meta["paper_id"].isin(bt.keys())].copy()
        sub["bt"] = sub["paper_id"].map(bt)
        sub = sub.dropna(subset=["bt", "citation_count"])
        if len(sub) < 60:
            continue
        r, _ = spearmanr(sub["bt"], np.log1p(sub["citation_count"]))
        games_pp = 2 * len(gy) / max(len(papers), 1)
        print(f"  {y}: r={r:+.3f} (n={len(sub)}, {len(gy)} games, {games_pp:.1f} games/paper)")
        wy.append((r, len(sub)))
        all_rows.append(sub[["paper_id", "bt"]])
    if wy:
        rs, ns = zip(*wy)
        print(f"  WITHIN-YEAR weighted mean: r={np.average(rs, weights=ns):+.3f}")
        print("  (absolute-score judge: +0.063; geometry: +0.110)")
    if save_as and all_rows:
        pd.concat(all_rows).to_parquet(EXP6 / f"{save_as}.parquet")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-5.4-mini")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--years", default="2019-2022")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--pilot", type=int, default=0, help="limit to N games")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--no_json_mode", action="store_true")
    args = ap.parse_args()

    cache = EXP6 / f"tournament_{args.tag}"
    cache.mkdir(exist_ok=True)
    if not args.eval_only:
        tasks = rag_judge.build_retrieval()
        y0, y1 = [int(x) for x in args.years.split("-")]
        tasks = [t for t in tasks if y0 <= t["year"] <= y1]
        pairs = build_pairs(tasks, games_per_paper=args.games)
        if args.pilot:
            pairs = pairs[:args.pilot]
        print(f"papers={len(tasks)}, games to play={len(pairs)}")
        asyncio.run(play_all(pairs, cache, args.model, base_url=args.base_url,
                             concurrency=args.concurrency,
                             json_mode=not args.no_json_mode))
    evaluate(cache, save_as=f"bt_{args.tag}")
