#!/usr/bin/env python3
"""exp005b — generate idea-LISTS (one LLM call per paper, no chunking/clustering).

This is the middle rung of the ablation ladder between:
  - 1 holistic summary  (collapses novelty signal -> fails)
  - full pipeline       (chunk+extract+cluster+spectrum -> r=0.49)

One LLM call per paper returns 3-8 DISTINCT conceptual ideas. We then test whether
decomposition alone (no chunking, no clustering) recovers the novelty signal.
"""
import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent.parent
EXP1 = PROJECT / "experiments" / "exp001_embeddings" / "data"
EXP5 = PROJECT / "experiments" / "exp005_summary_anomaly"
CACHE = EXP5 / "idealists"
CACHE.mkdir(parents=True, exist_ok=True)
ACL_FT = PROJECT / "data" / "processed" / "v3" / "acl_all_fulltext"
ARXIV_FT = PROJECT / "data" / "processed" / "v3" / "fulltext"

_env = PROJECT / ".env"
if _env.exists():
    for line in _env.read_text(encoding="utf-8").strip().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

MODEL = "gpt-5.4-nano"
SYSTEM = "You extract the distinct conceptual ideas from a scientific paper. Output JSON only."

PROMPTS = {
    # novelty-focused, few ideas (the original exp005b prompt)
    "novelty": (
        "Read this scientific paper and list its DISTINCT conceptual ideas, methods, and "
        "elements of novelty. Each idea should be a self-contained 5-20 word phrase capturing "
        "ONE concept (a method, mechanism, insight, or finding). Focus on what is conceptually "
        "novel, not on datasets or implementation details.\n"
        'Return JSON: {{"ideas": ["idea 1", "idea 2", ...]}} with 3 to 8 ideas.\n\n'
        "Title: {title}\n\n{body}"
    ),
    # comprehensive, many ideas, NOT novelty-filtered (mimics chunked extraction coverage)
    "comprehensive": (
        "Read this scientific paper and list ALL of its distinct technical ideas, methods, "
        "components, assumptions, and findings — both the novel ones AND the routine/standard "
        "ones it uses. Do not filter for novelty; aim for comprehensive coverage of everything "
        "the paper does. Each item is a self-contained 5-20 word phrase capturing ONE concept.\n"
        'Return JSON: {{"ideas": ["idea 1", "idea 2", ...]}} with 12 to 20 items.\n\n'
        "Title: {title}\n\n{body}"
    ),
}
PROMPT = PROMPTS["novelty"]  # default; overridden in generate()


def get_fulltext(pid):
    if not isinstance(pid, str) or not pid:
        return None
    fname = pid.replace(".", "_").replace("/", "_") + ".txt"
    p = ACL_FT / fname
    if p.exists():
        return p
    p2 = ARXIV_FT / fname
    return p2 if p2.exists() else None


def make_body(text, cap=32000):
    text = (text or "").replace("\r\n", "\n").strip()
    if len(text) <= cap:
        return text
    return text[: int(cap * 0.75)] + "\n\n[... middle omitted ...]\n\n" + text[-int(cap * 0.25):]


async def generate(papers_df, concurrency=60, cap=32000, mode="novelty", outdir=None):
    from openai import AsyncOpenAI
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(concurrency)
    prompt_tmpl = PROMPTS[mode]
    out_cache = outdir or CACHE
    out_cache.mkdir(parents=True, exist_ok=True)
    max_tok = 700 if mode == "comprehensive" else 400

    todo = []
    skipped = 0
    for _, row in papers_df.iterrows():
        pid = row["acl_id"]
        ck = out_cache / f"{pid.replace('/', '_')}.json"
        if ck.exists():
            skipped += 1
            continue
        ft = get_fulltext(pid)
        if not ft:
            continue
        try:
            body = make_body(ft.read_text(encoding="utf-8", errors="replace"), cap=cap)
        except Exception:
            continue
        if len(body) < 200:
            continue
        todo.append((pid, row["title"], body))
    print(f"  cached={skipped}, to-generate={len(todo)}")

    async def one(pid, title, body):
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt_tmpl.format(title=title, body=body)},
        ]
        for attempt in range(4):
            try:
                async with sem:
                    resp = await asyncio.wait_for(client.chat.completions.create(
                        model=MODEL, messages=msgs,
                        response_format={"type": "json_object"},
                        max_completion_tokens=max_tok,
                        timeout=45,
                    ), timeout=60)
                data = json.loads(resp.choices[0].message.content)
                ideas = [i.strip() for i in data.get("ideas", [])
                         if isinstance(i, str) and 3 < len(i.strip()) < 300]
                if not ideas:
                    raise ValueError("no ideas")
                ck = out_cache / f"{pid.replace('/', '_')}.json"
                ck.write_text(json.dumps({"paper_id": pid, "title": title, "ideas": ideas}), encoding="utf-8")
                return True
            except Exception as e:
                if attempt < 3:
                    await asyncio.sleep(1.5 * (attempt + 1))
                else:
                    print(f"    FAIL {pid}: {str(e)[:80]}")
                    return False

    t0 = time.time()
    done = ok = 0
    for i in range(0, len(todo), 200):
        batch = todo[i:i + 200]
        res = await asyncio.gather(*[one(*t) for t in batch], return_exceptions=True)
        for r in res:
            done += 1
            ok += 1 if r is True else 0
        print(f"    [{done}/{len(todo)}] ok={ok} {done/(time.time()-t0):.0f}/s")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=40)
    ap.add_argument("--mode", default="novelty", choices=list(PROMPTS.keys()))
    args = ap.parse_args()
    subset = pd.read_parquet(EXP1 / "subset.parquet")
    if args.limit:
        subset = subset.head(args.limit)
    outdir = CACHE if args.mode == "novelty" else (EXP5 / f"idealists_{args.mode}")
    print(f"Generating idea-lists for {len(subset)} papers (mode={args.mode}) -> {outdir}")
    ok = asyncio.run(generate(subset, concurrency=args.concurrency, mode=args.mode, outdir=outdir))
    print(f"Done. {ok} new. Cache: {outdir}")
