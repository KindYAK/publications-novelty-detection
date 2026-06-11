#!/usr/bin/env python3
"""exp007 — interpretable paper cards: facet extraction.

One nano call per paper (input = title + cached conceptual summary, ~350 tokens).
Output card:
  problem            what the paper tries to solve (8-20 words)
  method             the approach family used (8-20 words)
  mechanism          the single most distinctive technical move (8-20 words)
  domain             application area / data domain (2-8 words)
  contribution_type  one of: new-method | analysis | resource | application | theory | survey

Cost: ~5,234 calls x ~0.5K tokens ~ $2-3.
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EXP7 = Path(__file__).resolve().parent
CACHE = EXP7 / "facets"
CACHE.mkdir(exist_ok=True)
sys.path.insert(0, str(EXP5))

import run_exp  # noqa: E402

PROJECT = EXP7.parent.parent
_env = PROJECT / ".env"
if _env.exists():
    for line in _env.read_text(encoding="utf-8").strip().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

MODEL = "gpt-5.4-nano"
SYSTEM = "You produce structured cards describing scientific papers. Output JSON only."
PROMPT = """From the paper title and conceptual summary below, produce a JSON card:
{{
 "problem": "<what it tries to solve, 8-20 words>",
 "method": "<approach family used, 8-20 words>",
 "mechanism": "<the single most distinctive technical move, 8-20 words>",
 "domain": "<application area / data domain, 2-8 words>",
 "contribution_type": "<one of: new-method | analysis | resource | application | theory | survey>"
}}

Title: {title}

Summary: {summary}"""


async def generate(rows, concurrency=50):
    from openai import AsyncOpenAI
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(concurrency)
    todo = [r for r in rows if not (CACHE / f"{r['pid'].replace('/', '_')}.json").exists()]
    print(f"cached={len(rows)-len(todo)}, to-extract={len(todo)}", flush=True)

    async def one(r):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": PROMPT.format(title=r["title"], summary=r["summary"][:2500])}]
        for attempt in range(4):
            try:
                async with sem:
                    resp = await asyncio.wait_for(client.chat.completions.create(
                        model=MODEL, messages=msgs, response_format={"type": "json_object"},
                        max_completion_tokens=220, timeout=45), timeout=60)
                d = json.loads(resp.choices[0].message.content)
                card = {k: str(d.get(k, "")).strip() for k in
                        ["problem", "method", "mechanism", "domain", "contribution_type"]}
                if not card["problem"] or not card["mechanism"]:
                    raise ValueError("missing fields")
                card["paper_id"] = r["pid"]
                (CACHE / f"{r['pid'].replace('/', '_')}.json").write_text(
                    json.dumps(card), encoding="utf-8")
                return True
            except Exception:
                if attempt < 3:
                    await asyncio.sleep(1.5 * (attempt + 1))
                else:
                    return False

    t0 = time.time()
    done = ok = 0
    for i in range(0, len(todo), 200):
        res = await asyncio.gather(*[one(r) for r in todo[i:i+200]], return_exceptions=True)
        for x in res:
            done += 1
            ok += 1 if x is True else 0
        print(f"  [{done}/{len(todo)}] ok={ok} {done/(time.time()-t0):.1f}/s", flush=True)
    return ok


def main():
    base = run_exp.build_base_df()
    sums = run_exp.load_summaries("novelty", "fulltext")
    rows = [{"pid": r["paper_id"], "title": r["title"], "summary": sums.get(r["paper_id"], "")}
            for _, r in base.iterrows() if r["paper_id"] in sums]
    print(f"papers with summaries: {len(rows)}")
    ok = asyncio.run(generate(rows))
    print(f"done, {ok} new cards in {CACHE}")


if __name__ == "__main__":
    main()
