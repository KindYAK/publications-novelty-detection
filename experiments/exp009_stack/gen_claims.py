#!/usr/bin/env python3
"""exp009 — CLAIMED novelty (authors' own words) vs MEASURED novelty (geometry).

One nano call per paper on the paper's OWN opening text (title + first ~1800 chars of
fulltext = abstract + intro start, the authors' claim language — NOT our generated
summaries). Output:
  claim_strength    0-100  how strongly the authors claim novelty/firstness
                            (0 = pure incremental framing, 100 = "first ever / new paradigm")
  claimed_contrib   what the authors say is new (8-25 words)
  hedging           0-100  density of hedging language (may/might/preliminary/limited)

Then cross with measured novelty -> quadrants:
  humble pioneer  (measured high, claimed low)   vs   overclaimer (claimed high, measured low)
Cost: ~5,234 nano calls x ~0.7K tok ~ $2.
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

EXP9 = Path(__file__).resolve().parent
CACHE = EXP9 / "claims"
CACHE.mkdir(exist_ok=True)
E = EXP9.parent

PROJECT = E.parent
_env = PROJECT / ".env"
if _env.exists():
    for line in _env.read_text(encoding="utf-8").strip().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

MODEL = "gpt-5.4-nano"
SYSTEM = "You analyze how scientific authors frame their contribution. Output JSON only."
PROMPT = """Below are the title and opening text (abstract/intro) of a paper. Analyze ONLY the authors' framing language, not whether the work is actually good.

{{
 "claim_strength": <0-100: how strongly authors claim novelty: 0=purely incremental framing ("we extend/we apply"), 50=standard "we propose a new method", 100="first ever / fundamentally new / paradigm">,
 "claimed_contrib": "<what the authors SAY is new, 8-25 words>",
 "hedging": <0-100: density of hedging/limitation language (may, might, preliminary, we believe, limited)>
}}

Title: {title}

Opening text: {text}"""


async def generate(rows, concurrency=50):
    from openai import AsyncOpenAI
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(concurrency)
    todo = [r for r in rows if not (CACHE / f"{r['pid'].replace('/', '_')}.json").exists()]
    print(f"cached={len(rows)-len(todo)}, to-extract={len(todo)}", flush=True)

    async def one(r):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": PROMPT.format(title=r["title"], text=r["text"])}]
        for attempt in range(4):
            try:
                async with sem:
                    resp = await asyncio.wait_for(client.chat.completions.create(
                        model=MODEL, messages=msgs, response_format={"type": "json_object"},
                        max_completion_tokens=200, timeout=45), timeout=60)
                d = json.loads(resp.choices[0].message.content)
                card = {"claim_strength": float(d["claim_strength"]),
                        "claimed_contrib": str(d.get("claimed_contrib", ""))[:300],
                        "hedging": float(d.get("hedging", 0)),
                        "paper_id": r["pid"]}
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
    df = pd.read_parquet(E / "exp006_methodology/scores.parquet")
    ftdir = PROJECT / "data/processed/v3/acl_all_fulltext"
    acl = pd.read_parquet(PROJECT / "data/processed/v3/acl_all.parquet")
    abst = dict(zip(acl["acl_id"].astype(str), acl["abstract"].fillna("")))
    rows = []
    for _, r in df.iterrows():
        pid = str(r["paper_id"])
        text = ""
        p = ftdir / f"{pid.replace('/', '_')}.txt"
        if p.exists():
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")[:1800]
            except OSError:
                text = ""
        if len(text) < 300:
            text = abst.get(pid, "")[:1800]   # authors' abstract as fallback
        if len(text) < 300:
            continue
        rows.append({"pid": pid, "title": r["title"], "text": text})
    print(f"papers with fulltext: {len(rows)}")
    ok = asyncio.run(generate(rows))
    print(f"done, {ok} new claim cards in {CACHE}")


if __name__ == "__main__":
    main()
