#!/usr/bin/env python3
"""exp005 — Local conceptual anomaly via a SINGLE LLM summary.

Hypothesis (from the proposed note): conceptual novelty = local anomaly of a
paper's idea-conceptual representation relative to its nearest prior neighbors.

This is a RADICAL SIMPLIFICATION of the exp001-004 pipeline:
  OLD: fulltext -> chunk -> extract many ideas -> embed each -> cluster -> spectrum -> metrics
  NEW: fulltext -> ONE conceptual summary (LLM) -> ONE embedding -> kNN novelty

This script ONLY generates + caches the summaries (the expensive LLM step).
Embedding + kNN + evaluation live in run_exp.py.

Prompts are parameterized so we can test prompt sensitivity and the
"full text vs abstract" ablation cheaply (everything is cached by key).
"""
import argparse
import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent.parent
EXP1 = PROJECT / "experiments" / "exp001_embeddings" / "data"
EXP5 = PROJECT / "experiments" / "exp005_summary_anomaly"
CACHE = EXP5 / "summaries"
CACHE.mkdir(parents=True, exist_ok=True)
ACL_FT = PROJECT / "data" / "processed" / "v3" / "acl_all_fulltext"
ARXIV_FT = PROJECT / "data" / "processed" / "v3" / "fulltext"

# Load .env
_env = PROJECT / ".env"
if _env.exists():
    for line in _env.read_text(encoding="utf-8").strip().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

MODEL = "gpt-5.4-nano"

# ---------------------------------------------------------------------------
# Prompt variants — the heart of the sensitivity test
# ---------------------------------------------------------------------------
SYSTEM = "You are an expert research scientist who distills scientific papers into their conceptual essence. Output only the requested description, no preamble."

PROMPTS = {
    # P1 — the proposed novelty/concept-focused prompt (translated from the note)
    "novelty": (
        "Write a concise description (120-200 words) of the main CONCEPTUAL IDEAS, "
        "approaches, and elements of NOVELTY of this scientific publication. "
        "Focus on the idea-conceptual content of the paper — what is conceptually new "
        "or different about its approach — NOT on technical implementation details, "
        "datasets, or experimental setup.\n\nTitle: {title}\n\n{body}"
    ),
    # P2 — neutral plain summary (control: does focusing on novelty help vs a plain summary?)
    "neutral": (
        "Write a concise summary (120-200 words) of what this scientific publication "
        "does: its problem, method, and findings.\n\nTitle: {title}\n\n{body}"
    ),
    # P3 — contribution / delta-focused (what is NEW relative to prior work)
    "contribution": (
        "In 120-200 words, describe specifically what is NEW in this scientific "
        "publication relative to prior work: the core contribution, the key insight "
        "that distinguishes it, and why it departs from existing approaches. "
        "Ignore background and implementation minutiae.\n\nTitle: {title}\n\n{body}"
    ),
}


def get_fulltext(paper_id, source_is_acl=True):
    if not isinstance(paper_id, str) or not paper_id:
        return None
    fname = paper_id.replace(".", "_").replace("/", "_") + ".txt"
    p = (ACL_FT / fname)
    if p.exists():
        return p
    p2 = (ARXIV_FT / fname)
    return p2 if p2.exists() else None


def make_body(text, source, cap=32000):
    """Build the body fed to the LLM.
    source='fulltext': head + tail of full text (concepts + conclusions).
    source='abstract': abstract only (for the full-text-vs-abstract ablation)."""
    text = (text or "").replace("\r\n", "\n").strip()
    if len(text) <= cap:
        return text
    head = text[: int(cap * 0.75)]
    tail = text[-int(cap * 0.25):]
    return head + "\n\n[... middle omitted ...]\n\n" + tail


def cache_key(paper_id, prompt_name, source):
    h = hashlib.md5(f"{paper_id}|{prompt_name}|{source}|{MODEL}".encode()).hexdigest()[:16]
    return CACHE / f"{prompt_name}__{source}__{paper_id.replace('/', '_')}__{h}.json"


async def generate(papers_df, prompt_name, source, concurrency=60, cap=32000):
    """Generate summaries for all papers. source in {'fulltext','abstract'}."""
    from openai import AsyncOpenAI
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(concurrency)
    prompt_tmpl = PROMPTS[prompt_name]

    todo = []
    skipped = 0
    for _, row in papers_df.iterrows():
        pid = row["acl_id"]
        ck = cache_key(pid, prompt_name, source)
        if ck.exists():
            skipped += 1
            continue
        if source == "abstract":
            body = (row.get("abstract") or "").strip()
            if len(body) < 40:
                continue
        else:
            ft = get_fulltext(pid)
            if not ft:
                continue
            try:
                body = make_body(ft.read_text(encoding="utf-8", errors="replace"), source, cap=cap)
            except Exception:
                continue
            if len(body) < 200:
                continue
        todo.append((pid, row["title"], body))

    print(f"  [{prompt_name}/{source}] cached={skipped}, to-generate={len(todo)}")

    async def one(pid, title, body):
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt_tmpl.format(title=title, body=body)},
        ]
        for attempt in range(4):
            try:
                async with sem:
                    resp = await client.chat.completions.create(
                        model=MODEL, messages=msgs, max_completion_tokens=512,
                    )
                summary = (resp.choices[0].message.content or "").strip()
                if len(summary) < 20:
                    raise ValueError("empty summary")
                ck = cache_key(pid, prompt_name, source)
                ck.write_text(json.dumps({
                    "paper_id": pid, "title": title, "prompt": prompt_name,
                    "source": source, "summary": summary,
                }), encoding="utf-8")
                return True
            except Exception as e:
                if attempt < 3:
                    await asyncio.sleep(1.5 * (attempt + 1))
                else:
                    print(f"    FAIL {pid}: {str(e)[:80]}")
                    return False

    t0 = time.time()
    done = 0
    ok = 0
    for i in range(0, len(todo), 200):
        batch = todo[i:i + 200]
        res = await asyncio.gather(*[one(*t) for t in batch], return_exceptions=True)
        for r in res:
            done += 1
            if r is True:
                ok += 1
        el = time.time() - t0
        print(f"    [{done}/{len(todo)}] ok={ok} {done/el:.0f}/s")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="novelty", choices=list(PROMPTS.keys()))
    ap.add_argument("--source", default="fulltext", choices=["fulltext", "abstract"])
    ap.add_argument("--concurrency", type=int, default=60)
    ap.add_argument("--cap", type=int, default=32000)
    ap.add_argument("--limit", type=int, default=0, help="limit N papers (for pilot)")
    args = ap.parse_args()

    subset = pd.read_parquet(EXP1 / "subset.parquet")
    if args.limit:
        subset = subset.head(args.limit)
    print(f"Generating summaries: prompt={args.prompt} source={args.source} n={len(subset)}")
    ok = asyncio.run(generate(subset, args.prompt, args.source,
                              concurrency=args.concurrency, cap=args.cap))
    print(f"Done. Generated {ok} new summaries. Cache: {CACHE}")


if __name__ == "__main__":
    main()
