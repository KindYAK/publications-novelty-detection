#!/usr/bin/env python3
"""exp005c — CHUNKED extraction (reproduce exp001 approach) to test if chunking is the key.

The decisive test: every single-LLM-call representation failed (r ~ 0), but the original
chunked pipeline gets +0.40. This reproduces chunked extraction with OUR exact kNN:
  chunk fulltext (~3K-token chunks) -> extract ideas per chunk -> pool all -> kNN.
If this recovers +0.40, chunking/grounding is the irreducible ingredient.
"""
import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent.parent
EXP1 = PROJECT / "experiments" / "exp001_embeddings" / "data"
EXP5 = PROJECT / "experiments" / "exp005_summary_anomaly"
CACHE = EXP5 / "chunked"
CACHE.mkdir(parents=True, exist_ok=True)
ACL_FT = PROJECT / "data" / "processed" / "v3" / "acl_all_fulltext"

_env = PROJECT / ".env"
if _env.exists():
    for line in _env.read_text(encoding="utf-8").strip().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

MODEL = "gpt-5.4-nano"
SYSTEM = "You extract scientific ideas from paper excerpts. Output JSON only."
USER = """Extract novel ideas from this scientific paper excerpt.
- Return JSON: {{"ideas": ["idea1", "idea2", ...]}}
- 0-5 ideas, each 5-20 words, specific
- Focus on novel methods, techniques, models, findings
- Skip background, related work, references

Title: {title}

{chunk}"""

CHUNK_CHARS = 12000   # ~3000 tokens, matches exp001 CHUNK_MAX_TOKENS
MIN_CHUNK = 320


def get_fulltext(pid):
    if not isinstance(pid, str) or not pid:
        return None
    p = ACL_FT / (pid.replace(".", "_").replace("/", "_") + ".txt")
    return p if p.exists() else None


def chunk_text(text, max_chars=CHUNK_CHARS, min_chars=MIN_CHUNK):
    text = text.replace("\r\n", "\n").strip()
    if len(text) < min_chars:
        return []
    paragraphs = re.split(r"\n\s*\n", text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    if len(paragraphs) == 1 and len(paragraphs[0]) > max_chars:
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", paragraphs[0])
        paragraphs = [s.strip() for s in sentences if s.strip()]
    chunks, cur, cur_len = [], [], 0
    for para in paragraphs:
        if len(para) > max_chars:
            if cur:
                c = " ".join(cur)
                if len(c) >= min_chars:
                    chunks.append(c)
                cur, cur_len = [], 0
            for i in range(0, len(para), max_chars - 200):
                piece = para[i:i + max_chars]
                if len(piece) >= min_chars:
                    chunks.append(piece)
            continue
        if cur_len + len(para) > max_chars and cur:
            c = " ".join(cur)
            if len(c) >= min_chars:
                chunks.append(c)
            cur, cur_len = [], 0
        cur.append(para)
        cur_len += len(para)
    if cur:
        c = " ".join(cur)
        if len(c) >= min_chars:
            chunks.append(c)
    return chunks


def count_chunks(papers_df):
    total, papers_with = 0, 0
    for _, row in papers_df.iterrows():
        ft = get_fulltext(row["acl_id"])
        if not ft:
            continue
        try:
            n = len(chunk_text(ft.read_text(encoding="utf-8", errors="replace")))
        except Exception:
            n = 0
        if n:
            papers_with += 1
            total += n
    return total, papers_with


async def generate(papers_df, concurrency=40):
    from openai import AsyncOpenAI
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(concurrency)

    todo = []
    skipped = 0
    for _, row in papers_df.iterrows():
        pid = row["acl_id"]
        ck = CACHE / f"{pid.replace('/', '_')}.json"
        if ck.exists():
            skipped += 1
            continue
        ft = get_fulltext(pid)
        if not ft:
            continue
        try:
            chunks = chunk_text(ft.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if chunks:
            todo.append((pid, row["title"], chunks))
    print(f"  cached={skipped}, to-process={len(todo)} papers", flush=True)

    async def one_chunk(title, chunk):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER.format(title=title, chunk=chunk[:12000])}]
        for attempt in range(4):
            try:
                async with sem:
                    resp = await asyncio.wait_for(client.chat.completions.create(
                        model=MODEL, messages=msgs, response_format={"type": "json_object"},
                        max_completion_tokens=220, timeout=45), timeout=60)
                data = json.loads(resp.choices[0].message.content)
                return [i.strip() for i in data.get("ideas", [])
                        if isinstance(i, str) and 3 < len(i.strip()) < 300]
            except Exception:
                if attempt < 3:
                    await asyncio.sleep(1.5 * (attempt + 1))
                else:
                    return []

    async def one_paper(pid, title, chunks):
        results = await asyncio.gather(*[one_chunk(title, c) for c in chunks])
        ideas = [i for r in results for i in r]
        if ideas:
            (CACHE / f"{pid.replace('/', '_')}.json").write_text(
                json.dumps({"paper_id": pid, "title": title, "ideas": ideas, "n_chunks": len(chunks)}),
                encoding="utf-8")
            return True
        return False

    t0 = time.time()
    done = ok = 0
    for i in range(0, len(todo), 100):
        batch = todo[i:i + 100]
        res = await asyncio.gather(*[one_paper(*t) for t in batch], return_exceptions=True)
        for r in res:
            done += 1
            ok += 1 if r is True else 0
        print(f"    [{done}/{len(todo)}] ok={ok} {done/(time.time()-t0):.1f} papers/s", flush=True)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=40)
    ap.add_argument("--count_only", action="store_true")
    args = ap.parse_args()
    subset = pd.read_parquet(EXP1 / "subset.parquet")
    if args.limit:
        subset = subset.head(args.limit)
    if args.count_only:
        total, pw = count_chunks(subset)
        print(f"papers_with_fulltext={pw}, total_chunks={total}, avg={total/max(pw,1):.1f}/paper")
        print(f"est input tokens ~{total*3000/1e6:.0f}M; est cost @$0.10/M=${total*3000/1e6*0.10:.2f} "
              f"to @$0.20/M=${total*3000/1e6*0.20:.2f}")
    else:
        print(f"Chunked extraction for {len(subset)} papers")
        ok = asyncio.run(generate(subset, concurrency=args.concurrency))
        print(f"Done. {ok} new. Cache: {CACHE}")
