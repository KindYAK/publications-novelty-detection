#!/usr/bin/env python3
"""exp006 — local-GPU RAG novelty judge (HF transformers, V100-compatible).

vLLM dropped Volta (SM70), so 2026-era models are served here via plain transformers:
fp16, batched greedy generation. Same prompt/cache format as rag_judge.py, so results
are directly comparable across local and API judges.

Usage:
  local_judge.py --model /path/or/hf-id --tag qwen35 --years 2019-2022 [--limit 1000]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EXP6 = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP5))
sys.path.insert(0, str(EXP6))

import rag_judge  # noqa: E402  (build_retrieval, SYSTEM, PROMPT, evaluate)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--years", default="2019-2022")
    ap.add_argument("--limit", type=int, default=0, help="stratified subsample of N papers")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max_new", type=int, default=90)
    ap.add_argument("--eval_only", action="store_true")
    args = ap.parse_args()

    cache = EXP6 / f"rag_judgments_{args.tag}"
    cache.mkdir(exist_ok=True)

    if args.eval_only:
        rag_judge.evaluate(cache, save_as=f"rag_{args.tag}")
        return

    tasks = rag_judge.build_retrieval()
    y0, y1 = [int(x) for x in args.years.split("-")]
    tasks = [t for t in tasks if y0 <= t["year"] <= y1]
    if args.limit and len(tasks) > args.limit:
        tasks = tasks[::max(1, len(tasks) // args.limit)][:args.limit]
    todo = [t for t in tasks if not (cache / f"{t['paper_id'].replace('/', '_')}.json").exists()]
    print(f"papers={len(tasks)}, cached={len(tasks)-len(todo)}, to-judge={len(todo)}", flush=True)
    if not todo:
        rag_judge.evaluate(cache, save_as=f"rag_{args.tag}")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"loading {args.model} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cuda:0",
        trust_remote_code=True)
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print(f"loaded. dtype={model.dtype}, mem={torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)

    def build_prompt(t):
        tgt = "\n".join(f"- {i}" for i in t["target_ideas"])
        nbrs = "\n\n".join(
            f"PRIOR PAPER {j+1} ideas:\n" + "\n".join(f"- {i}" for i in ideas)
            for j, ideas in enumerate(t["neighbor_ideas"]))
        user = rag_judge.PROMPT.format(n=len(t["neighbor_ideas"]), target=tgt, neighbors=nbrs)
        msgs = [{"role": "system", "content": rag_judge.SYSTEM},
                {"role": "user", "content": user}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    t0 = time.time()
    done = ok = 0
    for i in range(0, len(todo), args.batch):
        batch = todo[i:i + args.batch]
        prompts = [build_prompt(t) for t in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=4096).to("cuda:0")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for j, t in enumerate(batch):
            text = tok.decode(out[j][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            done += 1
            m = re.search(r'"?novelty"?\s*[:=]\s*(\d{1,3})', text)
            if not m:
                continue
            score = float(m.group(1))
            if not (0 <= score <= 100):
                continue
            (cache / f"{t['paper_id'].replace('/', '_')}.json").write_text(json.dumps({
                "paper_id": t["paper_id"], "year": t["year"], "novelty": score,
                "reason": text[:200], "neighbor_pids": t["neighbor_pids"]}), encoding="utf-8")
            ok += 1
        el = time.time() - t0
        eta = (len(todo) - done) / max(done / el, 1e-9) / 60
        print(f"  [{done}/{len(todo)}] ok={ok} {done/el:.2f}/s eta={eta:.0f}min", flush=True)

    rag_judge.evaluate(cache, save_as=f"rag_{args.tag}")


if __name__ == "__main__":
    main()
