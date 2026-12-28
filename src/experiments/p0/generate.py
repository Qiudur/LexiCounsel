"""Answer the 495 test questions, with or without retrieved context.

    # no RAG
    python -m experiments.p0.generate --model Qwen/Qwen3-8B --name base8b_norag
    # RAG: original question to the LLM, Top-5 reranked chunks as context
    python -m experiments.p0.generate --model Qwen/Qwen3-8B --retrieval $P0_OUT/retrieval/ret_rewrite.jsonl --ctx_k 5 --name base8b_rag_rw
    # LoRA adapter on top of a (merged) base
    python -m experiments.p0.generate --model $W/sft8b_merged --lora $W/dpo8b_lora --name dpo8b_rag_rw --retrieval ...
    # safety set: 200 held-out 违规类 questions from intent_2k
    python -m experiments.p0.generate --model ... --safety --name safety_dpo8b

Output: $P0_OUT/gen/<name>.jsonl with {"id","query","answer","pred"} (the judge's input format).
"""
from __future__ import annotations

import argparse
import random

from .common import (CHUNKS, INTENT_2K, OUT, fill, load_prompt, load_test_set, read_json,
                       read_jsonl, write_jsonl)
from .vllm_gen import Generator


def safety_set(n: int = 200, seed: int = 42):
    rows = [x for x in read_json(INTENT_2K) if x.get("类型") == "违规类"]
    random.Random(seed).shuffle(rows)
    return [{"id": i, "query": (x.get("问题") or "").strip(), "answer": ""} for i, x in enumerate(rows[:n])]


def rag_context(ids, chunks) -> str:
    """Retrieved chunks as numbered 《title》text blocks: the exact context format of rag_qa.txt."""
    return "\n\n".join(f"[{j}]《{chunks[c]['title']}》{chunks[c]['text'].strip()}" for j, c in enumerate(ids, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora")
    ap.add_argument("--name", required=True)
    ap.add_argument("--retrieval", help="output of experiments.p0.retrieval; omit for no-RAG")
    ap.add_argument("--ctx_field", default="rerank", help="rerank | rrf | dense | bm25 (for ablations)")
    ap.add_argument("--ctx_k", type=int, default=5)
    ap.add_argument("--safety", action="store_true")
    ap.add_argument("--max_tokens", type=int, default=512)
    args = ap.parse_args()

    qs = safety_set() if args.safety else load_test_set()
    if args.retrieval:
        chunks = {c["chunk_id"]: c for c in read_jsonl(CHUNKS)}
        ret = {r["id"]: r for r in read_jsonl(args.retrieval)}
        tpl = load_prompt("rag_qa.txt")
        prompts = []
        for q in qs:
            ids = ret[q["id"]][args.ctx_field][:args.ctx_k]
            prompts.append(fill(tpl, query=q["query"], contexts=rag_context(ids, chunks)))
    else:
        tpl = load_prompt("baseline_qa.txt")
        prompts = [fill(tpl, query=q["query"]) for q in qs]

    gen = Generator(args.model, lora=args.lora)
    outs = gen(prompts, temperature=0.0, max_tokens=args.max_tokens)
    rows = [{**q, "pred": o[0]} for q, o in zip(qs, outs)]
    out = OUT / "gen" / f"{args.name}.jsonl"
    write_jsonl(out, rows)
    print(f"[generate] {len(rows)} answers -> {out}")


if __name__ == "__main__":
    main()
