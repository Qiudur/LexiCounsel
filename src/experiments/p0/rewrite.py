"""Query rewrite for retrieval: one call returns a normalised question (dense + rerank) and keywords (BM25).

    python -m experiments.p0.rewrite --model Qwen/Qwen3-4B --out $P0_OUT/rewrite/q_rewrite_qwen3-4b.jsonl
Writes retrieval queries; the user's original question is kept in "query" for generation.
"""
from __future__ import annotations

import argparse

from .common import fill, load_prompt, load_test_set, parse_json_obj, write_jsonl
from .vllm_gen import Generator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tpl = load_prompt("rewrite_v2.txt")
    qs = load_test_set()
    gen = Generator(args.model)
    outs = gen([fill(tpl, query=q["query"]) for q in qs], temperature=0.0, max_tokens=256)
    rows, bad = [], 0
    for q, o in zip(qs, outs):
        obj = parse_json_obj(o[0]) or {}
        rw = (obj.get("改写问题") or "").strip()
        kw = [k.strip() for k in (obj.get("关键词") or []) if isinstance(k, str) and k.strip()]
        if not rw:
            bad += 1
        rows.append({"id": q["id"], "query": q["query"],
                     "dense_query": rw or q["query"], "rerank_query": rw or q["query"],
                     "bm25_query": " ".join(kw) if kw else (rw or q["query"]),
                     "raw": o[0]})
    write_jsonl(args.out, rows)
    print(f"[rewrite] {len(rows)} rows, {bad} unparsable (fell back to the original question) -> {args.out}")


if __name__ == "__main__":
    main()
