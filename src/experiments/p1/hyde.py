"""HyDE (P1): generate a hypothetical law article per question; p0.retrieval embeds it as a third dense route.

    python -m experiments.p1.hyde --model Qwen/Qwen3-4B --out $P0_OUT/rewrite/p1_q_hyde.jsonl [--base q.jsonl]
--base (default: the original questions) supplies bm25_query / dense_query / rerank_query, so HyDE can be
added on top of either the original question or a rewrite. Output adds "hyde_query".
"""
from __future__ import annotations

import argparse

from ..p0.common import ROOT, fill, load_test_set, read_jsonl, write_jsonl
from ..p0.vllm_gen import Generator

PROMPT = ROOT / "prompts" / "p1" / "hyde.txt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", help="query file to extend (default: original questions)")
    ap.add_argument("--max_tokens", type=int, default=256)
    a = ap.parse_args()
    base = read_jsonl(a.base) if a.base else [{"id": q["id"], "query": q["query"]} for q in load_test_set()]
    tpl = PROMPT.read_text(encoding="utf-8")
    outs = Generator(a.model)([fill(tpl, query=q["query"]) for q in base], temperature=0.0, max_tokens=a.max_tokens)
    rows, empty = [], 0
    for q, o in zip(base, outs):
        h = o[0].strip()
        empty += not h
        rows.append({**{k: v for k, v in q.items() if k != "raw"}, "hyde_query": h or q["query"]})
    write_jsonl(a.out, rows)
    print(f"[hyde] {len(rows)} rows, {empty} empty (fell back to the question) -> {a.out}")


if __name__ == "__main__":
    main()
