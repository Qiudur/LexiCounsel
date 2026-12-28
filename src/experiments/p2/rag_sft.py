"""RAG-format SFT (P2): train on questions *with* retrieved law articles, as the model sees them at inference.

The P0 SFT data are plain question -> answer pairs, but the deployed model always answers with five retrieved
articles in the prompt. This experiment converts 5,000 lawzhidao rows of the P0 training set into the rag_qa
prompt format (same question and answer, plus the top-5 reranked chunks for the question) and keeps the total
size unchanged, so the only difference from P0 SFT is the format of those 5,000 rows.

  queries  pick 5,000 lawzhidao rows from $P0_OUT/sft/train.json -> rewrite/p2_q_ragsft.jsonl
  (then p0.retrieval on that file: original question, BM25 + BGE-large -> RRF -> reranker)
  build    write $P0_OUT/sft/train_rag.json and register "sft_law_v2_rag" in dataset_info.json

    python -m experiments.p2.rag_sft queries
    python -m experiments.p0.retrieval --device cuda --queries $P0_OUT/rewrite/p2_q_ragsft.jsonl \
        --out $P0_OUT/retrieval/p2_ret_ragsft.jsonl
    python -m experiments.p2.rag_sft build
Training contexts come from the original question (no rewrite); at test time the rewrite pipeline is used.
"""
from __future__ import annotations

import argparse
import random

from ..p0.common import CHUNKS, LAWZHIDAO, OUT, fill, load_prompt, read_json, read_jsonl, write_json, write_jsonl
from ..p0.generate import rag_context

S = OUT / "sft"


def cmd_queries(a) -> None:
    train = read_json(S / "train.json")
    law = {(x.get("instruction") or "").strip() for x in read_json(LAWZHIDAO)}
    idx = [i for i, r in enumerate(train) if (r.get("instruction") or "").strip() in law and not r.get("input")]
    pick = sorted(random.Random(42).sample(idx, min(a.n, len(idx))))
    write_jsonl(OUT / "rewrite" / "p2_q_ragsft.jsonl", [{"id": i, "query": train[i]["instruction"].strip()} for i in pick])
    print(f"[rag_sft] {len(idx)} lawzhidao rows in train, picked {len(pick)}")


def cmd_build(a) -> None:
    train = read_json(S / "train.json")
    ret = {r["id"]: r for r in read_jsonl(OUT / "retrieval" / "p2_ret_ragsft.jsonl")}
    chunks = {c["chunk_id"]: c for c in read_jsonl(CHUNKS)}
    tpl = load_prompt("rag_qa.txt")
    out, converted = [], 0
    for i, r in enumerate(train):
        if i in ret:
            ids = ret[i]["rerank"][: a.ctx_k]
            out.append({"instruction": fill(tpl, query=r["instruction"].strip(), contexts=rag_context(ids, chunks)),
                        "input": "", "output": r["output"]})
            converted += 1
        else:
            out.append(r)
    write_json(S / "train_rag.json", out)
    info = read_json(S / "dataset_info.json")
    info["sft_law_v2_rag"] = {"file_name": "train_rag.json"}
    write_json(S / "dataset_info.json", info)
    lens = sorted(len(out[i]["instruction"]) for i in ret)
    stats = {"train_rows": len(out), "converted_to_rag_format": converted,
             "rag_prompt_chars": {"median": lens[len(lens) // 2], "max": lens[-1]} if lens else {}}
    write_json(S / "rag_sft_stats.json", stats)
    print(f"[rag_sft] {stats}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["queries", "build"])
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--ctx_k", type=int, default=5)
    a = ap.parse_args()
    cmd_queries(a) if a.cmd == "queries" else cmd_build(a)


if __name__ == "__main__":
    main()
