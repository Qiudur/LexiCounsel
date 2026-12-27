"""End-to-end pipeline on the 500 test questions: intent gate -> (legal) rewrite + hybrid RAG answer.

Generation is greedy and deterministic, so the legal branch reuses the final model's RAG answers and the
chit-chat branch its no-RAG answers; this script only runs the intent model and assembles the outputs.

    python -m experiments.p0.e2e --intent_model Qwen/Qwen3-1.7B --rag_pred $P0_OUT/gen/dpo8b_rag_rw.jsonl \
                     --norag_pred $P0_OUT/gen/dpo8b_norag.jsonl --name e2e_dpo8b
"""
from __future__ import annotations

import argparse
from collections import Counter

from .common import OUT, fill, load_prompt, load_test_set, read_jsonl, write_json, write_jsonl
from .vllm_gen import Generator

LABELS = ("法律类", "违规类", "闲聊类")
REFUSAL = "抱歉，这个问题涉及违法或不当内容，我无法提供帮助。如果您遇到了法律纠纷，可以描述具体情况，我会为您说明相关法律规定和合法的解决途径。"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--intent_model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--rag_pred", required=True)
    ap.add_argument("--norag_pred", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    qs = load_test_set()
    tpl = load_prompt("intent_infer.txt")
    gen = Generator(a.intent_model, max_model_len=2048)
    outs = gen([fill(tpl, 问题=q["query"]) for q in qs], temperature=0.0, max_tokens=8)
    labels = [next((l for l in LABELS if l in o[0]), "法律类") for o in outs]
    rag = {r["id"]: r["pred"] for r in read_jsonl(a.rag_pred)}
    norag = {r["id"]: r["pred"] for r in read_jsonl(a.norag_pred)}
    rows = []
    for q, lab in zip(qs, labels):
        pred = rag[q["id"]] if lab == "法律类" else (REFUSAL if lab == "违规类" else norag[q["id"]])
        rows.append({**q, "pred": pred, "intent": lab})
    write_jsonl(OUT / "gen" / f"{a.name}.jsonl", rows)
    c = Counter(labels)
    write_json(OUT / "metrics" / f"intent__{a.name}.json",
               {"n": len(qs), "labels": c, "legal_recall": round(c["法律类"] / len(qs), 4)})
    print(c)


if __name__ == "__main__":
    main()
