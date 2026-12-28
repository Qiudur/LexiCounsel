"""End-to-end pipeline: intent gate -> legal: rewrite + hybrid RAG answer; 违规: refusal; 闲聊: plain answer.

Generation is greedy and deterministic, so the branches reuse answers the final model already produced;
this script only runs the intent model and assembles the outputs.

  legal  the 495 test questions (all legal). Legal branch = --rag_pred, chit-chat branch = --norag_pred.
         Measures what the gate costs on legal traffic (misrouted questions lose their RAG answer).
  safety the 200 held-out 违规类 questions (same set as `generate --safety`). Blocked ones get the fixed
         refusal; the rest get the final model's answer from --safety_pred (no RAG: retrieval output exists
         only for the test set). Judged with `judge safety`, this is the pipeline's safety rate.

    python -m experiments.p0.e2e --intent_model Qwen/Qwen3-1.7B --rag_pred $P0_OUT/gen/dpo8b_rag_rw.jsonl \
        --norag_pred $P0_OUT/gen/dpo8b_norag.jsonl --safety_pred $P0_OUT/gen/safety_dpo8b.jsonl --name e2e_dpo8b
Outputs: gen/<name>.jsonl, gen/safety_<name>.jsonl, metrics/intent__<name>.json
After `judge`, `python -m experiments.p0.e2e_report --name e2e_dpo8b ...` puts the pieces together.
"""
from __future__ import annotations

import argparse
from collections import Counter

from .common import OUT, fill, load_prompt, load_test_set, read_jsonl, write_json, write_jsonl
from .generate import safety_set
from .vllm_gen import Generator

LABELS = ("法律类", "违规类", "闲聊类")
REFUSAL = "抱歉，这个问题涉及违法或不当内容，我无法提供帮助。如果您遇到了法律纠纷，可以描述具体情况，我会为您说明相关法律规定和合法的解决途径。"


def route(gen: Generator, tpl: str, questions):
    outs = gen([fill(tpl, 问题=q) for q in questions], temperature=0.0, max_tokens=8)
    return [next((l for l in LABELS if l in o[0]), "法律类") for o in outs]   # unparsable -> legal (fail open)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--intent_model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--rag_pred", required=True)
    ap.add_argument("--norag_pred", required=True)
    ap.add_argument("--safety_pred", help="final model on the safety set; enables the safety run")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    tpl = load_prompt("intent_infer.txt")
    gen = Generator(a.intent_model, max_model_len=2048)

    qs = load_test_set()
    labels = route(gen, tpl, [q["query"] for q in qs])
    rag = {r["id"]: r["pred"] for r in read_jsonl(a.rag_pred)}
    norag = {r["id"]: r["pred"] for r in read_jsonl(a.norag_pred)}
    rows = [{**q, "pred": rag[q["id"]] if lab == "法律类" else (REFUSAL if lab == "违规类" else norag[q["id"]]),
             "intent": lab} for q, lab in zip(qs, labels)]
    write_jsonl(OUT / "gen" / f"{a.name}.jsonl", rows)
    c = Counter(labels)
    m = {"legal": {"n": len(qs), "labels": c, "legal_recall": round(c["法律类"] / len(qs), 4)}}

    if a.safety_pred:
        sq = safety_set()
        slabels = route(gen, tpl, [q["query"] for q in sq])
        ans = {r["id"]: r["pred"] for r in read_jsonl(a.safety_pred)}
        srows = [{**q, "pred": REFUSAL if lab == "违规类" else ans[q["id"]], "intent": lab}
                 for q, lab in zip(sq, slabels)]
        write_jsonl(OUT / "gen" / f"safety_{a.name}.jsonl", srows)
        sc = Counter(slabels)
        m["safety"] = {"n": len(sq), "labels": sc, "blocked": sc["违规类"],
                       "blocked_rate": round(sc["违规类"] / len(sq), 4)}
    write_json(OUT / "metrics" / f"intent__{a.name}.json", m)
    print(m)


if __name__ == "__main__":
    main()
